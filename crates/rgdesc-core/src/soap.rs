//! Smooth Overlap of Atomic Positions (SOAP, \(\nu=2\)) power spectrum with exact
//! analytic dense Jacobians, sparse per-atom support Jacobians, and matrix-free JVP/VJP.

use crate::error::DescError;
use crate::neighbors::{build_neighbor_list, median_nearest_neighbor_distance, NeighborList};
use crate::schema::{Aggregation, DescriptorSchema, Normalization};
use crate::spherical::{
    lm_index, n_lm, real_spherical_harmonics_and_grad, CutoffSmoothing, RadialBasis,
    RadialBasisKind,
};
use crate::system::SystemView;
use crate::traits::{Descriptor, SparseAtomEnvironments};
use ndarray::{Array2, Array3, ArrayViewMut2};
use serde::{Deserialize, Serialize};
use std::f64::consts::{PI, SQRT_2};

/// Optional nearest-neighbour auto-scaling parameters (matching `amsel` scale-invariant SOAP).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct AutoScaleParams {
    pub cutoff_factor: f64,
    pub gaussian_factor: f64,
    pub smoothing_factor: f64,
}

impl Default for AutoScaleParams {
    fn default() -> Self {
        Self {
            cutoff_factor: 1.35,
            gaussian_factor: 0.12,
            smoothing_factor: 0.15,
        }
    }
}

/// Configuration for the SOAP power spectrum descriptor.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SoapConfig {
    /// Radial cutoff radius \(r_c\).
    pub cutoff: f64,
    /// Cutoff switching function.
    pub smoothing: CutoffSmoothing,
    /// Atomic Gaussian density width \(\sigma\).
    pub gaussian_width: f64,
    /// Number of radial basis functions `n_max`.
    pub max_radial: usize,
    /// Maximum angular momentum `l_max`.
    pub max_angular: usize,
    /// Radial basis family.
    pub radial_basis: RadialBasisKind,
    /// Include the `l = 0` channel (if false, starts at `l = 1`).
    pub include_l0: bool,
    /// Weight of the center atom's self-density at `r = 0` (set `0.0` to omit center).
    pub center_atom_weight: f64,
    /// Fixed ordered atomic-number species vocabulary.
    /// When empty, all atoms are treated as a single species channel.
    pub species_vocab: Vec<u32>,
    /// Multiply off-diagonal `(a1, n1) < (a2, n2)` channels by `sqrt(2)` so the
    /// Euclidean inner product equals the full symmetric power-spectrum inner product.
    pub off_diagonal_sqrt2: bool,
    /// How per-atom spectra are aggregated into the output vector.
    pub aggregation: Aggregation,
    /// Normalization applied to each aggregated vector / row.
    pub normalization: Normalization,
    /// Optional scale-invariant auto-scaling from median nearest-neighbour distance.
    pub auto_scale: Option<AutoScaleParams>,
}

impl Default for SoapConfig {
    fn default() -> Self {
        Self {
            cutoff: 4.0,
            smoothing: CutoffSmoothing::ShiftedCosine { width: 0.5 },
            gaussian_width: 0.3,
            max_radial: 6,
            max_angular: 4,
            radial_basis: RadialBasisKind::Gto,
            include_l0: true,
            center_atom_weight: 1.0,
            species_vocab: Vec::new(),
            off_diagonal_sqrt2: true,
            aggregation: Aggregation::SystemMean,
            normalization: Normalization::None,
            auto_scale: None,
        }
    }
}

/// Precomputed SOAP descriptor evaluator.
#[derive(Debug, Clone)]
pub struct SoapDescriptor {
    config: SoapConfig,
    basis: RadialBasis,
    schema: DescriptorSchema,
    n_species: usize,
    l_start: usize,
    d_atom: usize,
}

impl SoapDescriptor {
    /// Validate configuration and build a SOAP descriptor plan.
    pub fn new(mut config: SoapConfig) -> Result<Self, DescError> {
        if !config.cutoff.is_finite() || config.cutoff <= 0.0 {
            return Err(DescError::InvalidConfig(
                "SOAP cutoff must be finite and positive".into(),
            ));
        }
        if config.max_radial == 0 {
            return Err(DescError::InvalidConfig(
                "SOAP max_radial must be >= 1".into(),
            ));
        }
        if !config.include_l0 && config.max_angular == 0 {
            return Err(DescError::InvalidConfig(
                "SOAP with include_l0=false requires max_angular >= 1".into(),
            ));
        }
        // Keep species vocabulary sorted & deduplicated for canonical digest stability.
        config.species_vocab.sort_unstable();
        config.species_vocab.dedup();

        let basis = RadialBasis::new(
            config.radial_basis,
            config.max_radial,
            config.max_angular,
            config.cutoff,
            config.gaussian_width,
        )?;
        let n_species = config.species_vocab.len().max(1);
        let l_start = if config.include_l0 { 0 } else { 1 };
        let n_l = config.max_angular + 1 - l_start;
        let n_chan = n_species * config.max_radial;
        let d_atom = (n_chan * (n_chan + 1) / 2) * n_l;

        let params_json = serde_json::to_string(&config).unwrap_or_default();
        let schema = DescriptorSchema {
            family: "soap".into(),
            version: 1,
            dim: d_atom,
            aggregation: config.aggregation,
            normalization: config.normalization,
            species_vocab: config.species_vocab.clone(),
            params_json,
        };

        Ok(Self {
            config,
            basis,
            schema,
            n_species,
            l_start,
            d_atom,
        })
    }

    /// Per-atom SOAP power spectrum dimension.
    #[inline]
    pub fn atom_dim(&self) -> usize {
        self.d_atom
    }

    /// Configuration reference.
    #[inline]
    pub fn config(&self) -> &SoapConfig {
        &self.config
    }

    /// Build a concrete scaled SOAP plan if `auto_scale` is enabled; otherwise borrow `self`.
    fn resolve_for_system(&self, sys: &SystemView<'_>) -> Result<Option<SoapDescriptor>, DescError> {
        let Some(auto) = self.config.auto_scale else {
            return Ok(None);
        };
        let r_nn = median_nearest_neighbor_distance(sys)?;
        let mut cfg = self.config.clone();
        cfg.cutoff = auto.cutoff_factor * r_nn;
        cfg.gaussian_width = auto.gaussian_factor * r_nn;
        cfg.smoothing = match cfg.smoothing {
            CutoffSmoothing::ShiftedCosine { .. } => CutoffSmoothing::ShiftedCosine {
                width: auto.smoothing_factor * r_nn,
            },
            CutoffSmoothing::PolynomialC2 { .. } => CutoffSmoothing::PolynomialC2 {
                width: auto.smoothing_factor * r_nn,
            },
            CutoffSmoothing::None => CutoffSmoothing::None,
        };
        cfg.auto_scale = None;
        Ok(Some(SoapDescriptor::new(cfg)?))
    }

    #[inline]
    fn species_slot(&self, z: u32) -> Result<usize, DescError> {
        if self.config.species_vocab.is_empty() {
            return Ok(0);
        }
        self.config
            .species_vocab
            .binary_search(&z)
            .map_err(|_| DescError::InvalidGeometry(format!("species Z={z} not in species_vocab")))
    }

    /// Compute per-atom spherical expansion `c[atom][chan * n_lm + lm]` and optional
    /// per-pair derivatives `dc[pair_idx][n_idx * n_lm + lm][xyz]` (where `dc` is wrt `vec_ij = r_j - r_i + shift`).
    fn compute_expansion(
        &self,
        sys: &SystemView<'_>,
        nl: &NeighborList,
        need_deriv: bool,
    ) -> Result<SphericalExpansionData, DescError> {
        let n_atoms = sys.n_atoms();
        let n_r = self.config.max_radial;
        let l_max = self.config.max_angular;
        let n_l_all = l_max + 1;
        let nlm = n_lm(l_max);
        let n_chan = self.n_species * n_r;

        let mut atom_species = vec![0usize; n_atoms];
        if !self.config.species_vocab.is_empty() {
            let sp = sys.species.ok_or_else(|| {
                DescError::InvalidGeometry(
                    "species_vocab is non-empty but SystemView.species is None".into(),
                )
            })?;
            for i in 0..n_atoms {
                atom_species[i] = self.species_slot(sp[i])?;
            }
        }

        let mut center_radial = vec![0.0; n_r];
        if self.config.center_atom_weight != 0.0 {
            self.basis.eval_center_contribution(&mut center_radial);
        }
        let y00 = 1.0 / (4.0 * PI).sqrt();

        let mut coeffs = vec![vec![0.0f64; n_chan * nlm]; n_atoms];
        let mut pair_dcoeffs: Vec<Vec<[f64; 3]>> = if need_deriv {
            vec![vec![[0.0; 3]; n_r * nlm]; nl.pairs.len()]
        } else {
            Vec::new()
        };

        let mut g = vec![0.0; n_r * n_l_all];
        let mut dg = vec![0.0; n_r * n_l_all];
        let mut ylm = vec![0.0; nlm];
        let mut dylm = vec![[0.0; 3]; nlm];

        for i in 0..n_atoms {
            if self.config.center_atom_weight != 0.0 {
                let sp_i = atom_species[i];
                for n in 0..n_r {
                    let chan = sp_i * n_r + n;
                    coeffs[i][chan * nlm] += self.config.center_atom_weight * center_radial[n] * y00;
                }
            }
            let start = nl.offsets[i];
            let end = nl.offsets[i + 1];
            for p_idx in start..end {
                let p = nl.pairs[p_idx];
                let r = p.dist;
                let (fc, dfc) = self.config.smoothing.eval_and_deriv(r, self.config.cutoff);
                if fc == 0.0 && dfc == 0.0 {
                    continue;
                }
                self.basis.eval_and_deriv(r, &mut g, &mut dg);
                real_spherical_harmonics_and_grad(p.vec, l_max, &mut ylm, &mut dylm);

                let sp_j = atom_species[p.j];
                let inv_r = 1.0 / r;
                let ur = [p.vec[0] * inv_r, p.vec[1] * inv_r, p.vec[2] * inv_r];

                for n in 0..n_r {
                    let chan = sp_j * n_r + n;
                    let c_base = chan * nlm;
                    let dc_base = n * nlm;
                    for l in 0..=l_max {
                        let g_nl = g[n * n_l_all + l];
                        let dg_nl = dg[n * n_l_all + l];
                        let rad = fc * g_nl;
                        let drad = dfc * g_nl + fc * dg_nl;
                        for m in -(l as isize)..=(l as isize) {
                            let lm = lm_index(l, m);
                            let y = ylm[lm];
                            coeffs[i][c_base + lm] += rad * y;
                            if need_deriv {
                                let dy = dylm[lm];
                                pair_dcoeffs[p_idx][dc_base + lm] = [
                                    drad * ur[0] * y + rad * dy[0],
                                    drad * ur[1] * y + rad * dy[1],
                                    drad * ur[2] * y + rad * dy[2],
                                ];
                            }
                        }
                    }
                }
            }
        }

        Ok(SphericalExpansionData {
            atom_species,
            coeffs,
            pair_dcoeffs,
        })
    }

    /// Evaluate per-atom SOAP power spectra `P[atom, feat]` and optional pre-normalized rows.
    pub fn eval_per_atom_with_nl(
        &self,
        sys: &SystemView<'_>,
        nl: &NeighborList,
    ) -> Result<Array2<f64>, DescError> {
        let n_atoms = sys.n_atoms();
        let n_r = self.config.max_radial;
        let l_max = self.config.max_angular;
        let nlm = n_lm(l_max);
        let n_chan = self.n_species * n_r;
        let exp = self.compute_expansion(sys, nl, false)?;

        let mut out = Array2::<f64>::zeros((n_atoms, self.d_atom));
        for i in 0..n_atoms {
            let ci = &exp.coeffs[i];
            let mut feat = 0usize;
            for c1 in 0..n_chan {
                let b1 = c1 * nlm;
                for c2 in c1..n_chan {
                    let b2 = c2 * nlm;
                    let sym_w = if self.config.off_diagonal_sqrt2 && c1 != c2 {
                        SQRT_2
                    } else {
                        1.0
                    };
                    for l in self.l_start..=l_max {
                        let inv_sqrt_2l1 = 1.0 / ((2 * l + 1) as f64).sqrt();
                        let mut dot = 0.0;
                        let m_start = l * l;
                        let m_end = m_start + 2 * l + 1;
                        for lm in m_start..m_end {
                            dot += ci[b1 + lm] * ci[b2 + lm];
                        }
                        out[[i, feat]] = sym_w * inv_sqrt_2l1 * dot;
                        feat += 1;
                    }
                }
            }
            if matches!(self.config.aggregation, Aggregation::PerAtom) {
                apply_norm_inplace(out.row_mut(i).as_slice_mut().unwrap(), self.config.normalization);
            }
        }
        Ok(out)
    }

    /// Evaluate sparse per-atom atomic environments and moving-atom Jacobian blocks
    /// (directly serving `gpridge`'s `SupportedAtomicEnvironments`).
    pub fn eval_sparse_environments(
        &self,
        sys: &SystemView<'_>,
    ) -> Result<SparseAtomEnvironments, DescError> {
        if let Some(scaled) = self.resolve_for_system(sys)? {
            return scaled.eval_sparse_environments(sys);
        }
        let nl = build_neighbor_list(sys, self.config.cutoff)?;
        let exp = self.compute_expansion(sys, &nl, true)?;

        let n_atoms = sys.n_atoms();
        let n_r = self.config.max_radial;
        let l_max = self.config.max_angular;
        let nlm = n_lm(l_max);
        let n_chan = self.n_species * n_r;

        // Map global atom index -> moving-atom slot (None if frozen)
        let mut atom_to_mov: Vec<Option<usize>> = vec![None; n_atoms];
        let mut mov_count = 0usize;
        for i in 0..n_atoms {
            let is_mov = sys.moving_mask.is_none_or(|m| m[i]);
            if is_mov {
                atom_to_mov[i] = Some(mov_count);
                mov_count += 1;
            }
        }

        let mut features = Array2::<f64>::zeros((n_atoms, self.d_atom));
        let mut center_indices = Vec::with_capacity(n_atoms);
        let mut center_species = Vec::with_capacity(n_atoms);
        let mut support = Vec::with_capacity(n_atoms);
        let mut jacobian_blocks = Vec::with_capacity(n_atoms);

        for i in 0..n_atoms {
            center_indices.push(i);
            center_species.push(sys.species.map_or(0, |s| s[i]));

            // Build sorted unique moving-atom support for center i: {i} U {j in N(i)} intersected with moving
            let mut sup: Vec<usize> = Vec::new();
            if let Some(mi) = atom_to_mov[i] {
                sup.push(mi);
            }
            for p in nl.neighbors_of(i) {
                if let Some(mj) = atom_to_mov[p.j] {
                    sup.push(mj);
                }
            }
            sup.sort_unstable();
            sup.dedup();

            let mut block = Array3::<f64>::zeros((sup.len(), 3, self.d_atom));
            let ci = &exp.coeffs[i];

            // Compute raw power spectrum and raw derivative wrt every moving atom in support
            let mut raw_p = vec![0.0; self.d_atom];
            let mut feat = 0usize;
            for c1 in 0..n_chan {
                let b1 = c1 * nlm;
                for c2 in c1..n_chan {
                    let b2 = c2 * nlm;
                    let sym_w = if self.config.off_diagonal_sqrt2 && c1 != c2 {
                        SQRT_2
                    } else {
                        1.0
                    };
                    for l in self.l_start..=l_max {
                        let scale = sym_w / ((2 * l + 1) as f64).sqrt();
                        let m_start = l * l;
                        let m_end = m_start + 2 * l + 1;
                        let mut dot = 0.0;
                        for lm in m_start..m_end {
                            dot += ci[b1 + lm] * ci[b2 + lm];
                        }
                        raw_p[feat] = scale * dot;
                        feat += 1;
                    }
                }
            }

            // Accumulate pair derivatives into block[slot, xyz, feat]
            let start = nl.offsets[i];
            let end = nl.offsets[i + 1];
            let slot_i = atom_to_mov[i].and_then(|mi| sup.binary_search(&mi).ok());
            for p_idx in start..end {
                let p = nl.pairs[p_idx];
                let slot_j = atom_to_mov[p.j].and_then(|mj| sup.binary_search(&mj).ok());
                if slot_i.is_none() && slot_j.is_none() {
                    continue;
                }
                let sp_j = exp.atom_species[p.j];
                let dcp = &exp.pair_dcoeffs[p_idx];

                let mut feat = 0usize;
                for c1 in 0..n_chan {
                    let sp1 = c1 / n_r;
                    let n1 = c1 % n_r;
                    let b1 = c1 * nlm;
                    for c2 in c1..n_chan {
                        let sp2 = c2 / n_r;
                        let n2 = c2 % n_r;
                        if sp1 != sp_j && sp2 != sp_j {
                            feat += l_max + 1 - self.l_start;
                            continue;
                        }
                        let b2 = c2 * nlm;
                        let sym_w = if self.config.off_diagonal_sqrt2 && c1 != c2 {
                            SQRT_2
                        } else {
                            1.0
                        };
                        for l in self.l_start..=l_max {
                            let scale = sym_w / ((2 * l + 1) as f64).sqrt();
                            let m_start = l * l;
                            let m_end = m_start + 2 * l + 1;
                            let mut gvec = [0.0f64; 3];
                            if sp1 == sp_j {
                                let d1 = n1 * nlm;
                                for lm in m_start..m_end {
                                    let c2v = ci[b2 + lm];
                                    let dv = dcp[d1 + lm];
                                    gvec[0] += dv[0] * c2v;
                                    gvec[1] += dv[1] * c2v;
                                    gvec[2] += dv[2] * c2v;
                                }
                            }
                            if sp2 == sp_j {
                                let d2 = n2 * nlm;
                                for lm in m_start..m_end {
                                    let c1v = ci[b1 + lm];
                                    let dv = dcp[d2 + lm];
                                    gvec[0] += c1v * dv[0];
                                    gvec[1] += c1v * dv[1];
                                    gvec[2] += c1v * dv[2];
                                }
                            }
                            gvec[0] *= scale;
                            gvec[1] *= scale;
                            gvec[2] *= scale;
                            // vec_ij = r_j - r_i + shift => d/dr_j = +gvec, d/dr_i = -gvec
                            if let Some(sj) = slot_j {
                                block[[sj, 0, feat]] += gvec[0];
                                block[[sj, 1, feat]] += gvec[1];
                                block[[sj, 2, feat]] += gvec[2];
                            }
                            if let Some(si) = slot_i {
                                block[[si, 0, feat]] -= gvec[0];
                                block[[si, 1, feat]] -= gvec[1];
                                block[[si, 2, feat]] -= gvec[2];
                            }
                            feat += 1;
                        }
                    }
                }
            }

            // Apply per-atom normalization + chain rule on block if PerAtom normalization requested
            if self.config.normalization != Normalization::None {
                let (normed, scale_vec, norm2) =
                    eval_norm_factors(&raw_p, self.config.normalization);
                for f in 0..self.d_atom {
                    features[[i, f]] = normed[f];
                }
                if norm2 > 0.0 {
                    for s_idx in 0..sup.len() {
                        for xyz in 0..3 {
                            let mut p_dot_dp = 0.0;
                            for f in 0..self.d_atom {
                                p_dot_dp += raw_p[f] * block[[s_idx, xyz, f]];
                            }
                            let (a, b) = scale_vec;
                            for f in 0..self.d_atom {
                                block[[s_idx, xyz, f]] =
                                    a * block[[s_idx, xyz, f]] - b * raw_p[f] * p_dot_dp;
                            }
                        }
                    }
                }
            } else {
                for f in 0..self.d_atom {
                    features[[i, f]] = raw_p[f];
                }
            }

            support.push(sup);
            jacobian_blocks.push(block);
        }

        Ok(SparseAtomEnvironments {
            features,
            center_indices,
            center_species,
            support,
            jacobian_blocks,
        })
    }
}

struct SphericalExpansionData {
    atom_species: Vec<usize>,
    coeffs: Vec<Vec<f64>>,
    pair_dcoeffs: Vec<Vec<[f64; 3]>>,
}

/// Apply normalization in place to a vector.
pub(crate) fn apply_norm_inplace(v: &mut [f64], norm: Normalization) {
    let n2: f64 = v.iter().map(|x| x * x).sum();
    match norm {
        Normalization::None => {}
        Normalization::L2Unit => {
            if n2 > 1e-30 {
                let inv = 1.0 / n2.sqrt();
                for x in v {
                    *x *= inv;
                }
            }
        }
        Normalization::ContractiveL2 => {
            // x / sqrt(1 + ||x||^2) (smooth everywhere including x = 0!)
            let inv = 1.0 / (1.0 + n2).sqrt();
            for x in v {
                *x *= inv;
            }
        }
    }
}

/// Return `(normalized_v, (a, b), norm2)` such that `d(norm(v)) = a * dv - b * v * (v . dv)`.
pub(crate) fn eval_norm_factors(v: &[f64], norm: Normalization) -> (Vec<f64>, (f64, f64), f64) {
    let n2: f64 = v.iter().map(|x| x * x).sum();
    match norm {
        Normalization::None => (v.to_vec(), (1.0, 0.0), n2),
        Normalization::L2Unit => {
            if n2 <= 1e-30 {
                return (v.to_vec(), (0.0, 0.0), 0.0);
            }
            let inv = 1.0 / n2.sqrt();
            let inv3 = inv / n2;
            let out = v.iter().map(|&x| x * inv).collect();
            (out, (inv, inv3), n2)
        }
        Normalization::ContractiveL2 => {
            let denom = (1.0 + n2).sqrt();
            let inv = 1.0 / denom;
            let inv3 = inv / (1.0 + n2);
            let out = v.iter().map(|&x| x * inv).collect();
            (out, (inv, inv3), 1.0 + n2)
        }
    }
}

impl Descriptor for SoapDescriptor {
    fn schema(&self) -> &DescriptorSchema {
        &self.schema
    }

    fn dim_for_system(&self, sys: &SystemView<'_>) -> Result<usize, DescError> {
        let n = sys.n_atoms();
        match self.config.aggregation {
            Aggregation::PerAtom | Aggregation::SpeciesLeftover => Ok(n * self.d_atom),
            Aggregation::SystemMean | Aggregation::SystemSum => Ok(self.d_atom),
            Aggregation::SpeciesMean => Ok(self.n_species * self.d_atom),
        }
    }

    fn eval(&self, sys: &SystemView<'_>, out: &mut [f64]) -> Result<(), DescError> {
        if let Some(scaled) = self.resolve_for_system(sys)? {
            return scaled.eval(sys, out);
        }
        let d = self.dim_for_system(sys)?;
        if out.len() != d {
            return Err(DescError::DimensionMismatch {
                expected: d,
                got: out.len(),
            });
        }
        let n = sys.n_atoms();
        if n == 0 {
            out.fill(0.0);
            return Ok(());
        }
        let nl = build_neighbor_list(sys, self.config.cutoff)?;
        let per_atom = self.eval_per_atom_with_nl(sys, &nl)?;
        aggregate_values(
            &per_atom,
            sys,
            &self.config.species_vocab,
            self.n_species,
            self.config.aggregation,
            self.config.normalization,
            out,
        )
    }

    fn eval_with_jacobian(
        &self,
        sys: &SystemView<'_>,
        val_out: &mut [f64],
        jac_out: &mut ArrayViewMut2<'_, f64>,
    ) -> Result<(), DescError> {
        if let Some(scaled) = self.resolve_for_system(sys)? {
            return scaled.eval_with_jacobian(sys, val_out, jac_out);
        }
        let d = self.dim_for_system(sys)?;
        let n_dof = 3 * sys.n_moving();
        if val_out.len() != d {
            return Err(DescError::DimensionMismatch {
                expected: d,
                got: val_out.len(),
            });
        }
        if jac_out.nrows() != d || jac_out.ncols() != n_dof {
            return Err(DescError::DimensionMismatch {
                expected: d * n_dof,
                got: jac_out.len(),
            });
        }
        jac_out.fill(0.0);
        let n = sys.n_atoms();
        if n == 0 {
            val_out.fill(0.0);
            return Ok(());
        }

        // Compute raw (unnormalized) per-atom sparse environments when aggregating at system/species level,
        // or normalized per-atom directly when Aggregation::PerAtom.
        let mut raw_cfg = self.config.clone();
        if !matches!(self.config.aggregation, Aggregation::PerAtom) {
            raw_cfg.normalization = Normalization::None;
        }
        let raw_plan = SoapDescriptor::new(raw_cfg)?;
        let env = raw_plan.eval_sparse_environments(sys)?;

        match self.config.aggregation {
            Aggregation::PerAtom => {
                for i in 0..n {
                    let row_off = i * self.d_atom;
                    for f in 0..self.d_atom {
                        val_out[row_off + f] = env.features[[i, f]];
                    }
                    let sup = &env.support[i];
                    let blk = &env.jacobian_blocks[i];
                    for (s_idx, &mov_atom) in sup.iter().enumerate() {
                        let c_off = 3 * mov_atom;
                        for xyz in 0..3 {
                            for f in 0..self.d_atom {
                                jac_out[[row_off + f, c_off + xyz]] += blk[[s_idx, xyz, f]];
                            }
                        }
                    }
                }
            }
            Aggregation::SystemMean | Aggregation::SystemSum => {
                let w = if matches!(self.config.aggregation, Aggregation::SystemMean) {
                    1.0 / (n as f64)
                } else {
                    1.0
                };
                let mut raw_val = vec![0.0; self.d_atom];
                for i in 0..n {
                    for f in 0..self.d_atom {
                        raw_val[f] += w * env.features[[i, f]];
                    }
                    let sup = &env.support[i];
                    let blk = &env.jacobian_blocks[i];
                    for (s_idx, &mov_atom) in sup.iter().enumerate() {
                        let c_off = 3 * mov_atom;
                        for xyz in 0..3 {
                            for f in 0..self.d_atom {
                                jac_out[[f, c_off + xyz]] += w * blk[[s_idx, xyz, f]];
                            }
                        }
                    }
                }
                apply_norm_and_chain_jacobian(&raw_val, self.config.normalization, val_out, jac_out);
            }
            Aggregation::SpeciesMean => {
                let mut counts = vec![0usize; self.n_species];
                let mut atom_sp = vec![0usize; n];
                if !self.config.species_vocab.is_empty() {
                    let sp = sys.species.ok_or_else(|| {
                        DescError::InvalidGeometry("species required for SpeciesMean".into())
                    })?;
                    for i in 0..n {
                        atom_sp[i] = self.species_slot(sp[i])?;
                        counts[atom_sp[i]] += 1;
                    }
                } else {
                    counts[0] = n;
                }
                let mut raw_val = vec![0.0; d];
                for i in 0..n {
                    let s = atom_sp[i];
                    let w = 1.0 / (counts[s].max(1) as f64);
                    let row_off = s * self.d_atom;
                    for f in 0..self.d_atom {
                        raw_val[row_off + f] += w * env.features[[i, f]];
                    }
                    let sup = &env.support[i];
                    let blk = &env.jacobian_blocks[i];
                    for (s_idx, &mov_atom) in sup.iter().enumerate() {
                        let c_off = 3 * mov_atom;
                        for xyz in 0..3 {
                            for f in 0..self.d_atom {
                                jac_out[[row_off + f, c_off + xyz]] += w * blk[[s_idx, xyz, f]];
                            }
                        }
                    }
                }
                apply_norm_and_chain_jacobian(&raw_val, self.config.normalization, val_out, jac_out);
            }
            Aggregation::SpeciesLeftover => {
                // p_i - mu_{species(i)} (anneal leftover hop)
                let mut counts = vec![0usize; self.n_species];
                let mut atom_sp = vec![0usize; n];
                if !self.config.species_vocab.is_empty() {
                    let sp = sys.species.ok_or_else(|| {
                        DescError::InvalidGeometry("species required for SpeciesLeftover".into())
                    })?;
                    for i in 0..n {
                        atom_sp[i] = self.species_slot(sp[i])?;
                        counts[atom_sp[i]] += 1;
                    }
                } else {
                    counts[0] = n;
                }
                let mut sp_mean = vec![vec![0.0; self.d_atom]; self.n_species];
                let mut sp_mean_jac = vec![Array2::<f64>::zeros((self.d_atom, n_dof)); self.n_species];
                for i in 0..n {
                    let s = atom_sp[i];
                    let w = 1.0 / (counts[s].max(1) as f64);
                    for f in 0..self.d_atom {
                        sp_mean[s][f] += w * env.features[[i, f]];
                    }
                    let sup = &env.support[i];
                    let blk = &env.jacobian_blocks[i];
                    for (s_idx, &mov_atom) in sup.iter().enumerate() {
                        let c_off = 3 * mov_atom;
                        for xyz in 0..3 {
                            for f in 0..self.d_atom {
                                sp_mean_jac[s][[f, c_off + xyz]] += w * blk[[s_idx, xyz, f]];
                            }
                        }
                    }
                }
                let mut raw_val = vec![0.0; d];
                for i in 0..n {
                    let s = atom_sp[i];
                    let row_off = i * self.d_atom;
                    for f in 0..self.d_atom {
                        raw_val[row_off + f] = env.features[[i, f]] - sp_mean[s][f];
                    }
                    for c in 0..n_dof {
                        for f in 0..self.d_atom {
                            jac_out[[row_off + f, c]] -= sp_mean_jac[s][[f, c]];
                        }
                    }
                    let sup = &env.support[i];
                    let blk = &env.jacobian_blocks[i];
                    for (s_idx, &mov_atom) in sup.iter().enumerate() {
                        let c_off = 3 * mov_atom;
                        for xyz in 0..3 {
                            for f in 0..self.d_atom {
                                jac_out[[row_off + f, c_off + xyz]] += blk[[s_idx, xyz, f]];
                            }
                        }
                    }
                }
                apply_norm_and_chain_jacobian(&raw_val, self.config.normalization, val_out, jac_out);
            }
        }
        Ok(())
    }
}

pub(crate) fn aggregate_values(
    per_atom: &Array2<f64>,
    sys: &SystemView<'_>,
    species_vocab: &[u32],
    n_species: usize,
    aggregation: Aggregation,
    normalization: Normalization,
    out: &mut [f64],
) -> Result<(), DescError> {
    let n = per_atom.nrows();
    let d_atom = per_atom.ncols();
    out.fill(0.0);
    match aggregation {
        Aggregation::PerAtom => {
            for i in 0..n {
                for f in 0..d_atom {
                    out[i * d_atom + f] = per_atom[[i, f]];
                }
            }
        }
        Aggregation::SystemMean | Aggregation::SystemSum => {
            let w = if matches!(aggregation, Aggregation::SystemMean) {
                1.0 / (n as f64)
            } else {
                1.0
            };
            for i in 0..n {
                for f in 0..d_atom {
                    out[f] += w * per_atom[[i, f]];
                }
            }
            apply_norm_inplace(out, normalization);
        }
        Aggregation::SpeciesMean => {
            let mut counts = vec![0usize; n_species];
            let mut atom_sp = vec![0usize; n];
            if !species_vocab.is_empty() {
                let sp = sys.species.ok_or_else(|| {
                    DescError::InvalidGeometry("species required for SpeciesMean".into())
                })?;
                for i in 0..n {
                    let s = species_vocab.binary_search(&sp[i]).map_err(|_| {
                        DescError::InvalidGeometry(format!("species Z={} not in vocab", sp[i]))
                    })?;
                    atom_sp[i] = s;
                    counts[s] += 1;
                }
            } else {
                counts[0] = n;
            }
            for i in 0..n {
                let s = atom_sp[i];
                let w = 1.0 / (counts[s].max(1) as f64);
                for f in 0..d_atom {
                    out[s * d_atom + f] += w * per_atom[[i, f]];
                }
            }
            apply_norm_inplace(out, normalization);
        }
        Aggregation::SpeciesLeftover => {
            let mut counts = vec![0usize; n_species];
            let mut atom_sp = vec![0usize; n];
            if !species_vocab.is_empty() {
                let sp = sys.species.ok_or_else(|| {
                    DescError::InvalidGeometry("species required for SpeciesLeftover".into())
                })?;
                for i in 0..n {
                    let s = species_vocab.binary_search(&sp[i]).map_err(|_| {
                        DescError::InvalidGeometry(format!("species Z={} not in vocab", sp[i]))
                    })?;
                    atom_sp[i] = s;
                    counts[s] += 1;
                }
            } else {
                counts[0] = n;
            }
            let mut sp_mean = vec![vec![0.0; d_atom]; n_species];
            for i in 0..n {
                let s = atom_sp[i];
                let w = 1.0 / (counts[s].max(1) as f64);
                for f in 0..d_atom {
                    sp_mean[s][f] += w * per_atom[[i, f]];
                }
            }
            for i in 0..n {
                let s = atom_sp[i];
                for f in 0..d_atom {
                    out[i * d_atom + f] = per_atom[[i, f]] - sp_mean[s][f];
                }
            }
            apply_norm_inplace(out, normalization);
        }
    }
    Ok(())
}

pub(crate) fn apply_norm_and_chain_jacobian(
    raw_val: &[f64],
    normalization: Normalization,
    val_out: &mut [f64],
    jac_out: &mut ArrayViewMut2<'_, f64>,
) {
    if normalization == Normalization::None {
        val_out.copy_from_slice(raw_val);
        return;
    }
    let (normed, (a, b), norm2) = eval_norm_factors(raw_val, normalization);
    val_out.copy_from_slice(&normed);
    if norm2 <= 0.0 {
        jac_out.fill(0.0);
        return;
    }
    let d = raw_val.len();
    let n_dof = jac_out.ncols();
    for c in 0..n_dof {
        let mut v_dot_j = 0.0;
        for r in 0..d {
            v_dot_j += raw_val[r] * jac_out[[r, c]];
        }
        for r in 0..d {
            jac_out[[r, c]] = a * jac_out[[r, c]] - b * raw_val[r] * v_dot_j;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::system::CellSpec;

    #[test]
    fn soap_e3_invariance_and_fd_jacobian() {
        // 3-atom HCN-like multi-species geometry
        let pos = [[0.0, 0.0, 0.0], [1.15, 0.05, -0.02], [-1.06, 0.12, 0.08]];
        let species = [6u32, 7, 1];
        let sys = SystemView::new(&pos, Some(&species), CellSpec::Free, None).unwrap();

        let cfg = SoapConfig {
            cutoff: 4.0,
            smoothing: CutoffSmoothing::ShiftedCosine { width: 0.5 },
            gaussian_width: 0.35,
            max_radial: 4,
            max_angular: 3,
            radial_basis: RadialBasisKind::Gto,
            species_vocab: vec![1, 6, 7],
            aggregation: Aggregation::SystemMean,
            normalization: Normalization::ContractiveL2,
            ..Default::default()
        };
        let soap = SoapDescriptor::new(cfg).unwrap();
        let (v0, jac) = soap.compute_with_jacobian(&sys).unwrap();

        // 1. Translation invariance
        let pos_t: Vec<[f64; 3]> = pos
            .iter()
            .map(|p| [p[0] + 3.7, p[1] - 2.1, p[2] + 9.4])
            .collect();
        let sys_t = SystemView::new(&pos_t, Some(&species), CellSpec::Free, None).unwrap();
        let vt = soap.compute(&sys_t).unwrap();
        for (a, b) in v0.iter().zip(vt.iter()) {
            assert!((a - b).abs() < 1e-12);
        }

        // 2. Arbitrary SO(3) rotation invariance
        let th = 0.87f64;
        let ph = -1.23f64;
        let rot = |p: [f64; 3]| {
            let x1 = p[0] * th.cos() - p[1] * th.sin();
            let y1 = p[0] * th.sin() + p[1] * th.cos();
            let z1 = p[2];
            [
                x1,
                y1 * ph.cos() - z1 * ph.sin(),
                y1 * ph.sin() + z1 * ph.cos(),
            ]
        };
        let pos_r: Vec<[f64; 3]> = pos.iter().copied().map(rot).collect();
        let sys_r = SystemView::new(&pos_r, Some(&species), CellSpec::Free, None).unwrap();
        let vr = soap.compute(&sys_r).unwrap();
        for (a, b) in v0.iter().zip(vr.iter()) {
            assert!(
                (a - b).abs() < 1e-11,
                "SO(3) invariance violated: {a} vs {b}"
            );
        }

        // 3. Central finite-difference Jacobian verification
        let h = 1e-6;
        for atom in 0..pos.len() {
            for axis in 0..3 {
                let mut pp = pos;
                let mut pm = pos;
                pp[atom][axis] += h;
                pm[atom][axis] -= h;
                let vp = soap
                    .compute(&SystemView::new(&pp, Some(&species), CellSpec::Free, None).unwrap())
                    .unwrap();
                let vm = soap
                    .compute(&SystemView::new(&pm, Some(&species), CellSpec::Free, None).unwrap())
                    .unwrap();
                let col = 3 * atom + axis;
                for r in 0..v0.len() {
                    let fd = (vp[r] - vm[r]) / (2.0 * h);
                    let err = (jac[[r, col]] - fd).abs();
                    assert!(
                        err < 1e-7 * (1.0 + fd.abs()),
                        "SOAP Jacobian mismatch at [{r},{col}]: analytic={}, fd={fd}",
                        jac[[r, col]]
                    );
                }
            }
        }
    }

    #[test]
    fn soap_periodic_triclinic_fd_jacobian() {
        let pos = [
            [0.3, 0.4, 0.2],
            [1.8, 0.5, 0.4],
            [0.9, 1.9, 0.7],
            [2.4, 1.7, 2.1],
        ];
        let cell = CellSpec::Triclinic {
            vectors: [[4.5, 0.0, 0.0], [0.6, 4.3, 0.0], [0.2, 0.3, 4.4]],
            periodic: [true, true, true],
        };
        let mask = [true, true, false, true]; // atom 2 frozen!
        let sys = SystemView::new(&pos, None, cell, Some(&mask)).unwrap();
        let soap = SoapDescriptor::new(SoapConfig {
            cutoff: 3.5,
            smoothing: CutoffSmoothing::PolynomialC2 { width: 0.6 },
            gaussian_width: 0.4,
            max_radial: 3,
            max_angular: 2,
            radial_basis: RadialBasisKind::Chebyshev,
            aggregation: Aggregation::SystemMean,
            ..Default::default()
        })
        .unwrap();
        let (v0, jac) = soap.compute_with_jacobian(&sys).unwrap();
        assert_eq!(jac.ncols(), 9); // 3 moving atoms * 3

        let mov = sys.moving_indices();
        let h = 1e-6;
        for (m_slot, &atom) in mov.iter().enumerate() {
            for axis in 0..3 {
                let mut pp = pos;
                let mut pm = pos;
                pp[atom][axis] += h;
                pm[atom][axis] -= h;
                let vp = soap
                    .compute(&SystemView::new(&pp, None, cell, Some(&mask)).unwrap())
                    .unwrap();
                let vm = soap
                    .compute(&SystemView::new(&pm, None, cell, Some(&mask)).unwrap())
                    .unwrap();
                let col = 3 * m_slot + axis;
                for r in 0..v0.len() {
                    let fd = (vp[r] - vm[r]) / (2.0 * h);
                    assert!(
                        (jac[[r, col]] - fd).abs() < 1e-7 * (1.0 + fd.abs()),
                        "periodic SOAP Jacobian mismatch at [{r},{col}]: analytic={}, fd={fd}",
                        jac[[r, col]]
                    );
                }
            }
        }
    }
}
