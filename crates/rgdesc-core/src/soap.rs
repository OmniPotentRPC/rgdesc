//! Smooth Overlap of Atomic Positions (SOAP, \(\nu=2\)) power spectrum with exact
//! analytic dense Jacobians, sparse per-atom support Jacobians, and matrix-free JVP/VJP.

use crate::error::DescError;
use crate::neighbors::{NeighborList, build_neighbor_list, median_nearest_neighbor_distance};
use crate::schema::{Aggregation, DescriptorSchema, Normalization};
use crate::spherical::{
    CutoffSmoothing, RadialBasis, RadialBasisKind, lm_index, n_lm,
    real_spherical_harmonics_and_grad, real_spherical_harmonics_and_grad_jet,
};
use crate::system::SystemView;
use crate::traits::{Descriptor, SparseAtomEnvironments};
use ndarray::{Array2, Array3, ArrayViewMut2};
use rgsafemath_core::{blue_norm2, unit_roundoff};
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
    fn resolve_for_system(
        &self,
        sys: &SystemView<'_>,
    ) -> Result<Option<SoapDescriptor>, DescError> {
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

    fn resolve_atom_species(&self, sys: &SystemView<'_>) -> Result<Vec<usize>, DescError> {
        let n_atoms = sys.n_atoms();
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
        Ok(atom_species)
    }

    fn species_counts(&self, atom_species: &[usize]) -> Vec<usize> {
        let mut counts = vec![0usize; self.n_species];
        for &s in atom_species {
            counts[s] += 1;
        }
        counts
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
        let atom_species = self.resolve_atom_species(sys)?;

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
                    coeffs[i][chan * nlm] +=
                        self.config.center_atom_weight * center_radial[n] * y00;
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
                apply_norm_inplace(
                    out.row_mut(i).as_slice_mut().unwrap(),
                    self.config.normalization,
                );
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
    let n = blue_norm2(v);
    let eps = 2.0 * unit_roundoff();
    match norm {
        Normalization::None => {}
        Normalization::L2Unit => {
            if n > eps {
                let inv = 1.0 / n;
                for x in v {
                    *x *= inv;
                }
            }
        }
        Normalization::ContractiveL2 => {
            // x / sqrt(1 + ||x||^2) (smooth everywhere including x = 0!)
            let inv = 1.0 / n.hypot(1.0);
            for x in v {
                *x *= inv;
            }
        }
    }
}

/// Return `(normalized_v, (a, b), norm2)` such that `d(norm(v)) = a * dv - b * v * (v . dv)`.
pub(crate) fn eval_norm_factors(v: &[f64], norm: Normalization) -> (Vec<f64>, (f64, f64), f64) {
    let n = blue_norm2(v);
    let eps = 2.0 * unit_roundoff();
    match norm {
        Normalization::None => (v.to_vec(), (1.0, 0.0), n * n),
        Normalization::L2Unit => {
            if n <= eps {
                return (v.to_vec(), (0.0, 0.0), 0.0);
            }
            let inv = 1.0 / n;
            let inv3 = inv * inv * inv;
            let out = v.iter().map(|&x| x * inv).collect();
            (out, (inv, inv3), n * n)
        }
        Normalization::ContractiveL2 => {
            let denom = n.hypot(1.0);
            let inv = 1.0 / denom;
            let inv3 = inv * inv * inv;
            let out = v.iter().map(|&x| x * inv).collect();
            (out, (inv, inv3), denom * denom)
        }
    }
}

/// Exact second-order forward chain rule through `Normalization` (`None`, `L2Unit`, `ContractiveL2`).
///
/// For `q(p) = p / r` with `r = ||p||` (`L2Unit`) or `r = sqrt(1 + ||p||^2)` (`ContractiveL2`),
/// writes `out = D^2 q[u, v]` given `(raw, dp_u, dp_v, d2p_uv)`.
pub(crate) fn apply_norm_second_order(
    raw: &[f64],
    dp_u: &[f64],
    dp_v: &[f64],
    d2p_uv: &[f64],
    norm: Normalization,
    out: &mut [f64],
) {
    if norm == Normalization::None {
        out.copy_from_slice(d2p_uv);
        return;
    }
    let norm_raw = blue_norm2(raw);
    let eps = 2.0 * unit_roundoff();
    let r = match norm {
        Normalization::None => unreachable!(),
        Normalization::L2Unit => {
            if norm_raw <= eps {
                out.fill(0.0);
                return;
            }
            norm_raw
        }
        Normalization::ContractiveL2 => norm_raw.hypot(1.0),
    };
    let inv = 1.0 / r;
    let inv2 = inv * inv;
    let mut s_u = 0.0;
    let mut s_v = 0.0;
    let mut p_hat_dot_d2p = 0.0;
    let mut dp_dot = 0.0;
    for k in 0..raw.len() {
        let ph = raw[k] * inv;
        s_u += ph * dp_u[k];
        s_v += ph * dp_v[k];
        p_hat_dot_d2p += ph * d2p_uv[k];
        dp_dot += dp_u[k] * dp_v[k];
    }
    let ph_coeff = (3.0 * s_u * s_v - dp_dot) * inv2 - p_hat_dot_d2p * inv;
    for k in 0..raw.len() {
        let ph = raw[k] * inv;
        out[k] = inv * d2p_uv[k] - inv2 * (s_v * dp_u[k] + s_u * dp_v[k]) + ph_coeff * ph;
    }
}

/// Exact forward-over-reverse adjoint jet `(p_bar, dp_bar_v)` through `Normalization`
/// (`None`, `L2Unit`, `ContractiveL2`) for constant output cotangent `w` and tangent `dp_v`.
pub(crate) fn pullback_norm_jet(
    raw: &[f64],
    dp_v: &[f64],
    w: &[f64],
    norm: Normalization,
    p_bar: &mut [f64],
    dp_bar_v: &mut [f64],
) {
    if norm == Normalization::None {
        p_bar.copy_from_slice(w);
        dp_bar_v.fill(0.0);
        return;
    }
    let norm_raw = blue_norm2(raw);
    let eps = 2.0 * unit_roundoff();
    let r = match norm {
        Normalization::None => unreachable!(),
        Normalization::L2Unit => {
            if norm_raw <= eps {
                p_bar.fill(0.0);
                dp_bar_v.fill(0.0);
                return;
            }
            norm_raw
        }
        Normalization::ContractiveL2 => norm_raw.hypot(1.0),
    };
    let inv = 1.0 / r;
    let inv2 = inv * inv;
    let mut s_v = 0.0;
    let mut g = 0.0;
    let mut dg_v = 0.0;
    for k in 0..raw.len() {
        let ph = raw[k] * inv;
        s_v += ph * dp_v[k];
        g += ph * w[k];
        dg_v += dp_v[k] * w[k];
    }
    let ph_coeff = (3.0 * s_v * g - dg_v) * inv2;
    for k in 0..raw.len() {
        let ph = raw[k] * inv;
        p_bar[k] = inv * (w[k] - g * ph);
        dp_bar_v[k] = -inv2 * s_v * w[k] + ph_coeff * ph - inv2 * g * dp_v[k];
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
                apply_norm_and_chain_jacobian(
                    &raw_val,
                    self.config.normalization,
                    val_out,
                    jac_out,
                );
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
                apply_norm_and_chain_jacobian(
                    &raw_val,
                    self.config.normalization,
                    val_out,
                    jac_out,
                );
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
                let mut sp_mean_jac =
                    vec![Array2::<f64>::zeros((self.d_atom, n_dof)); self.n_species];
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
                apply_norm_and_chain_jacobian(
                    &raw_val,
                    self.config.normalization,
                    val_out,
                    jac_out,
                );
            }
        }
        Ok(())
    }

    fn eval_sparse_environments(
        &self,
        sys: &SystemView<'_>,
    ) -> Result<SparseAtomEnvironments, DescError> {
        SoapDescriptor::eval_sparse_environments(self, sys)
    }

    fn supports_second_order(&self) -> bool {
        true
    }

    fn directional_second_derivative(
        &self,
        sys: &SystemView<'_>,
        u: &[f64],
        v: &[f64],
        out: &mut [f64],
    ) -> Result<(), DescError> {
        if let Some(scaled) = self.resolve_for_system(sys)? {
            return scaled.directional_second_derivative(sys, u, v, out);
        }
        let d = self.dim_for_system(sys)?;
        let n_dof = 3 * sys.n_moving();
        if u.len() != n_dof {
            return Err(DescError::DimensionMismatch {
                expected: n_dof,
                got: u.len(),
            });
        }
        if v.len() != n_dof {
            return Err(DescError::DimensionMismatch {
                expected: n_dof,
                got: v.len(),
            });
        }
        if out.len() != d {
            return Err(DescError::DimensionMismatch {
                expected: d,
                got: out.len(),
            });
        }
        let n_atoms = sys.n_atoms();
        if n_atoms == 0 {
            out.fill(0.0);
            return Ok(());
        }

        let atom_species = self.resolve_atom_species(sys)?;
        let nl = build_neighbor_list(sys, self.config.cutoff)?;

        let mut u_atom = vec![[0.0f64; 3]; n_atoms];
        let mut v_atom = vec![[0.0f64; 3]; n_atoms];
        let mut mc = 0usize;
        for i in 0..n_atoms {
            if sys.moving_mask.is_none_or(|m| m[i]) {
                u_atom[i] = [u[3 * mc], u[3 * mc + 1], u[3 * mc + 2]];
                v_atom[i] = [v[3 * mc], v[3 * mc + 1], v[3 * mc + 2]];
                mc += 1;
            }
        }

        let n_r = self.config.max_radial;
        let l_max = self.config.max_angular;
        let n_l_all = l_max + 1;
        let nlm = n_lm(l_max);
        let n_chan = self.n_species * n_r;

        let mut center_radial = vec![0.0; n_r];
        if self.config.center_atom_weight != 0.0 {
            self.basis.eval_center_contribution(&mut center_radial);
        }
        let y00 = 1.0 / (4.0 * PI).sqrt();

        let mut c = vec![vec![0.0f64; n_chan * nlm]; n_atoms];
        let mut dc_u = vec![vec![0.0f64; n_chan * nlm]; n_atoms];
        let mut dc_v = vec![vec![0.0f64; n_chan * nlm]; n_atoms];
        let mut d2c_uv = vec![vec![0.0f64; n_chan * nlm]; n_atoms];

        let mut g = vec![0.0; n_r * n_l_all];
        let mut dg = vec![0.0; n_r * n_l_all];
        let mut d2g = vec![0.0; n_r * n_l_all];
        let mut ylm = vec![0.0; nlm];
        let mut dylm = vec![[0.0; 3]; nlm];
        let mut dy_v = vec![0.0; nlm];
        let mut ddy_v = vec![[0.0; 3]; nlm];

        for i in 0..n_atoms {
            if self.config.center_atom_weight != 0.0 {
                let sp_i = atom_species[i];
                for n in 0..n_r {
                    let chan = sp_i * n_r + n;
                    c[i][chan * nlm] += self.config.center_atom_weight * center_radial[n] * y00;
                }
            }
            for p in nl.neighbors_of(i) {
                let r = p.dist;
                let (fc, dfc, d2fc) = self
                    .config
                    .smoothing
                    .eval_deriv_and_second(r, self.config.cutoff);
                if fc == 0.0 && dfc == 0.0 && d2fc == 0.0 {
                    continue;
                }
                let du = [
                    u_atom[p.j][0] - u_atom[i][0],
                    u_atom[p.j][1] - u_atom[i][1],
                    u_atom[p.j][2] - u_atom[i][2],
                ];
                let dv_v = [
                    v_atom[p.j][0] - v_atom[i][0],
                    v_atom[p.j][1] - v_atom[i][1],
                    v_atom[p.j][2] - v_atom[i][2],
                ];
                self.basis
                    .eval_deriv_and_second(r, &mut g, &mut dg, &mut d2g);
                real_spherical_harmonics_and_grad_jet(
                    p.vec, dv_v, l_max, &mut ylm, &mut dylm, &mut dy_v, &mut ddy_v,
                );

                let sp_j = atom_species[p.j];
                let inv_r = 1.0 / r;
                let ur = [p.vec[0] * inv_r, p.vec[1] * inv_r, p.vec[2] * inv_r];
                let dr_u = ur[0] * du[0] + ur[1] * du[1] + ur[2] * du[2];
                let dr_v = ur[0] * dv_v[0] + ur[1] * dv_v[1] + ur[2] * dv_v[2];
                let dur_v = [
                    (dv_v[0] - dr_v * ur[0]) * inv_r,
                    (dv_v[1] - dr_v * ur[1]) * inv_r,
                    (dv_v[2] - dr_v * ur[2]) * inv_r,
                ];
                let dur_v_dot_du = dur_v[0] * du[0] + dur_v[1] * du[1] + dur_v[2] * du[2];

                for n in 0..n_r {
                    let chan = sp_j * n_r + n;
                    let c_base = chan * nlm;
                    for l in 0..=l_max {
                        let g_nl = g[n * n_l_all + l];
                        let dg_nl = dg[n * n_l_all + l];
                        let d2g_nl = d2g[n * n_l_all + l];
                        let rad = fc * g_nl;
                        let drad = dfc * g_nl + fc * dg_nl;
                        let d2rad = d2fc * g_nl + 2.0 * dfc * dg_nl + fc * d2g_nl;
                        let m_start = l * l;
                        let m_end = m_start + 2 * l + 1;
                        for lm in m_start..m_end {
                            let y = ylm[lm];
                            let dy = dylm[lm];
                            let dy_v_lm = dy_v[lm];
                            let ddy_v_lm = ddy_v[lm];
                            let dy_u_lm = dy[0] * du[0] + dy[1] * du[1] + dy[2] * du[2];
                            let ddy_uv =
                                ddy_v_lm[0] * du[0] + ddy_v_lm[1] * du[1] + ddy_v_lm[2] * du[2];

                            c[i][c_base + lm] += rad * y;
                            dc_u[i][c_base + lm] += drad * dr_u * y + rad * dy_u_lm;
                            dc_v[i][c_base + lm] += drad * dr_v * y + rad * dy_v_lm;
                            d2c_uv[i][c_base + lm] += (d2rad * dr_v * y + drad * dy_v_lm) * dr_u
                                + drad * y * dur_v_dot_du
                                + drad * dr_v * dy_u_lm
                                + rad * ddy_uv;
                        }
                    }
                }
            }
        }

        // Per-atom raw power spectrum 2nd-order jets
        let mut p_raw = vec![vec![0.0f64; self.d_atom]; n_atoms];
        let mut dp_u_raw = vec![vec![0.0f64; self.d_atom]; n_atoms];
        let mut dp_v_raw = vec![vec![0.0f64; self.d_atom]; n_atoms];
        let mut d2p_uv_raw = vec![vec![0.0f64; self.d_atom]; n_atoms];
        for i in 0..n_atoms {
            let ci = &c[i];
            let cui = &dc_u[i];
            let cvi = &dc_v[i];
            let c2i = &d2c_uv[i];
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
                        let mut p_dot = 0.0;
                        let mut dpu_dot = 0.0;
                        let mut dpv_dot = 0.0;
                        let mut d2p_dot = 0.0;
                        for lm in m_start..m_end {
                            let a0 = ci[b1 + lm];
                            let b0 = ci[b2 + lm];
                            let au = cui[b1 + lm];
                            let bu = cui[b2 + lm];
                            let av = cvi[b1 + lm];
                            let bv = cvi[b2 + lm];
                            let a2 = c2i[b1 + lm];
                            let b2v = c2i[b2 + lm];
                            p_dot += a0 * b0;
                            dpu_dot += au * b0 + a0 * bu;
                            dpv_dot += av * b0 + a0 * bv;
                            d2p_dot += a2 * b0 + au * bv + av * bu + a0 * b2v;
                        }
                        p_raw[i][feat] = scale * p_dot;
                        dp_u_raw[i][feat] = scale * dpu_dot;
                        dp_v_raw[i][feat] = scale * dpv_dot;
                        d2p_uv_raw[i][feat] = scale * d2p_dot;
                        feat += 1;
                    }
                }
            }
        }

        // Exact 2nd-order chain rule through Aggregation + Normalization
        match self.config.aggregation {
            Aggregation::PerAtom => {
                for i in 0..n_atoms {
                    let off = i * self.d_atom;
                    apply_norm_second_order(
                        &p_raw[i],
                        &dp_u_raw[i],
                        &dp_v_raw[i],
                        &d2p_uv_raw[i],
                        self.config.normalization,
                        &mut out[off..off + self.d_atom],
                    );
                }
            }
            Aggregation::SystemMean | Aggregation::SystemSum => {
                let w = if matches!(self.config.aggregation, Aggregation::SystemMean) {
                    1.0 / (n_atoms as f64)
                } else {
                    1.0
                };
                let mut p_agg = vec![0.0; self.d_atom];
                let mut dp_u_agg = vec![0.0; self.d_atom];
                let mut dp_v_agg = vec![0.0; self.d_atom];
                let mut d2p_agg = vec![0.0; self.d_atom];
                for i in 0..n_atoms {
                    for f in 0..self.d_atom {
                        p_agg[f] += w * p_raw[i][f];
                        dp_u_agg[f] += w * dp_u_raw[i][f];
                        dp_v_agg[f] += w * dp_v_raw[i][f];
                        d2p_agg[f] += w * d2p_uv_raw[i][f];
                    }
                }
                apply_norm_second_order(
                    &p_agg,
                    &dp_u_agg,
                    &dp_v_agg,
                    &d2p_agg,
                    self.config.normalization,
                    out,
                );
            }
            Aggregation::SpeciesMean => {
                let counts = self.species_counts(&atom_species);
                let mut p_agg = vec![0.0; d];
                let mut dp_u_agg = vec![0.0; d];
                let mut dp_v_agg = vec![0.0; d];
                let mut d2p_agg = vec![0.0; d];
                for i in 0..n_atoms {
                    let s = atom_species[i];
                    let w = 1.0 / (counts[s].max(1) as f64);
                    let off = s * self.d_atom;
                    for f in 0..self.d_atom {
                        p_agg[off + f] += w * p_raw[i][f];
                        dp_u_agg[off + f] += w * dp_u_raw[i][f];
                        dp_v_agg[off + f] += w * dp_v_raw[i][f];
                        d2p_agg[off + f] += w * d2p_uv_raw[i][f];
                    }
                }
                apply_norm_second_order(
                    &p_agg,
                    &dp_u_agg,
                    &dp_v_agg,
                    &d2p_agg,
                    self.config.normalization,
                    out,
                );
            }
            Aggregation::SpeciesLeftover => {
                let counts = self.species_counts(&atom_species);
                let mut sp_mean = vec![vec![0.0; self.d_atom]; self.n_species];
                let mut sp_mean_u = vec![vec![0.0; self.d_atom]; self.n_species];
                let mut sp_mean_v = vec![vec![0.0; self.d_atom]; self.n_species];
                let mut sp_mean_uv = vec![vec![0.0; self.d_atom]; self.n_species];
                for i in 0..n_atoms {
                    let s = atom_species[i];
                    let w = 1.0 / (counts[s].max(1) as f64);
                    for f in 0..self.d_atom {
                        sp_mean[s][f] += w * p_raw[i][f];
                        sp_mean_u[s][f] += w * dp_u_raw[i][f];
                        sp_mean_v[s][f] += w * dp_v_raw[i][f];
                        sp_mean_uv[s][f] += w * d2p_uv_raw[i][f];
                    }
                }
                let mut p_agg = vec![0.0; d];
                let mut dp_u_agg = vec![0.0; d];
                let mut dp_v_agg = vec![0.0; d];
                let mut d2p_agg = vec![0.0; d];
                for i in 0..n_atoms {
                    let s = atom_species[i];
                    let off = i * self.d_atom;
                    for f in 0..self.d_atom {
                        p_agg[off + f] = p_raw[i][f] - sp_mean[s][f];
                        dp_u_agg[off + f] = dp_u_raw[i][f] - sp_mean_u[s][f];
                        dp_v_agg[off + f] = dp_v_raw[i][f] - sp_mean_v[s][f];
                        d2p_agg[off + f] = d2p_uv_raw[i][f] - sp_mean_uv[s][f];
                    }
                }
                apply_norm_second_order(
                    &p_agg,
                    &dp_u_agg,
                    &dp_v_agg,
                    &d2p_agg,
                    self.config.normalization,
                    out,
                );
            }
        }
        Ok(())
    }

    fn weighted_hessian_vec(
        &self,
        sys: &SystemView<'_>,
        w: &[f64],
        v: &[f64],
        out: &mut [f64],
    ) -> Result<(), DescError> {
        if let Some(scaled) = self.resolve_for_system(sys)? {
            return scaled.weighted_hessian_vec(sys, w, v, out);
        }
        let d = self.dim_for_system(sys)?;
        let n_dof = 3 * sys.n_moving();
        if w.len() != d {
            return Err(DescError::DimensionMismatch {
                expected: d,
                got: w.len(),
            });
        }
        if v.len() != n_dof {
            return Err(DescError::DimensionMismatch {
                expected: n_dof,
                got: v.len(),
            });
        }
        if out.len() != n_dof {
            return Err(DescError::DimensionMismatch {
                expected: n_dof,
                got: out.len(),
            });
        }
        out.fill(0.0);
        let n_atoms = sys.n_atoms();
        if n_atoms == 0 {
            return Ok(());
        }

        let atom_species = self.resolve_atom_species(sys)?;
        if n_dof == 0 {
            return Ok(());
        }
        let nl = build_neighbor_list(sys, self.config.cutoff)?;

        let mut atom_to_mov: Vec<Option<usize>> = vec![None; n_atoms];
        let mut v_atom = vec![[0.0f64; 3]; n_atoms];
        let mut mc = 0usize;
        for i in 0..n_atoms {
            if sys.moving_mask.is_none_or(|m| m[i]) {
                atom_to_mov[i] = Some(mc);
                v_atom[i] = [v[3 * mc], v[3 * mc + 1], v[3 * mc + 2]];
                mc += 1;
            }
        }

        let n_r = self.config.max_radial;
        let l_max = self.config.max_angular;
        let n_l_all = l_max + 1;
        let nlm = n_lm(l_max);
        let n_chan = self.n_species * n_r;

        let mut center_radial = vec![0.0; n_r];
        if self.config.center_atom_weight != 0.0 {
            self.basis.eval_center_contribution(&mut center_radial);
        }
        let y00 = 1.0 / (4.0 * PI).sqrt();

        // Step 1: Forward 1-jet (c, dc_v) + per-pair (grad_h, hess_h_v) for active pairs
        let mut c = vec![vec![0.0f64; n_chan * nlm]; n_atoms];
        let mut dc_v = vec![vec![0.0f64; n_chan * nlm]; n_atoms];
        let mut pair_grad: Vec<Vec<[f64; 3]>> = vec![Vec::new(); nl.pairs.len()];
        let mut pair_hess_v: Vec<Vec<[f64; 3]>> = vec![Vec::new(); nl.pairs.len()];

        let mut g = vec![0.0; n_r * n_l_all];
        let mut dg = vec![0.0; n_r * n_l_all];
        let mut d2g = vec![0.0; n_r * n_l_all];
        let mut ylm = vec![0.0; nlm];
        let mut dylm = vec![[0.0; 3]; nlm];
        let mut dy_v = vec![0.0; nlm];
        let mut ddy_v = vec![[0.0; 3]; nlm];

        for i in 0..n_atoms {
            if self.config.center_atom_weight != 0.0 {
                let sp_i = atom_species[i];
                for n in 0..n_r {
                    let chan = sp_i * n_r + n;
                    c[i][chan * nlm] += self.config.center_atom_weight * center_radial[n] * y00;
                }
            }
            let start = nl.offsets[i];
            let end = nl.offsets[i + 1];
            for p_idx in start..end {
                let p = nl.pairs[p_idx];
                let r = p.dist;
                let active =
                    p.i != p.j && (atom_to_mov[p.i].is_some() || atom_to_mov[p.j].is_some());
                let sp_j = atom_species[p.j];

                if !active {
                    let (fc, _) = self.config.smoothing.eval_and_deriv(r, self.config.cutoff);
                    if fc == 0.0 {
                        continue;
                    }
                    self.basis.eval_and_deriv(r, &mut g, &mut dg);
                    real_spherical_harmonics_and_grad(p.vec, l_max, &mut ylm, &mut dylm);
                    for n in 0..n_r {
                        let chan = sp_j * n_r + n;
                        let c_base = chan * nlm;
                        for l in 0..=l_max {
                            let rad = fc * g[n * n_l_all + l];
                            let m_start = l * l;
                            let m_end = m_start + 2 * l + 1;
                            for lm in m_start..m_end {
                                c[i][c_base + lm] += rad * ylm[lm];
                            }
                        }
                    }
                    continue;
                }

                let (fc, dfc, d2fc) = self
                    .config
                    .smoothing
                    .eval_deriv_and_second(r, self.config.cutoff);
                if fc == 0.0 && dfc == 0.0 && d2fc == 0.0 {
                    continue;
                }
                let dv_v = [
                    v_atom[p.j][0] - v_atom[i][0],
                    v_atom[p.j][1] - v_atom[i][1],
                    v_atom[p.j][2] - v_atom[i][2],
                ];
                self.basis
                    .eval_deriv_and_second(r, &mut g, &mut dg, &mut d2g);
                real_spherical_harmonics_and_grad_jet(
                    p.vec, dv_v, l_max, &mut ylm, &mut dylm, &mut dy_v, &mut ddy_v,
                );

                let inv_r = 1.0 / r;
                let ur = [p.vec[0] * inv_r, p.vec[1] * inv_r, p.vec[2] * inv_r];
                let dr_v = ur[0] * dv_v[0] + ur[1] * dv_v[1] + ur[2] * dv_v[2];
                let dur_v = [
                    (dv_v[0] - dr_v * ur[0]) * inv_r,
                    (dv_v[1] - dr_v * ur[1]) * inv_r,
                    (dv_v[2] - dr_v * ur[2]) * inv_r,
                ];

                let mut grad_buf = vec![[0.0f64; 3]; n_r * nlm];
                let mut hess_buf = vec![[0.0f64; 3]; n_r * nlm];
                for n in 0..n_r {
                    let chan = sp_j * n_r + n;
                    let c_base = chan * nlm;
                    let p_base = n * nlm;
                    for l in 0..=l_max {
                        let g_nl = g[n * n_l_all + l];
                        let dg_nl = dg[n * n_l_all + l];
                        let d2g_nl = d2g[n * n_l_all + l];
                        let rad = fc * g_nl;
                        let drad = dfc * g_nl + fc * dg_nl;
                        let d2rad = d2fc * g_nl + 2.0 * dfc * dg_nl + fc * d2g_nl;
                        let m_start = l * l;
                        let m_end = m_start + 2 * l + 1;
                        for lm in m_start..m_end {
                            let y = ylm[lm];
                            let dy = dylm[lm];
                            let dy_v_lm = dy_v[lm];
                            let ddy_v_lm = ddy_v[lm];

                            c[i][c_base + lm] += rad * y;
                            dc_v[i][c_base + lm] += drad * dr_v * y + rad * dy_v_lm;

                            grad_buf[p_base + lm] = [
                                drad * ur[0] * y + rad * dy[0],
                                drad * ur[1] * y + rad * dy[1],
                                drad * ur[2] * y + rad * dy[2],
                            ];
                            let c_ur = d2rad * dr_v * y + drad * dy_v_lm;
                            let c_dur = drad * y;
                            let c_dy = drad * dr_v;
                            hess_buf[p_base + lm] = [
                                c_ur * ur[0] + c_dur * dur_v[0] + c_dy * dy[0] + rad * ddy_v_lm[0],
                                c_ur * ur[1] + c_dur * dur_v[1] + c_dy * dy[1] + rad * ddy_v_lm[1],
                                c_ur * ur[2] + c_dur * dur_v[2] + c_dy * dy[2] + rad * ddy_v_lm[2],
                            ];
                        }
                    }
                }
                pair_grad[p_idx] = grad_buf;
                pair_hess_v[p_idx] = hess_buf;
            }
        }

        // Step 2: Forward 1-jet of raw per-atom power spectrum (p_raw, dp_v_raw)
        let mut p_raw = vec![vec![0.0f64; self.d_atom]; n_atoms];
        let mut dp_v_raw = vec![vec![0.0f64; self.d_atom]; n_atoms];
        for i in 0..n_atoms {
            let ci = &c[i];
            let cvi = &dc_v[i];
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
                        let mut p_dot = 0.0;
                        let mut dpv_dot = 0.0;
                        for lm in m_start..m_end {
                            let a0 = ci[b1 + lm];
                            let b0 = ci[b2 + lm];
                            let av = cvi[b1 + lm];
                            let bv = cvi[b2 + lm];
                            p_dot += a0 * b0;
                            dpv_dot += av * b0 + a0 * bv;
                        }
                        p_raw[i][feat] = scale * p_dot;
                        dp_v_raw[i][feat] = scale * dpv_dot;
                        feat += 1;
                    }
                }
            }
        }

        // Step 3: Reverse-over-forward through Normalization + Aggregation -> (p_bar, dp_bar_v)
        let mut p_bar = vec![vec![0.0f64; self.d_atom]; n_atoms];
        let mut dp_bar_v = vec![vec![0.0f64; self.d_atom]; n_atoms];
        match self.config.aggregation {
            Aggregation::PerAtom => {
                for i in 0..n_atoms {
                    let off = i * self.d_atom;
                    pullback_norm_jet(
                        &p_raw[i],
                        &dp_v_raw[i],
                        &w[off..off + self.d_atom],
                        self.config.normalization,
                        &mut p_bar[i],
                        &mut dp_bar_v[i],
                    );
                }
            }
            Aggregation::SystemMean | Aggregation::SystemSum => {
                let scale_agg = if matches!(self.config.aggregation, Aggregation::SystemMean) {
                    1.0 / (n_atoms as f64)
                } else {
                    1.0
                };
                let mut p_agg = vec![0.0; self.d_atom];
                let mut dp_v_agg = vec![0.0; self.d_atom];
                for i in 0..n_atoms {
                    for f in 0..self.d_atom {
                        p_agg[f] += scale_agg * p_raw[i][f];
                        dp_v_agg[f] += scale_agg * dp_v_raw[i][f];
                    }
                }
                let mut agg_bar = vec![0.0; self.d_atom];
                let mut d_agg_bar_v = vec![0.0; self.d_atom];
                pullback_norm_jet(
                    &p_agg,
                    &dp_v_agg,
                    w,
                    self.config.normalization,
                    &mut agg_bar,
                    &mut d_agg_bar_v,
                );
                for i in 0..n_atoms {
                    for f in 0..self.d_atom {
                        p_bar[i][f] = scale_agg * agg_bar[f];
                        dp_bar_v[i][f] = scale_agg * d_agg_bar_v[f];
                    }
                }
            }
            Aggregation::SpeciesMean => {
                let counts = self.species_counts(&atom_species);
                let mut p_agg = vec![0.0; d];
                let mut dp_v_agg = vec![0.0; d];
                for i in 0..n_atoms {
                    let s = atom_species[i];
                    let scale_s = 1.0 / (counts[s].max(1) as f64);
                    let off = s * self.d_atom;
                    for f in 0..self.d_atom {
                        p_agg[off + f] += scale_s * p_raw[i][f];
                        dp_v_agg[off + f] += scale_s * dp_v_raw[i][f];
                    }
                }
                let mut agg_bar = vec![0.0; d];
                let mut d_agg_bar_v = vec![0.0; d];
                pullback_norm_jet(
                    &p_agg,
                    &dp_v_agg,
                    w,
                    self.config.normalization,
                    &mut agg_bar,
                    &mut d_agg_bar_v,
                );
                for i in 0..n_atoms {
                    let s = atom_species[i];
                    let scale_s = 1.0 / (counts[s].max(1) as f64);
                    let off = s * self.d_atom;
                    for f in 0..self.d_atom {
                        p_bar[i][f] = scale_s * agg_bar[off + f];
                        dp_bar_v[i][f] = scale_s * d_agg_bar_v[off + f];
                    }
                }
            }
            Aggregation::SpeciesLeftover => {
                let counts = self.species_counts(&atom_species);
                let mut sp_mean = vec![vec![0.0; self.d_atom]; self.n_species];
                let mut sp_mean_v = vec![vec![0.0; self.d_atom]; self.n_species];
                for i in 0..n_atoms {
                    let s = atom_species[i];
                    let scale_s = 1.0 / (counts[s].max(1) as f64);
                    for f in 0..self.d_atom {
                        sp_mean[s][f] += scale_s * p_raw[i][f];
                        sp_mean_v[s][f] += scale_s * dp_v_raw[i][f];
                    }
                }
                let mut p_agg = vec![0.0; d];
                let mut dp_v_agg = vec![0.0; d];
                for i in 0..n_atoms {
                    let s = atom_species[i];
                    let off = i * self.d_atom;
                    for f in 0..self.d_atom {
                        p_agg[off + f] = p_raw[i][f] - sp_mean[s][f];
                        dp_v_agg[off + f] = dp_v_raw[i][f] - sp_mean_v[s][f];
                    }
                }
                let mut agg_bar = vec![0.0; d];
                let mut d_agg_bar_v = vec![0.0; d];
                pullback_norm_jet(
                    &p_agg,
                    &dp_v_agg,
                    w,
                    self.config.normalization,
                    &mut agg_bar,
                    &mut d_agg_bar_v,
                );
                // Adjoint of per-species centering is itself per-species centering.
                let mut bar_mean = vec![vec![0.0; self.d_atom]; self.n_species];
                let mut dbar_mean_v = vec![vec![0.0; self.d_atom]; self.n_species];
                for i in 0..n_atoms {
                    let s = atom_species[i];
                    let scale_s = 1.0 / (counts[s].max(1) as f64);
                    let off = i * self.d_atom;
                    for f in 0..self.d_atom {
                        bar_mean[s][f] += scale_s * agg_bar[off + f];
                        dbar_mean_v[s][f] += scale_s * d_agg_bar_v[off + f];
                    }
                }
                for i in 0..n_atoms {
                    let s = atom_species[i];
                    let off = i * self.d_atom;
                    for f in 0..self.d_atom {
                        p_bar[i][f] = agg_bar[off + f] - bar_mean[s][f];
                        dp_bar_v[i][f] = d_agg_bar_v[off + f] - dbar_mean_v[s][f];
                    }
                }
            }
        }

        // Steps 4 & 5: Reverse-over-forward through power spectrum -> (c_bar, dc_bar_v)
        // and scatter pair forces to moving atoms.
        let mut c_bar_i = vec![0.0f64; n_chan * nlm];
        let mut dc_bar_v_i = vec![0.0f64; n_chan * nlm];
        let lm_start = self.l_start * self.l_start;

        for i in 0..n_atoms {
            c_bar_i.fill(0.0);
            dc_bar_v_i.fill(0.0);
            let ci = &c[i];
            let cvi = &dc_v[i];
            let pbi = &p_bar[i];
            let dpbi = &dp_bar_v[i];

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
                        let pb = pbi[feat];
                        let dpb = dpbi[feat];
                        let m_start = l * l;
                        let m_end = m_start + 2 * l + 1;
                        if c1 == c2 {
                            let s2 = 2.0 * scale;
                            for lm in m_start..m_end {
                                let a0 = ci[b1 + lm];
                                let av = cvi[b1 + lm];
                                c_bar_i[b1 + lm] += s2 * pb * a0;
                                dc_bar_v_i[b1 + lm] += s2 * (dpb * a0 + pb * av);
                            }
                        } else {
                            for lm in m_start..m_end {
                                let a0 = ci[b1 + lm];
                                let b0 = ci[b2 + lm];
                                let av = cvi[b1 + lm];
                                let bv = cvi[b2 + lm];
                                c_bar_i[b1 + lm] += scale * pb * b0;
                                dc_bar_v_i[b1 + lm] += scale * (dpb * b0 + pb * bv);
                                c_bar_i[b2 + lm] += scale * pb * a0;
                                dc_bar_v_i[b2 + lm] += scale * (dpb * a0 + pb * av);
                            }
                        }
                        feat += 1;
                    }
                }
            }

            let mi = atom_to_mov[i];
            let start = nl.offsets[i];
            let end = nl.offsets[i + 1];
            for p_idx in start..end {
                if pair_grad[p_idx].is_empty() {
                    continue;
                }
                let p = nl.pairs[p_idx];
                let mj = atom_to_mov[p.j];
                let sp_j = atom_species[p.j];
                let grad_p = &pair_grad[p_idx];
                let hess_p = &pair_hess_v[p_idx];
                let mut f_ij = [0.0f64; 3];
                for n in 0..n_r {
                    let chan = sp_j * n_r + n;
                    let c_base = chan * nlm;
                    let p_base = n * nlm;
                    for lm in lm_start..nlm {
                        let cb = c_bar_i[c_base + lm];
                        let dcb = dc_bar_v_i[c_base + lm];
                        let gh = grad_p[p_base + lm];
                        let hh = hess_p[p_base + lm];
                        f_ij[0] += dcb * gh[0] + cb * hh[0];
                        f_ij[1] += dcb * gh[1] + cb * hh[1];
                        f_ij[2] += dcb * gh[2] + cb * hh[2];
                    }
                }
                if let Some(sj) = mj {
                    out[3 * sj] += f_ij[0];
                    out[3 * sj + 1] += f_ij[1];
                    out[3 * sj + 2] += f_ij[2];
                }
                if let Some(si) = mi {
                    out[3 * si] -= f_ij[0];
                    out[3 * si + 1] -= f_ij[1];
                    out[3 * si + 2] -= f_ij[2];
                }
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

    #[allow(clippy::too_many_arguments)]
    fn verify_soap_second_order(
        soap: &SoapDescriptor,
        pos: &[[f64; 3]],
        species: Option<&[u32]>,
        cell: CellSpec,
        mask: Option<&[bool]>,
        u: &[f64],
        v: &[f64],
        label: &str,
    ) {
        assert!(
            soap.supports_second_order(),
            "{label}: supports_second_order must be true"
        );
        let sys = SystemView::new(pos, species, cell, mask).unwrap();
        let d = soap.dim_for_system(&sys).unwrap();
        let n_dof = 3 * sys.n_moving();
        assert_eq!(u.len(), n_dof);
        assert_eq!(v.len(), n_dof);

        let d2_uv = soap
            .compute_directional_second_derivative(&sys, u, v)
            .unwrap();
        let d2_vu = soap
            .compute_directional_second_derivative(&sys, v, u)
            .unwrap();
        assert_eq!(d2_uv.len(), d);

        // 1. Exact bilinear symmetry D^2 p[u, v] == D^2 p[v, u]
        for r in 0..d {
            let err = (d2_uv[r] - d2_vu[r]).abs();
            assert!(
                err < 1e-13 * (1.0 + d2_uv[r].abs()),
                "{label}: bilinear symmetry violated at r={r}: uv={}, vu={}, err={err}",
                d2_uv[r],
                d2_vu[r]
            );
        }

        // 2. Central finite difference against analytic eval_with_jacobian
        let mov = sys.moving_indices();
        let h = 1e-6;
        let mut pp = pos.to_vec();
        let mut pm = pos.to_vec();
        for (slot, &atom) in mov.iter().enumerate() {
            for ax in 0..3 {
                pp[atom][ax] += h * v[3 * slot + ax];
                pm[atom][ax] -= h * v[3 * slot + ax];
            }
        }
        let (_, jp) = soap
            .compute_with_jacobian(&SystemView::new(&pp, species, cell, mask).unwrap())
            .unwrap();
        let (_, jm) = soap
            .compute_with_jacobian(&SystemView::new(&pm, species, cell, mask).unwrap())
            .unwrap();
        for r in 0..d {
            let mut fd = 0.0;
            for c in 0..n_dof {
                fd += ((jp[[r, c]] - jm[[r, c]]) / (2.0 * h)) * u[c];
            }
            let err = (d2_uv[r] - fd).abs();
            assert!(
                err < 1e-7 * (1.0 + fd.abs()),
                "{label}: FD 2nd-deriv mismatch at r={r}: analytic={}, fd={fd}, err={err}",
                d2_uv[r]
            );
        }

        // 3. Exact adjoint duality <u, weighted_hessian_vec(w, v)> == <w, D^2 p[u, v]>
        let w: Vec<f64> = (0..d)
            .map(|i| ((i as f64 + 1.0) * 0.73).sin() + 0.25 * ((i as f64) * 1.19).cos())
            .collect();
        let h_wv = soap.compute_weighted_hessian_vec(&sys, &w, v).unwrap();
        assert_eq!(h_wv.len(), n_dof);
        let lhs: f64 = u.iter().zip(h_wv.iter()).map(|(a, b)| a * b).sum();
        let rhs: f64 = w.iter().zip(d2_uv.iter()).map(|(a, b)| a * b).sum();
        let dual_err = (lhs - rhs).abs();
        assert!(
            dual_err < 1e-13 * (1.0 + lhs.abs() + rhs.abs()),
            "{label}: adjoint duality violated: <u, H(w,v)>={lhs}, <w, D^2[u,v]>={rhs}, err={dual_err}"
        );
    }

    #[test]
    fn soap_second_order_all_aggregations_norms_bases_and_smoothings() {
        // 4-atom multi-species geometry with distinct pair distances (d(1,3) = 2.759 inside (2.4, 3.2))
        let pos = [
            [0.0, 0.0, 0.0],
            [1.4, 0.2, -0.1],
            [0.5, 1.6, 0.7],
            [-1.1, 0.8, 0.9],
        ];
        let species = [6u32, 6, 1, 1];
        let u12 = [
            0.27, -0.41, 0.19, -0.33, 0.51, -0.14, 0.23, 0.17, -0.38, -0.11, 0.29, 0.35,
        ];
        let v12 = [
            -0.21, 0.34, -0.16, 0.42, -0.19, 0.28, -0.31, 0.47, 0.13, 0.25, -0.37, 0.08,
        ];

        // Matrix over all Aggregations x Normalizations with multi-species GTO + ShiftedCosine
        for agg in [
            Aggregation::PerAtom,
            Aggregation::SystemMean,
            Aggregation::SystemSum,
            Aggregation::SpeciesMean,
            Aggregation::SpeciesLeftover,
        ] {
            for norm in [
                Normalization::None,
                Normalization::L2Unit,
                Normalization::ContractiveL2,
            ] {
                let soap = SoapDescriptor::new(SoapConfig {
                    cutoff: 3.2,
                    smoothing: CutoffSmoothing::ShiftedCosine { width: 0.8 },
                    gaussian_width: 0.35,
                    max_radial: 3,
                    max_angular: 3,
                    radial_basis: RadialBasisKind::Gto,
                    species_vocab: vec![1, 6],
                    aggregation: agg,
                    normalization: norm,
                    ..Default::default()
                })
                .unwrap();
                verify_soap_second_order(
                    &soap,
                    &pos,
                    Some(&species),
                    CellSpec::Free,
                    None,
                    &u12,
                    &v12,
                    &format!("soap_{agg:?}_{norm:?}"),
                );
            }
        }

        // All 3 radial basis families + PolynomialC2 + center_atom_weight=0 + include_l0=false
        for radial_basis in [
            RadialBasisKind::Gto,
            RadialBasisKind::Chebyshev,
            RadialBasisKind::SphericalBessel,
        ] {
            let soap = SoapDescriptor::new(SoapConfig {
                cutoff: 3.2,
                smoothing: CutoffSmoothing::PolynomialC2 { width: 0.8 },
                gaussian_width: 0.35,
                max_radial: 4,
                max_angular: 3,
                radial_basis,
                include_l0: radial_basis != RadialBasisKind::SphericalBessel,
                center_atom_weight: if radial_basis == RadialBasisKind::Chebyshev {
                    0.0
                } else {
                    0.75
                },
                off_diagonal_sqrt2: radial_basis != RadialBasisKind::Chebyshev,
                species_vocab: vec![1, 6],
                aggregation: Aggregation::SystemMean,
                normalization: Normalization::L2Unit,
                ..Default::default()
            })
            .unwrap();
            verify_soap_second_order(
                &soap,
                &pos,
                Some(&species),
                CellSpec::Free,
                None,
                &u12,
                &v12,
                &format!("soap_basis_{radial_basis:?}"),
            );
        }
    }

    #[test]
    fn soap_second_order_pbc_frozen_polar_and_autoscale() {
        // 1. Periodic triclinic cell with frozen atom
        let pos_pbc = [
            [0.3, 0.4, 0.2],
            [1.8, 0.5, 0.4],
            [0.9, 1.9, 0.7],
            [2.4, 1.7, 2.1],
        ];
        let cell = CellSpec::Triclinic {
            vectors: [[4.5, 0.0, 0.0], [0.6, 4.3, 0.0], [0.2, 0.3, 4.4]],
            periodic: [true, true, true],
        };
        let mask = [true, true, false, true];
        let u9 = [0.23, -0.37, 0.19, -0.41, 0.29, -0.17, 0.31, 0.13, -0.27];
        let v9 = [-0.18, 0.33, -0.22, 0.39, -0.15, 0.44, -0.26, 0.35, 0.11];
        for (agg, norm) in [
            (Aggregation::PerAtom, Normalization::L2Unit),
            (Aggregation::SystemMean, Normalization::ContractiveL2),
        ] {
            let soap = SoapDescriptor::new(SoapConfig {
                cutoff: 3.5,
                smoothing: CutoffSmoothing::PolynomialC2 { width: 0.6 },
                gaussian_width: 0.4,
                max_radial: 3,
                max_angular: 3,
                radial_basis: RadialBasisKind::Chebyshev,
                aggregation: agg,
                normalization: norm,
                ..Default::default()
            })
            .unwrap();
            verify_soap_second_order(
                &soap,
                &pos_pbc,
                None,
                cell,
                Some(&mask),
                &u9,
                &v9,
                &format!("soap_triclinic_{agg:?}_{norm:?}"),
            );
        }

        // 2. Polar-aligned atoms (x = y = 0, z = +/- r) -- zero polar coordinate singularity!
        let pos_polar = [
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 1.4],
            [0.0, 0.0, -1.6],
            [0.8, -0.5, 0.3],
        ];
        let u12 = [
            0.31, -0.27, 0.19, -0.23, 0.41, -0.13, 0.29, 0.37, -0.17, -0.15, 0.21, 0.33,
        ];
        let v12 = [
            -0.25, 0.39, -0.14, 0.44, -0.18, 0.33, -0.29, 0.51, 0.17, 0.21, -0.34, 0.09,
        ];
        let soap_polar = SoapDescriptor::new(SoapConfig {
            cutoff: 3.5,
            smoothing: CutoffSmoothing::ShiftedCosine { width: 0.8 },
            gaussian_width: 0.35,
            max_radial: 3,
            max_angular: 4,
            radial_basis: RadialBasisKind::Gto,
            aggregation: Aggregation::PerAtom,
            normalization: Normalization::L2Unit,
            ..Default::default()
        })
        .unwrap();
        verify_soap_second_order(
            &soap_polar,
            &pos_polar,
            None,
            CellSpec::Free,
            None,
            &u12,
            &v12,
            "soap_polar_aligned",
        );

        // 3. Auto-scaled SOAP: symmetry, duality, and exact match with resolved static plan
        let auto = AutoScaleParams::default();
        let soap_auto = SoapDescriptor::new(SoapConfig {
            cutoff: 3.0,
            smoothing: CutoffSmoothing::PolynomialC2 { width: 0.5 },
            gaussian_width: 0.3,
            max_radial: 3,
            max_angular: 3,
            radial_basis: RadialBasisKind::SphericalBessel,
            aggregation: Aggregation::SystemMean,
            normalization: Normalization::L2Unit,
            auto_scale: Some(auto),
            ..Default::default()
        })
        .unwrap();
        let sys_polar = SystemView::new(&pos_polar, None, CellSpec::Free, None).unwrap();
        let r_nn = median_nearest_neighbor_distance(&sys_polar).unwrap();
        let soap_static = SoapDescriptor::new(SoapConfig {
            cutoff: auto.cutoff_factor * r_nn,
            smoothing: CutoffSmoothing::PolynomialC2 {
                width: auto.smoothing_factor * r_nn,
            },
            gaussian_width: auto.gaussian_factor * r_nn,
            max_radial: 3,
            max_angular: 3,
            radial_basis: RadialBasisKind::SphericalBessel,
            aggregation: Aggregation::SystemMean,
            normalization: Normalization::L2Unit,
            auto_scale: None,
            ..Default::default()
        })
        .unwrap();
        let d2_auto = soap_auto
            .compute_directional_second_derivative(&sys_polar, &u12, &v12)
            .unwrap();
        let d2_static = soap_static
            .compute_directional_second_derivative(&sys_polar, &u12, &v12)
            .unwrap();
        for (a, b) in d2_auto.iter().zip(d2_static.iter()) {
            assert!((a - b).abs() < 1e-13 * (1.0 + b.abs()));
        }
        let w: Vec<f64> = (0..d2_auto.len())
            .map(|i| ((i as f64 + 1.0) * 0.59).sin())
            .collect();
        let h_auto = soap_auto
            .compute_weighted_hessian_vec(&sys_polar, &w, &v12)
            .unwrap();
        let lhs: f64 = u12.iter().zip(h_auto.iter()).map(|(a, b)| a * b).sum();
        let rhs: f64 = w.iter().zip(d2_auto.iter()).map(|(a, b)| a * b).sum();
        assert!((lhs - rhs).abs() < 1e-13 * (1.0 + lhs.abs() + rhs.abs()));

        // 4. Dimension mismatch validation
        let mut bad_out = vec![0.0; 1];
        assert!(matches!(
            soap_polar.directional_second_derivative(&sys_polar, &u12, &v12, &mut bad_out),
            Err(DescError::DimensionMismatch { .. })
        ));
        assert!(matches!(
            soap_polar.directional_second_derivative(
                &sys_polar,
                &u12[..6],
                &v12,
                &mut vec![0.0; soap_polar.dim_for_system(&sys_polar).unwrap()]
            ),
            Err(DescError::DimensionMismatch {
                expected: 12,
                got: 6
            })
        ));
        assert!(matches!(
            soap_polar.weighted_hessian_vec(&sys_polar, &[0.0; 1], &v12, &mut [0.0; 12]),
            Err(DescError::DimensionMismatch { .. })
        ));
    }
}
