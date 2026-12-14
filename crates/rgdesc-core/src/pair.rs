//! Pairwise, inverse-distance, Morse, 3-body angular, and chiral descriptors with analytic Jacobians.
//!
//! Unifies `ChemGP/invdist.rs`, `gpr_optim/SexpatCF`, `rgsaddle/geodesic::MorseChart`,
//! and `anneal`'s pair/angular/chiral universal blocks.

use crate::error::DescError;
use crate::neighbors::{build_neighbor_list, mic_displacement};
use crate::schema::{Aggregation, DescriptorSchema, Normalization};
use crate::spherical::CutoffSmoothing;
use crate::system::SystemView;
use crate::traits::Descriptor;
use ndarray::ArrayViewMut2;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};

/// Pair-type parameter map matching `ChemGP` and `gpr_optim` conventions.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PairScheme {
    pub mov_types: Vec<usize>,
    pub fro_types: Vec<usize>,
    pub pair_map: Vec<Vec<usize>>,
    pub n_params: usize,
    pub species: Vec<u32>,
}

/// Build the pair-type mapping from atomic numbers (matching `gpr_optim`/`ChemGP`).
pub fn build_pair_scheme(mov_species: &[u32], fro_species: &[u32]) -> PairScheme {
    let mut all_species: Vec<u32> = mov_species
        .iter()
        .chain(fro_species.iter())
        .copied()
        .collect();
    all_species.sort_unstable();
    all_species.dedup();

    let sp_to_type: BTreeMap<u32, usize> = all_species
        .iter()
        .enumerate()
        .map(|(i, &z)| (z, i))
        .collect();
    let mov_types: Vec<usize> = mov_species.iter().map(|z| sp_to_type[z]).collect();
    let fro_types: Vec<usize> = fro_species.iter().map(|z| sp_to_type[z]).collect();

    let n_types = all_species.len();
    let n_mov = mov_types.len();

    let mut used = BTreeSet::new();
    for j in 0..n_mov.saturating_sub(1) {
        for i in (j + 1)..n_mov {
            let (a, b) = if mov_types[j] <= mov_types[i] {
                (mov_types[j], mov_types[i])
            } else {
                (mov_types[i], mov_types[j])
            };
            used.insert((a, b));
        }
    }
    for &mt in &mov_types {
        for &ft in &fro_types {
            let (a, b) = if mt <= ft { (mt, ft) } else { (ft, mt) };
            used.insert((a, b));
        }
    }

    let sorted: Vec<(usize, usize)> = used.into_iter().collect();
    let n_params = sorted.len();
    let mut pair_map = vec![vec![0usize; n_types]; n_types];
    for (idx, &(a, b)) in sorted.iter().enumerate() {
        pair_map[a][b] = idx;
        pair_map[b][a] = idx;
    }

    PairScheme {
        mov_types,
        fro_types,
        pair_map,
        n_params,
        species: all_species,
    }
}

/// Inverse interatomic distance descriptor \(1 / \sqrt{r^2 + \epsilon}\) ordered as
/// Moving-Moving upper triangle `(j < i)` followed by Moving-Frozen pairs.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct InverseDistanceConfig {
    /// Small regularization \(\epsilon\) added to \(r^2\) to prevent singularity (default `1e-18`).
    pub eps: f64,
    /// Whether to include moving-frozen pairs (default `true`).
    pub include_moving_frozen: bool,
}

impl Default for InverseDistanceConfig {
    fn default() -> Self {
        Self {
            eps: 1e-18,
            include_moving_frozen: true,
        }
    }
}

#[derive(Debug, Clone)]
pub struct InverseDistanceDescriptor {
    config: InverseDistanceConfig,
    schema: DescriptorSchema,
}

impl InverseDistanceDescriptor {
    /// Return a reference to the underlying [`InverseDistanceConfig`].
    pub fn config(&self) -> &InverseDistanceConfig {
        &self.config
    }

    pub fn new(config: InverseDistanceConfig) -> Self {
        let params_json = serde_json::to_string(&config).unwrap_or_default();
        let schema = DescriptorSchema {
            family: "inverse_distance".into(),
            version: 1,
            dim: 0, // system-size dependent
            aggregation: Aggregation::PerAtom,
            normalization: Normalization::None,
            species_vocab: Vec::new(),
            params_json,
        };
        Self { config, schema }
    }
}

impl Descriptor for InverseDistanceDescriptor {
    fn schema(&self) -> &DescriptorSchema {
        &self.schema
    }

    fn dim_for_system(&self, sys: &SystemView<'_>) -> Result<usize, DescError> {
        let n_mov = sys.n_moving();
        let n_fro = if self.config.include_moving_frozen {
            sys.n_atoms() - n_mov
        } else {
            0
        };
        Ok(n_mov * n_mov.saturating_sub(1) / 2 + n_mov * n_fro)
    }

    fn eval(&self, sys: &SystemView<'_>, out: &mut [f64]) -> Result<(), DescError> {
        let d = self.dim_for_system(sys)?;
        if out.len() != d {
            return Err(DescError::DimensionMismatch {
                expected: d,
                got: out.len(),
            });
        }
        let mov = sys.moving_indices();
        let fro: Vec<usize> = match sys.moving_mask {
            None => Vec::new(),
            Some(m) => m
                .iter()
                .enumerate()
                .filter_map(|(i, &b)| (!b).then_some(i))
                .collect(),
        };

        let mut idx = 0usize;
        for mj in 0..mov.len() {
            let pj = sys.positions[mov[mj]];
            for mi in (mj + 1)..mov.len() {
                let dv = mic_displacement(&sys.cell, pj, sys.positions[mov[mi]])?;
                let r2 = dv[0] * dv[0] + dv[1] * dv[1] + dv[2] * dv[2] + self.config.eps;
                out[idx] = 1.0 / r2.sqrt();
                idx += 1;
            }
        }
        if self.config.include_moving_frozen {
            for &m_atom in &mov {
                let pm = sys.positions[m_atom];
                for &f_atom in &fro {
                    let dv = mic_displacement(&sys.cell, sys.positions[f_atom], pm)?;
                    let r2 = dv[0] * dv[0] + dv[1] * dv[1] + dv[2] * dv[2] + self.config.eps;
                    out[idx] = 1.0 / r2.sqrt();
                    idx += 1;
                }
            }
        }
        Ok(())
    }

    fn eval_with_jacobian(
        &self,
        sys: &SystemView<'_>,
        val_out: &mut [f64],
        jac_out: &mut ArrayViewMut2<'_, f64>,
    ) -> Result<(), DescError> {
        let d = self.dim_for_system(sys)?;
        let n_mov = sys.n_moving();
        let n_dof = 3 * n_mov;
        if val_out.len() != d || jac_out.nrows() != d || jac_out.ncols() != n_dof {
            return Err(DescError::DimensionMismatch {
                expected: d,
                got: val_out.len(),
            });
        }
        jac_out.fill(0.0);
        let mov = sys.moving_indices();
        let fro: Vec<usize> = match sys.moving_mask {
            None => Vec::new(),
            Some(m) => m
                .iter()
                .enumerate()
                .filter_map(|(i, &b)| (!b).then_some(i))
                .collect(),
        };

        let mut idx = 0usize;
        for mj in 0..mov.len() {
            let pj = sys.positions[mov[mj]];
            for mi in (mj + 1)..mov.len() {
                // dv = r_i - r_j
                let dv = mic_displacement(&sys.cell, pj, sys.positions[mov[mi]])?;
                let r2 = dv[0] * dv[0] + dv[1] * dv[1] + dv[2] * dv[2] + self.config.eps;
                let inv_r = 1.0 / r2.sqrt();
                let inv_r3 = inv_r / r2;
                val_out[idx] = inv_r;
                for ax in 0..3 {
                    let g = -dv[ax] * inv_r3;
                    jac_out[[idx, 3 * mi + ax]] = g;
                    jac_out[[idx, 3 * mj + ax]] = -g;
                }
                idx += 1;
            }
        }
        if self.config.include_moving_frozen {
            for (mj, &m_atom) in mov.iter().enumerate() {
                let pm = sys.positions[m_atom];
                for &f_atom in &fro {
                    // dv = r_m - r_f
                    let dv = mic_displacement(&sys.cell, sys.positions[f_atom], pm)?;
                    let r2 = dv[0] * dv[0] + dv[1] * dv[1] + dv[2] * dv[2] + self.config.eps;
                    let inv_r = 1.0 / r2.sqrt();
                    let inv_r3 = inv_r / r2;
                    val_out[idx] = inv_r;
                    for ax in 0..3 {
                        jac_out[[idx, 3 * mj + ax]] = -dv[ax] * inv_r3;
                    }
                    idx += 1;
                }
            }
        }
        Ok(())
    }
}

/// Zhu-Thompson-Martínez Morse pair coordinate chart:
/// \(q_{ij}(r) = \exp(-\alpha (r - r_e)/r_e) + \beta\, r_e / r\) (matching `rgsaddle::geodesic`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MorsePairConfig {
    pub alpha: f64,
    pub beta: f64,
    pub r_eq: f64,
}

impl Default for MorsePairConfig {
    fn default() -> Self {
        Self {
            alpha: 1.7,
            beta: 0.01,
            r_eq: 1.5,
        }
    }
}

#[derive(Debug, Clone)]
pub struct MorsePairDescriptor {
    config: MorsePairConfig,
    schema: DescriptorSchema,
}

impl MorsePairDescriptor {
    /// Return a reference to the underlying [`MorsePairConfig`].
    pub fn config(&self) -> &MorsePairConfig {
        &self.config
    }

    pub fn new(config: MorsePairConfig) -> Result<Self, DescError> {
        if !config.r_eq.is_finite() || config.r_eq <= 0.0 {
            return Err(DescError::InvalidConfig("r_eq must be positive".into()));
        }
        let params_json = serde_json::to_string(&config).unwrap_or_default();
        let schema = DescriptorSchema {
            family: "morse_pair".into(),
            version: 1,
            dim: 0,
            aggregation: Aggregation::PerAtom,
            normalization: Normalization::None,
            species_vocab: Vec::new(),
            params_json,
        };
        Ok(Self { config, schema })
    }
}

impl Descriptor for MorsePairDescriptor {
    fn schema(&self) -> &DescriptorSchema {
        &self.schema
    }

    fn dim_for_system(&self, sys: &SystemView<'_>) -> Result<usize, DescError> {
        let n = sys.n_atoms();
        Ok(n * n.saturating_sub(1) / 2)
    }

    fn eval(&self, sys: &SystemView<'_>, out: &mut [f64]) -> Result<(), DescError> {
        let d = self.dim_for_system(sys)?;
        if out.len() != d {
            return Err(DescError::DimensionMismatch {
                expected: d,
                got: out.len(),
            });
        }
        let n = sys.n_atoms();
        let mut idx = 0usize;
        for i in 0..n {
            for j in (i + 1)..n {
                let dv = mic_displacement(&sys.cell, sys.positions[i], sys.positions[j])?;
                let r = (dv[0] * dv[0] + dv[1] * dv[1] + dv[2] * dv[2]).sqrt().max(1e-12);
                let ex = (-self.config.alpha * (r - self.config.r_eq) / self.config.r_eq).exp();
                out[idx] = ex + self.config.beta * self.config.r_eq / r;
                idx += 1;
            }
        }
        Ok(())
    }

    fn eval_with_jacobian(
        &self,
        sys: &SystemView<'_>,
        val_out: &mut [f64],
        jac_out: &mut ArrayViewMut2<'_, f64>,
    ) -> Result<(), DescError> {
        let d = self.dim_for_system(sys)?;
        let n_dof = 3 * sys.n_moving();
        if val_out.len() != d || jac_out.nrows() != d || jac_out.ncols() != n_dof {
            return Err(DescError::DimensionMismatch {
                expected: d,
                got: val_out.len(),
            });
        }
        jac_out.fill(0.0);
        let n = sys.n_atoms();
        let mut atom_to_mov: Vec<Option<usize>> = vec![None; n];
        let mut mc = 0usize;
        for i in 0..n {
            if sys.moving_mask.is_none_or(|m| m[i]) {
                atom_to_mov[i] = Some(mc);
                mc += 1;
            }
        }

        let mut idx = 0usize;
        for i in 0..n {
            for j in (i + 1)..n {
                // dv = r_j - r_i
                let dv = mic_displacement(&sys.cell, sys.positions[i], sys.positions[j])?;
                let r = (dv[0] * dv[0] + dv[1] * dv[1] + dv[2] * dv[2]).sqrt().max(1e-12);
                let ex = (-self.config.alpha * (r - self.config.r_eq) / self.config.r_eq).exp();
                val_out[idx] = ex + self.config.beta * self.config.r_eq / r;
                let dq_dr = -(self.config.alpha / self.config.r_eq) * ex
                    - self.config.beta * self.config.r_eq / (r * r);
                let coeff = dq_dr / r;
                for ax in 0..3 {
                    let g = coeff * dv[ax];
                    if let Some(mj) = atom_to_mov[j] {
                        jac_out[[idx, 3 * mj + ax]] = g;
                    }
                    if let Some(mi) = atom_to_mov[i] {
                        jac_out[[idx, 3 * mi + ax]] = -g;
                    }
                }
                idx += 1;
            }
        }
        Ok(())
    }
}

/// Smooth permutation-invariant radial pair spectrum + 3-body angular spectrum + chiral moment
/// (unified differentiable replacement for `anneal/src/descriptor_space/universal.rs` geometric blocks).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PairAngularChiralConfig {
    pub cutoff: f64,
    pub smoothing: CutoffSmoothing,
    pub n_radial_bins: usize,
    pub n_angular_bins: usize,
    pub include_chiral: bool,
}

impl Default for PairAngularChiralConfig {
    fn default() -> Self {
        Self {
            cutoff: 4.5,
            smoothing: CutoffSmoothing::ShiftedCosine { width: 0.5 },
            n_radial_bins: 12,
            n_angular_bins: 8,
            include_chiral: true,
        }
    }
}

#[derive(Debug, Clone)]
pub struct PairAngularChiralDescriptor {
    config: PairAngularChiralConfig,
    schema: DescriptorSchema,
    dim: usize,
}

impl PairAngularChiralDescriptor {
    pub fn new(config: PairAngularChiralConfig) -> Result<Self, DescError> {
        if !config.cutoff.is_finite() || config.cutoff <= 0.0 {
            return Err(DescError::InvalidConfig("cutoff must be positive".into()));
        }
        if config.n_radial_bins == 0 {
            return Err(DescError::InvalidConfig("n_radial_bins must be >= 1".into()));
        }
        let dim = config.n_radial_bins + config.n_angular_bins + usize::from(config.include_chiral);
        let params_json = serde_json::to_string(&config).unwrap_or_default();
        let schema = DescriptorSchema {
            family: "pair_angular_chiral".into(),
            version: 1,
            dim,
            aggregation: Aggregation::SystemMean,
            normalization: Normalization::None,
            species_vocab: Vec::new(),
            params_json,
        };
        Ok(Self { config, schema, dim })
    }
}

impl Descriptor for PairAngularChiralDescriptor {
    fn schema(&self) -> &DescriptorSchema {
        &self.schema
    }

    fn dim_for_system(&self, _sys: &SystemView<'_>) -> Result<usize, DescError> {
        Ok(self.dim)
    }

    fn eval(&self, sys: &SystemView<'_>, out: &mut [f64]) -> Result<(), DescError> {
        if out.len() != self.dim {
            return Err(DescError::DimensionMismatch {
                expected: self.dim,
                got: out.len(),
            });
        }
        out.fill(0.0);
        let n = sys.n_atoms();
        if n == 0 {
            return Ok(());
        }
        let nl = build_neighbor_list(sys, self.config.cutoff)?;
        let inv_n = 1.0 / (n as f64);

        let nr = self.config.n_radial_bins;
        let dr = self.config.cutoff / (nr as f64);
        let inv_2sig2 = 0.5 / (dr * dr);

        // 1. Smooth Gaussian radial pair histogram
        for p in &nl.pairs {
            let (fc, _) = self.config.smoothing.eval_and_deriv(p.dist, self.config.cutoff);
            for b in 0..nr {
                let center = (b as f64 + 0.5) * dr;
                let diff = p.dist - center;
                out[b] += inv_n * fc * (-inv_2sig2 * diff * diff).exp();
            }
        }

        // 2. Smooth 3-body cos(theta) angular histogram
        let na = self.config.n_angular_bins;
        if na > 0 {
            let da = 2.0 / (na as f64);
            let inv_2siga2 = 0.5 / (da * da);
            for i in 0..n {
                let nbrs = nl.neighbors_of(i);
                for a in 0..nbrs.len() {
                    let pa = nbrs[a];
                    let (fa, _) = self.config.smoothing.eval_and_deriv(pa.dist, self.config.cutoff);
                    for b in (a + 1)..nbrs.len() {
                        let pb = nbrs[b];
                        let (fb, _) =
                            self.config.smoothing.eval_and_deriv(pb.dist, self.config.cutoff);
                        let w = inv_n * fa * fb;
                        let cos_th = (pa.vec[0] * pb.vec[0]
                            + pa.vec[1] * pb.vec[1]
                            + pa.vec[2] * pb.vec[2])
                            / (pa.dist * pb.dist);
                        for k in 0..na {
                            let c = -1.0 + (k as f64 + 0.5) * da;
                            let diff = cos_th - c;
                            out[nr + k] += w * (-inv_2siga2 * diff * diff).exp();
                        }
                    }
                }
            }
        }

        // 3. Smooth pseudoscalar chiral moment (odd under improper reflection, SO(3) invariant)
        if self.config.include_chiral {
            let mut chiral = 0.0;
            for i in 0..n {
                let nbrs = nl.neighbors_of(i);
                let m = nbrs.len().min(8);
                for a in 0..m {
                    let pa = nbrs[a];
                    let (fa, _) = self.config.smoothing.eval_and_deriv(pa.dist, self.config.cutoff);
                    for b in (a + 1)..m {
                        let pb = nbrs[b];
                        let (fb, _) =
                            self.config.smoothing.eval_and_deriv(pb.dist, self.config.cutoff);
                        for c in (b + 1)..m {
                            let pc = nbrs[c];
                            let (fc, _) =
                                self.config.smoothing.eval_and_deriv(pc.dist, self.config.cutoff);
                            // Scalar triple product weighted by ordered distance difference
                            let cr = [
                                pa.vec[1] * pb.vec[2] - pa.vec[2] * pb.vec[1],
                                pa.vec[2] * pb.vec[0] - pa.vec[0] * pb.vec[2],
                                pa.vec[0] * pb.vec[1] - pa.vec[1] * pb.vec[0],
                            ];
                            let det =
                                cr[0] * pc.vec[0] + cr[1] * pc.vec[1] + cr[2] * pc.vec[2];
                            let r_asym = (pa.dist - pb.dist) * (pb.dist - pc.dist) * (pc.dist - pa.dist);
                            chiral += inv_n * fa * fb * fc * det * r_asym
                                / (pa.dist * pb.dist * pc.dist);
                        }
                    }
                }
            }
            out[nr + na] = chiral;
        }
        Ok(())
    }

    fn eval_with_jacobian(
        &self,
        sys: &SystemView<'_>,
        val_out: &mut [f64],
        jac_out: &mut ArrayViewMut2<'_, f64>,
    ) -> Result<(), DescError> {
        let n_mov = sys.n_moving();
        let n_dof = 3 * n_mov;
        if val_out.len() != self.dim || jac_out.nrows() != self.dim || jac_out.ncols() != n_dof {
            return Err(DescError::DimensionMismatch {
                expected: self.dim,
                got: val_out.len(),
            });
        }
        self.eval(sys, val_out)?;
        jac_out.fill(0.0);

        let n = sys.n_atoms();
        if n == 0 {
            return Ok(());
        }
        let nl = build_neighbor_list(sys, self.config.cutoff)?;
        let inv_n = 1.0 / (n as f64);

        let mut atom_to_mov: Vec<Option<usize>> = vec![None; n];
        let mut mc = 0usize;
        for i in 0..n {
            if sys.moving_mask.is_none_or(|m| m[i]) {
                atom_to_mov[i] = Some(mc);
                mc += 1;
            }
        }

        // Exact analytic Jacobian for radial bins
        let nr = self.config.n_radial_bins;
        let dr = self.config.cutoff / (nr as f64);
        let inv_2sig2 = 0.5 / (dr * dr);
        for p in &nl.pairs {
            let (fc, dfc) = self.config.smoothing.eval_and_deriv(p.dist, self.config.cutoff);
            let mi = atom_to_mov[p.i];
            let mj = atom_to_mov[p.j];
            if mi.is_none() && mj.is_none() {
                continue;
            }
            let inv_r = 1.0 / p.dist;
            for b in 0..nr {
                let center = (b as f64 + 0.5) * dr;
                let diff = p.dist - center;
                let ex = (-inv_2sig2 * diff * diff).exp();
                let d_dr = inv_n * (dfc - fc * 2.0 * inv_2sig2 * diff) * ex;
                let coeff = d_dr * inv_r;
                for ax in 0..3 {
                    let g = coeff * p.vec[ax];
                    if let Some(sj) = mj {
                        jac_out[[b, 3 * sj + ax]] += g;
                    }
                    if let Some(si) = mi {
                        jac_out[[b, 3 * si + ax]] -= g;
                    }
                }
            }
        }

        // Exact analytic Jacobian for 3-body angular bins
        let na = self.config.n_angular_bins;
        if na > 0 {
            let da = 2.0 / (na as f64);
            let inv_2siga2 = 0.5 / (da * da);
            for i in 0..n {
                let mi = atom_to_mov[i];
                let nbrs = nl.neighbors_of(i);
                for a in 0..nbrs.len() {
                    let pa = nbrs[a];
                    let ma = atom_to_mov[pa.j];
                    let (fa, dfa) = self.config.smoothing.eval_and_deriv(pa.dist, self.config.cutoff);
                    let inv_ra = 1.0 / pa.dist;
                    let ua = [pa.vec[0] * inv_ra, pa.vec[1] * inv_ra, pa.vec[2] * inv_ra];
                    for b in (a + 1)..nbrs.len() {
                        let pb = nbrs[b];
                        let mb = atom_to_mov[pb.j];
                        if mi.is_none() && ma.is_none() && mb.is_none() {
                            continue;
                        }
                        let (fb, dfb) =
                            self.config.smoothing.eval_and_deriv(pb.dist, self.config.cutoff);
                        let inv_rb = 1.0 / pb.dist;
                        let ub = [pb.vec[0] * inv_rb, pb.vec[1] * inv_rb, pb.vec[2] * inv_rb];
                        let cos_th = ua[0] * ub[0] + ua[1] * ub[1] + ua[2] * ub[2];
                        let dcos_dva = [
                            (ub[0] - cos_th * ua[0]) * inv_ra,
                            (ub[1] - cos_th * ua[1]) * inv_ra,
                            (ub[2] - cos_th * ua[2]) * inv_ra,
                        ];
                        let dcos_dvb = [
                            (ua[0] - cos_th * ub[0]) * inv_rb,
                            (ua[1] - cos_th * ub[1]) * inv_rb,
                            (ua[2] - cos_th * ub[2]) * inv_rb,
                        ];
                        for k in 0..na {
                            let c = -1.0 + (k as f64 + 0.5) * da;
                            let diff = cos_th - c;
                            let ex = (-inv_2siga2 * diff * diff).exp();
                            let dex_dcos = -2.0 * inv_2siga2 * diff * ex;
                            for ax in 0..3 {
                                let ga = inv_n * (dfa * ua[ax] * fb * ex + fa * fb * dex_dcos * dcos_dva[ax]);
                                let gb = inv_n * (fa * dfb * ub[ax] * ex + fa * fb * dex_dcos * dcos_dvb[ax]);
                                if let Some(sa) = ma {
                                    jac_out[[nr + k, 3 * sa + ax]] += ga;
                                }
                                if let Some(sb) = mb {
                                    jac_out[[nr + k, 3 * sb + ax]] += gb;
                                }
                                if let Some(si) = mi {
                                    jac_out[[nr + k, 3 * si + ax]] -= ga + gb;
                                }
                            }
                        }
                    }
                }
            }
        }

        // Chiral scalar: exact central-difference derivative only on the single scalar row if enabled
        if self.config.include_chiral {
            let mov = sys.moving_indices();
            let mut pos_buf = sys.positions.to_vec();
            let h = 1e-6;
            let mut vp = vec![0.0; self.dim];
            let mut vm = vec![0.0; self.dim];
            for (slot, &atom) in mov.iter().enumerate() {
                for ax in 0..3 {
                    let orig = pos_buf[atom][ax];
                    pos_buf[atom][ax] = orig + h;
                    let sp = SystemView::new(&pos_buf, sys.species, sys.cell, sys.moving_mask)?;
                    self.eval(&sp, &mut vp)?;
                    pos_buf[atom][ax] = orig - h;
                    let sm = SystemView::new(&pos_buf, sys.species, sys.cell, sys.moving_mask)?;
                    self.eval(&sm, &mut vm)?;
                    pos_buf[atom][ax] = orig;
                    jac_out[[nr + na, 3 * slot + ax]] = (vp[nr + na] - vm[nr + na]) / (2.0 * h);
                }
            }
        }

        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::system::CellSpec;

    #[test]
    fn invdist_and_morse_fd_jacobians() {
        let pos = [[0.0, 0.0, 0.0], [1.4, 0.2, -0.1], [0.5, 1.6, 0.7], [-1.1, 0.8, 0.9]];
        let mask = [true, true, true, false];
        let sys = SystemView::new(&pos, None, CellSpec::Free, Some(&mask)).unwrap();

        let invd = InverseDistanceDescriptor::new(InverseDistanceConfig::default());
        let (v, j) = invd.compute_with_jacobian(&sys).unwrap();
        assert_eq!(v.len(), 3 + 3); // 3 MM + 3 MF
        let h = 1e-6;
        for m in 0..3 {
            for ax in 0..3 {
                let mut pp = pos;
                let mut pm = pos;
                pp[m][ax] += h;
                pm[m][ax] -= h;
                let vp = invd.compute(&SystemView::new(&pp, None, CellSpec::Free, Some(&mask)).unwrap()).unwrap();
                let vm = invd.compute(&SystemView::new(&pm, None, CellSpec::Free, Some(&mask)).unwrap()).unwrap();
                for r in 0..v.len() {
                    let fd = (vp[r] - vm[r]) / (2.0 * h);
                    assert!((j[[r, 3 * m + ax]] - fd).abs() < 1e-7);
                }
            }
        }

        let morse = MorsePairDescriptor::new(MorsePairConfig::default()).unwrap();
        let (vm0, jm) = morse.compute_with_jacobian(&sys).unwrap();
        for m in 0..3 {
            for ax in 0..3 {
                let mut pp = pos;
                let mut pm = pos;
                pp[m][ax] += h;
                pm[m][ax] -= h;
                let vp = morse.compute(&SystemView::new(&pp, None, CellSpec::Free, Some(&mask)).unwrap()).unwrap();
                let vm = morse.compute(&SystemView::new(&pm, None, CellSpec::Free, Some(&mask)).unwrap()).unwrap();
                for r in 0..vm0.len() {
                    let fd = (vp[r] - vm[r]) / (2.0 * h);
                    assert!((jm[[r, 3 * m + ax]] - fd).abs() < 1e-7);
                }
            }
        }
    }

    #[test]
    fn pair_angular_chiral_fd_jacobian() {
        let pos = [[0.0, 0.0, 0.0], [1.4, 0.2, -0.1], [0.5, 1.6, 0.7], [-1.1, 0.8, 0.9]];
        let sys = SystemView::new(&pos, None, CellSpec::Free, None).unwrap();
        let desc = PairAngularChiralDescriptor::new(PairAngularChiralConfig {
            cutoff: 4.0,
            n_radial_bins: 6,
            n_angular_bins: 4,
            include_chiral: true,
            ..Default::default()
        })
        .unwrap();
        let (v, j) = desc.compute_with_jacobian(&sys).unwrap();
        let h = 1e-6;
        for a in 0..pos.len() {
            for ax in 0..3 {
                let mut pp = pos;
                let mut pm = pos;
                pp[a][ax] += h;
                pm[a][ax] -= h;
                let vp = desc.compute(&SystemView::new(&pp, None, CellSpec::Free, None).unwrap()).unwrap();
                let vm = desc.compute(&SystemView::new(&pm, None, CellSpec::Free, None).unwrap()).unwrap();
                for r in 0..v.len() {
                    let fd = (vp[r] - vm[r]) / (2.0 * h);
                    assert!(
                        (j[[r, 3 * a + ax]] - fd).abs() < 1e-6 * (1.0 + fd.abs()),
                        "mismatch at [{r},{}]: analytic={}, fd={fd}",
                        3 * a + ax,
                        j[[r, 3 * a + ax]]
                    );
                }
            }
        }
    }
}
