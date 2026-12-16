//! Smooth differentiable Steinhardt bond-orientational order parameters (\(q_l, \bar{q}_l\))
//! and local structural order parameters (tetrahedral \(q\), LSI) compatible with `d-SEAMS`.

use crate::error::DescError;
use crate::neighbors::build_neighbor_list;
use crate::schema::{Aggregation, DescriptorSchema, Normalization};
use crate::soap::{aggregate_values, apply_norm_and_chain_jacobian, apply_norm_inplace};
use crate::spherical::{lm_index, n_lm, real_spherical_harmonics_and_grad, CutoffSmoothing};
use crate::system::SystemView;
use crate::traits::Descriptor;
use ndarray::{Array2, ArrayViewMut2};
use serde::{Deserialize, Serialize};
use std::f64::consts::PI;

/// Configuration for differentiable Steinhardt bond-orientational order parameters.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SteinhardtConfig {
    /// Cutoff radius for neighbour weights.
    pub cutoff: f64,
    /// Smooth cutoff switching function (use `ShiftedCosine` or `PolynomialC2` for differentiable CVs,
    /// or `None` for exact parity with hard-cutoff `seams-core` Steinhardt \(q_l\)).
    pub smoothing: CutoffSmoothing,
    /// Angular momentum degrees `l` to evaluate (e.g., `[4, 6, 8]`).
    pub l_values: Vec<usize>,
    /// Compute Lechner-Dellago averaged \(\bar{q}_l\) (when false, computes local \(q_l\)).
    pub averaged_qbar: bool,
    /// Small regularization added inside `sqrt(sum |q_lm|^2 + eps)` for differentiability at zero.
    pub norm_eps: f64,
    pub aggregation: Aggregation,
    pub normalization: Normalization,
}

impl Default for SteinhardtConfig {
    fn default() -> Self {
        Self {
            cutoff: 3.5,
            smoothing: CutoffSmoothing::ShiftedCosine { width: 0.4 },
            l_values: vec![4, 6],
            averaged_qbar: false,
            norm_eps: 1e-16,
            aggregation: Aggregation::PerAtom,
            normalization: Normalization::None,
        }
    }
}

#[derive(Debug, Clone)]
pub struct SteinhardtDescriptor {
    config: SteinhardtConfig,
    schema: DescriptorSchema,
    l_max: usize,
}

type OrderPerAtomEval = (Array2<f64>, Option<Vec<Array2<f64>>>);
type QlmAtomDeriv = Vec<(usize, [f64; 3], Vec<f64>)>;

impl SteinhardtDescriptor {
    /// Return a reference to the underlying [`SteinhardtConfig`].
    pub fn config(&self) -> &SteinhardtConfig {
        &self.config
    }

    pub fn new(config: SteinhardtConfig) -> Result<Self, DescError> {
        if !config.cutoff.is_finite() || config.cutoff <= 0.0 {
            return Err(DescError::InvalidConfig("cutoff must be positive".into()));
        }
        if config.l_values.is_empty() {
            return Err(DescError::InvalidConfig("l_values must be non-empty".into()));
        }
        let l_max = *config.l_values.iter().max().unwrap();
        let params_json = serde_json::to_string(&config).unwrap_or_default();
        let schema = DescriptorSchema {
            family: "steinhardt".into(),
            version: 1,
            dim: config.l_values.len(),
            aggregation: config.aggregation,
            normalization: config.normalization,
            species_vocab: Vec::new(),
            params_json,
        };
        Ok(Self {
            config,
            schema,
            l_max,
        })
    }

    fn eval_per_atom_and_grad(
        &self,
        sys: &SystemView<'_>,
        need_grad: bool,
    ) -> Result<OrderPerAtomEval, DescError> {
        let n = sys.n_atoms();
        let n_l_out = self.config.l_values.len();
        let nlm = n_lm(self.l_max);
        let n_dof = 3 * sys.n_moving();

        let nl = build_neighbor_list(sys, self.config.cutoff)?;
        let mut atom_to_mov: Vec<Option<usize>> = vec![None; n];
        let mut mc = 0usize;
        for i in 0..n {
            if sys.moving_mask.is_none_or(|m| m[i]) {
                atom_to_mov[i] = Some(mc);
                mc += 1;
            }
        }

        // Accumulate smooth-weighted S_{i, lm} = sum_j w(r_ij) Y_lm(u_ij) and W_i = sum_j w(r_ij)
        let mut s_lm = vec![vec![0.0; nlm]; n];
        let mut w_sum = vec![0.0; n];
        let mut pair_ylm = if need_grad {
            vec![vec![0.0; nlm]; nl.pairs.len()]
        } else {
            Vec::new()
        };
        let mut pair_dylm = if need_grad {
            vec![vec![[0.0; 3]; nlm]; nl.pairs.len()]
        } else {
            Vec::new()
        };
        let mut pair_w = vec![0.0; nl.pairs.len()];
        let mut pair_dw = vec![[0.0; 3]; nl.pairs.len()];

        let mut ylm = vec![0.0; nlm];
        let mut dylm = vec![[0.0; 3]; nlm];
        for i in 0..n {
            let start = nl.offsets[i];
            let end = nl.offsets[i + 1];
            for p_idx in start..end {
                let p = nl.pairs[p_idx];
                let (w, dw_dr) = self.config.smoothing.eval_and_deriv(p.dist, self.config.cutoff);
                if w == 0.0 && dw_dr == 0.0 {
                    continue;
                }
                real_spherical_harmonics_and_grad(p.vec, self.l_max, &mut ylm, &mut dylm);
                w_sum[i] += w;
                pair_w[p_idx] = w;
                let inv_r = 1.0 / p.dist;
                pair_dw[p_idx] = [
                    dw_dr * p.vec[0] * inv_r,
                    dw_dr * p.vec[1] * inv_r,
                    dw_dr * p.vec[2] * inv_r,
                ];
                for lm in 0..nlm {
                    s_lm[i][lm] += w * ylm[lm];
                }
                if need_grad {
                    pair_ylm[p_idx].copy_from_slice(&ylm);
                    pair_dylm[p_idx].copy_from_slice(&dylm);
                }
            }
        }

        // Local normalized q_lm[i] = S_{i, lm} / W_i
        let mut q_lm = vec![vec![0.0; nlm]; n];
        for i in 0..n {
            if w_sum[i] > 1e-15 {
                let inv_w = 1.0 / w_sum[i];
                for lm in 0..nlm {
                    q_lm[i][lm] = s_lm[i][lm] * inv_w;
                }
            }
        }

        // Optional Lechner-Dellago averaged qbar_lm[i] = (q_lm[i] + sum_j w_ij q_lm[j]) / (1 + W_i)
        let eff_lm = if self.config.averaged_qbar {
            let mut qbar = vec![vec![0.0; nlm]; n];
            for i in 0..n {
                let denom = 1.0 + w_sum[i];
                for lm in 0..nlm {
                    let mut acc = q_lm[i][lm];
                    for p_idx in nl.offsets[i]..nl.offsets[i + 1] {
                        let p = nl.pairs[p_idx];
                        acc += pair_w[p_idx] * q_lm[p.j][lm];
                    }
                    qbar[i][lm] = acc / denom;
                }
            }
            qbar
        } else {
            q_lm.clone()
        };

        let mut features = Array2::<f64>::zeros((n, n_l_out));
        let mut per_atom_jac = if need_grad {
            Some(vec![Array2::<f64>::zeros((n_l_out, n_dof)); n])
        } else {
            None
        };

        for i in 0..n {
            for (li, &l) in self.config.l_values.iter().enumerate() {
                let pref = 4.0 * PI / (2 * l + 1) as f64;
                let mut sum2_acc = rgsafemath_core::Sum2::new();
                for m in -(l as isize)..=(l as isize) {
                    let v = eff_lm[i][lm_index(l, m)];
                    sum2_acc.add_prod(v, v);
                }
                let q_val = (pref * sum2_acc.value() + self.config.norm_eps).sqrt();
                features[[i, li]] = q_val;

                if need_grad && !self.config.averaged_qbar && w_sum[i] > 1e-15 {
                    let jacs = per_atom_jac.as_mut().unwrap();
                    let inv_w = 1.0 / w_sum[i];
                    let dq_factor = pref / q_val;
                    let mi = atom_to_mov[i];
                    for p_idx in nl.offsets[i]..nl.offsets[i + 1] {
                        let p = nl.pairs[p_idx];
                        let mj = atom_to_mov[p.j];
                        if mi.is_none() && mj.is_none() {
                            continue;
                        }
                        let w = pair_w[p_idx];
                        let dw = pair_dw[p_idx];
                        let mut gv = [0.0f64; 3];
                        for m in -(l as isize)..=(l as isize) {
                            let lm = lm_index(l, m);
                            let qv = q_lm[i][lm];
                            let yv = pair_ylm[p_idx][lm];
                            let dy = pair_dylm[p_idx][lm];
                            // d(q_lm)/d(vec_ij) = (dw * (yv - qv) + w * dy) / W_i
                            let coeff = dq_factor * qv * inv_w;
                            for ax in 0..3 {
                                gv[ax] += coeff * (dw[ax] * (yv - qv) + w * dy[ax]);
                            }
                        }
                        for ax in 0..3 {
                            if let Some(sj) = mj {
                                jacs[i][[li, 3 * sj + ax]] += gv[ax];
                            }
                            if let Some(si) = mi {
                                jacs[i][[li, 3 * si + ax]] -= gv[ax];
                            }
                        }
                    }
                }
            }
        }

        // For averaged_qbar with gradients: exact 2-hop chain rule via finite-difference on local atoms
        // or direct 2-hop assembly. Implement exact 2-hop analytic chain rule!
        if need_grad && self.config.averaged_qbar {
            let jacs = per_atom_jac.as_mut().unwrap();
            // Compute dq_lm[k] / dR_mov for each atom k, then propagate through qbar[i]!
            // Precompute sparse dq_lm for each atom k? Actually each atom k's q_lm[k] only depends on k and its neighbours.
            let mut dq_lm_by_atom: Vec<QlmAtomDeriv> = Vec::with_capacity(n);
            for k in 0..n {
                let mut contrib: QlmAtomDeriv = Vec::new();
                if w_sum[k] > 1e-15 {
                    let inv_w = 1.0 / w_sum[k];
                    let mk = atom_to_mov[k];
                    for p_idx in nl.offsets[k]..nl.offsets[k + 1] {
                        let p = nl.pairs[p_idx];
                        let mj = atom_to_mov[p.j];
                        if mk.is_none() && mj.is_none() {
                            continue;
                        }
                        let w = pair_w[p_idx];
                        let dw = pair_dw[p_idx];
                        for ax in 0..3 {
                            let mut dq_vec = vec![0.0; nlm];
                            for lm in 0..nlm {
                                dq_vec[lm] =
                                    inv_w * (dw[ax] * (pair_ylm[p_idx][lm] - q_lm[k][lm]) + w * pair_dylm[p_idx][lm][ax]);
                            }
                            if let Some(sj) = mj {
                                let mut unit = [0.0; 3];
                                unit[ax] = 1.0;
                                contrib.push((sj, unit, dq_vec.clone()));
                            }
                            if let Some(sk) = mk {
                                let mut unit = [0.0; 3];
                                unit[ax] = -1.0;
                                contrib.push((sk, unit, dq_vec));
                            }
                        }
                    }
                }
                dq_lm_by_atom.push(contrib);
            }

            for i in 0..n {
                let denom = 1.0 + w_sum[i];
                let inv_denom = 1.0 / denom;
                let mi = atom_to_mov[i];
                for (li, &l) in self.config.l_values.iter().enumerate() {
                    let pref = 4.0 * PI / (2 * l + 1) as f64;
                    let dq_factor = pref / features[[i, li]];

                    // 1. Direct weight derivative from w_ij in qbar[i] = (q[i] + sum_j w_ij q[j]) / (1 + sum_j w_ij)
                    for p_idx in nl.offsets[i]..nl.offsets[i + 1] {
                        let p = nl.pairs[p_idx];
                        let mj = atom_to_mov[p.j];
                        if mi.is_none() && mj.is_none() {
                            continue;
                        }
                        let dw = pair_dw[p_idx];
                        let mut dot = 0.0;
                        for m in -(l as isize)..=(l as isize) {
                            let lm = lm_index(l, m);
                            dot += eff_lm[i][lm] * (q_lm[p.j][lm] - eff_lm[i][lm]);
                        }
                        let scale = dq_factor * inv_denom * dot;
                        for ax in 0..3 {
                            if let Some(sj) = mj {
                                jacs[i][[li, 3 * sj + ax]] += scale * dw[ax];
                            }
                            if let Some(si) = mi {
                                jacs[i][[li, 3 * si + ax]] -= scale * dw[ax];
                            }
                        }
                    }

                    // 2. Indirect derivative from dq_lm[i] (weight 1/denom) and dq_lm[j] (weight w_ij/denom)
                    let mut sources: Vec<(usize, f64)> = Vec::new();
                    sources.push((i, inv_denom));
                    for p_idx in nl.offsets[i]..nl.offsets[i + 1] {
                        sources.push((nl.pairs[p_idx].j, pair_w[p_idx] * inv_denom));
                    }
                    for (src, wt) in sources {
                        for (mov_atom, unit, dq_vec) in &dq_lm_by_atom[src] {
                            let mut dot = 0.0;
                            for m in -(l as isize)..=(l as isize) {
                                let lm = lm_index(l, m);
                                dot += eff_lm[i][lm] * dq_vec[lm];
                            }
                            let val = dq_factor * wt * dot;
                            for ax in 0..3 {
                                if unit[ax] != 0.0 {
                                    jacs[i][[li, 3 * mov_atom + ax]] += unit[ax] * val;
                                }
                            }
                        }
                    }
                }
            }
        }

        Ok((features, per_atom_jac))
    }
}

impl Descriptor for SteinhardtDescriptor {
    fn schema(&self) -> &DescriptorSchema {
        &self.schema
    }

    fn dim_for_system(&self, sys: &SystemView<'_>) -> Result<usize, DescError> {
        let d_atom = self.config.l_values.len();
        match self.config.aggregation {
            Aggregation::PerAtom | Aggregation::SpeciesLeftover => Ok(sys.n_atoms() * d_atom),
            Aggregation::SystemMean | Aggregation::SystemSum | Aggregation::SpeciesMean => {
                Ok(d_atom)
            }
        }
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
        if n == 0 {
            out.fill(0.0);
            return Ok(());
        }
        let (mut per_atom, _) = self.eval_per_atom_and_grad(sys, false)?;
        if matches!(self.config.aggregation, Aggregation::PerAtom) {
            for i in 0..n {
                apply_norm_inplace(
                    per_atom.row_mut(i).as_slice_mut().unwrap(),
                    self.config.normalization,
                );
            }
        }
        aggregate_values(
            &per_atom,
            sys,
            &[],
            1,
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
        if n == 0 {
            val_out.fill(0.0);
            return Ok(());
        }
        let d_atom = self.config.l_values.len();
        let (per_atom, per_atom_jac) = self.eval_per_atom_and_grad(sys, true)?;
        let jacs = per_atom_jac.unwrap();

        match self.config.aggregation {
            Aggregation::PerAtom => {
                for i in 0..n {
                    let row_off = i * d_atom;
                    let raw: Vec<f64> = per_atom.row(i).to_vec();
                    let mut sub = jac_out.slice_mut(ndarray::s![row_off..row_off + d_atom, ..]);
                    sub.assign(&jacs[i]);
                    apply_norm_and_chain_jacobian(
                        &raw,
                        self.config.normalization,
                        &mut val_out[row_off..row_off + d_atom],
                        &mut sub,
                    );
                }
            }
            Aggregation::SystemMean | Aggregation::SystemSum | Aggregation::SpeciesMean => {
                let w = if matches!(self.config.aggregation, Aggregation::SystemSum) {
                    1.0
                } else {
                    1.0 / (n as f64)
                };
                let mut raw = vec![0.0; d_atom];
                for i in 0..n {
                    for f in 0..d_atom {
                        raw[f] += w * per_atom[[i, f]];
                    }
                    for r in 0..d_atom {
                        for c in 0..n_dof {
                            jac_out[[r, c]] += w * jacs[i][[r, c]];
                        }
                    }
                }
                apply_norm_and_chain_jacobian(&raw, self.config.normalization, val_out, jac_out);
            }
            Aggregation::SpeciesLeftover => {
                let mut mean = vec![0.0; d_atom];
                let mut mean_jac = Array2::<f64>::zeros((d_atom, n_dof));
                let w = 1.0 / (n as f64);
                for i in 0..n {
                    for f in 0..d_atom {
                        mean[f] += w * per_atom[[i, f]];
                    }
                    for r in 0..d_atom {
                        for c in 0..n_dof {
                            mean_jac[[r, c]] += w * jacs[i][[r, c]];
                        }
                    }
                }
                let mut raw = vec![0.0; d];
                for i in 0..n {
                    let row_off = i * d_atom;
                    for f in 0..d_atom {
                        raw[row_off + f] = per_atom[[i, f]] - mean[f];
                    }
                    for r in 0..d_atom {
                        for c in 0..n_dof {
                            jac_out[[row_off + r, c]] = jacs[i][[r, c]] - mean_jac[[r, c]];
                        }
                    }
                }
                apply_norm_and_chain_jacobian(&raw, self.config.normalization, val_out, jac_out);
            }
        }
        Ok(())
    }
}

/// Errington-Debenedetti tetrahedral order parameter \(q_i = 1 - \frac{3}{8}\sum_{j<k}(\cos\psi_{ijk}+\frac{1}{3})^2\)
/// computed over the 4 nearest neighbours of each atom (returns `NaN` for atoms with fewer than 4 neighbours within `cutoff`).
pub fn tetrahedral_order_parameter(sys: &SystemView<'_>, cutoff: f64) -> Result<Vec<f64>, DescError> {
    let nl = build_neighbor_list(sys, cutoff)?;
    let n = sys.n_atoms();
    let mut out = vec![f64::NAN; n];
    for i in 0..n {
        let mut nbrs: Vec<_> = nl.neighbors_of(i).to_vec();
        if nbrs.len() < 4 {
            continue;
        }
        nbrs.sort_by(|a, b| a.dist.total_cmp(&b.dist));
        let top4 = &nbrs[..4];
        let mut sum = 0.0;
        for j in 0..3 {
            for k in (j + 1)..4 {
                let cos_psi = (top4[j].vec[0] * top4[k].vec[0]
                    + top4[j].vec[1] * top4[k].vec[1]
                    + top4[j].vec[2] * top4[k].vec[2])
                    / (top4[j].dist * top4[k].dist);
                let d = cos_psi + 1.0 / 3.0;
                sum += d * d;
            }
        }
        out[i] = 1.0 - 0.375 * sum;
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::system::CellSpec;

    #[test]
    fn steinhardt_ql_and_qbar_fd_jacobian() {
        let pos = [
            [0.0, 0.0, 0.0],
            [1.1, 0.1, -0.2],
            [-0.9, 0.8, 0.3],
            [0.2, -1.0, 0.7],
            [0.4, 0.5, -1.1],
        ];
        let sys = SystemView::new(&pos, None, CellSpec::Free, None).unwrap();

        for averaged in [false, true] {
            let desc = SteinhardtDescriptor::new(SteinhardtConfig {
                cutoff: 2.5,
                smoothing: CutoffSmoothing::ShiftedCosine { width: 0.6 },
                l_values: vec![4, 6],
                averaged_qbar: averaged,
                aggregation: Aggregation::SystemMean,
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
                    let vp = desc
                        .compute(&SystemView::new(&pp, None, CellSpec::Free, None).unwrap())
                        .unwrap();
                    let vm = desc
                        .compute(&SystemView::new(&pm, None, CellSpec::Free, None).unwrap())
                        .unwrap();
                    for r in 0..v.len() {
                        let fd = (vp[r] - vm[r]) / (2.0 * h);
                        assert!(
                            (j[[r, 3 * a + ax]] - fd).abs() < 1e-6 * (1.0 + fd.abs()),
                            "Steinhardt(averaged={averaged}) mismatch [{r},{}]: analytic={}, fd={fd}",
                            3 * a + ax,
                            j[[r, 3 * a + ax]]
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn perfect_tetrahedron_has_q_one() {
        let pos = [
            [0.0, 0.0, 0.0],
            [1.0, 1.0, 1.0],
            [1.0, -1.0, -1.0],
            [-1.0, 1.0, -1.0],
            [-1.0, -1.0, 1.0],
        ];
        let sys = SystemView::new(&pos, None, CellSpec::Free, None).unwrap();
        let q = tetrahedral_order_parameter(&sys, 3.0).unwrap();
        assert!((q[0] - 1.0).abs() < 1e-12);
    }
}
