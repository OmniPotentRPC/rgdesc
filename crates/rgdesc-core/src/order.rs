//! Smooth differentiable Steinhardt bond-orientational order parameters (\(q_l, \bar{q}_l\))
//! and local structural order parameters (tetrahedral \(q\), LSI) compatible with `d-SEAMS`.

use crate::error::DescError;
use crate::neighbors::build_neighbor_list;
use crate::schema::{Aggregation, DescriptorSchema, Normalization};
use crate::soap::{
    aggregate_values, apply_norm_and_chain_jacobian, apply_norm_inplace, apply_norm_second_order,
    pullback_norm_jet,
};
use crate::spherical::{
    CutoffSmoothing, lm_index, n_lm, real_spherical_harmonics_and_grad,
    real_spherical_harmonics_and_grad_jet,
};
use crate::system::SystemView;
use crate::traits::Descriptor;
use ndarray::{Array2, ArrayViewMut2};
use rgsafemath_core::{Sum2, unit_roundoff};
use serde::{Deserialize, Serialize};
use std::f64::consts::PI;

/// Minimum accumulated neighbour weight sum below which an atom is treated as isolated.
const WEIGHT_SUM_TOL: f64 = 8.0 * unit_roundoff();

/// First-order dual number `(v, d)` representing `(val, D_v val)` for exact
/// forward-over-reverse second-order adjoint propagation.
#[derive(Debug, Clone, Copy, Default)]
struct Dual {
    v: f64,
    d: f64,
}

impl Dual {
    #[inline]
    const fn new(v: f64, d: f64) -> Self {
        Self { v, d }
    }

    #[inline]
    const fn constant(v: f64) -> Self {
        Self { v, d: 0.0 }
    }

    #[inline]
    fn add(self, rhs: Self) -> Self {
        Self {
            v: self.v + rhs.v,
            d: self.d + rhs.d,
        }
    }

    #[inline]
    fn sub(self, rhs: Self) -> Self {
        Self {
            v: self.v - rhs.v,
            d: self.d - rhs.d,
        }
    }

    #[inline]
    fn mul(self, rhs: Self) -> Self {
        Self {
            v: self.v * rhs.v,
            d: self.v * rhs.d + self.d * rhs.v,
        }
    }

    #[inline]
    fn div(self, rhs: Self) -> Self {
        let q = self.v / rhs.v;
        Self {
            v: q,
            d: (self.d - rhs.d * q) / rhs.v,
        }
    }

    #[inline]
    fn scale(self, s: f64) -> Self {
        Self {
            v: self.v * s,
            d: self.d * s,
        }
    }

    #[inline]
    fn sqrt(self) -> Self {
        let s = self.v.sqrt();
        Self {
            v: s,
            d: if s > unit_roundoff() {
                0.5 * self.d / s
            } else {
                0.0
            },
        }
    }
}

/// Compensated (`Sum2`) accumulator for `Dual` 1-jets.
#[derive(Clone)]
struct DualSum2 {
    v: Sum2,
    d: Sum2,
}

impl DualSum2 {
    #[inline]
    fn new() -> Self {
        Self {
            v: Sum2::new(),
            d: Sum2::new(),
        }
    }

    #[inline]
    fn add_dual(&mut self, x: Dual) {
        self.v.add(x.v);
        self.d.add(x.d);
    }

    #[inline]
    fn add_prod(&mut self, a: Dual, b: Dual) {
        self.v.add_prod(a.v, b.v);
        self.d.add_prod(a.v, b.d);
        self.d.add_prod(a.d, b.v);
    }

    #[inline]
    fn value(&self) -> Dual {
        Dual::new(self.v.value(), self.d.value())
    }
}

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
    /// Small regularization added inside `sqrt(sum |q_lm|^2 + eps)` for differentiability at zero
    /// (defaults to `rgsafemath_core::unit_roundoff()`).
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
            norm_eps: unit_roundoff(),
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
            return Err(DescError::InvalidConfig(
                "l_values must be non-empty".into(),
            ));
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
                let (w, dw_dr) = self
                    .config
                    .smoothing
                    .eval_and_deriv(p.dist, self.config.cutoff);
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
            if w_sum[i] > WEIGHT_SUM_TOL {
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
                let mut sum2_acc = Sum2::new();
                for m in -(l as isize)..=(l as isize) {
                    let v = eff_lm[i][lm_index(l, m)];
                    sum2_acc.add_prod(v, v);
                }
                let q_val = (pref * sum2_acc.value() + self.config.norm_eps).sqrt();
                features[[i, li]] = q_val;

                if need_grad
                    && !self.config.averaged_qbar
                    && w_sum[i] > WEIGHT_SUM_TOL
                    && q_val > unit_roundoff()
                {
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
                if w_sum[k] > WEIGHT_SUM_TOL {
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
                                dq_vec[lm] = inv_w
                                    * (dw[ax] * (pair_ylm[p_idx][lm] - q_lm[k][lm])
                                        + w * pair_dylm[p_idx][lm][ax]);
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
                    if features[[i, li]] <= unit_roundoff() {
                        continue;
                    }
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
        out.fill(0.0);
        let n = sys.n_atoms();
        if n == 0 || n_dof == 0 {
            return Ok(());
        }

        let n_l_out = self.config.l_values.len();
        let nlm = n_lm(self.l_max);
        let nl = build_neighbor_list(sys, self.config.cutoff)?;

        let mut u_atom = vec![[0.0_f64; 3]; n];
        let mut v_atom = vec![[0.0_f64; 3]; n];
        let mut mc = 0usize;
        for i in 0..n {
            if sys.moving_mask.is_none_or(|m| m[i]) {
                u_atom[i] = [u[3 * mc], u[3 * mc + 1], u[3 * mc + 2]];
                v_atom[i] = [v[3 * mc], v[3 * mc + 1], v[3 * mc + 2]];
                mc += 1;
            }
        }

        // Stage 1: Pairwise 2nd-order jets -> W_i and S_{i, lm}.
        let mut w_sum = vec![0.0_f64; n];
        let mut w_u_sum = vec![0.0_f64; n];
        let mut w_v_sum = vec![0.0_f64; n];
        let mut w_uv_sum = vec![0.0_f64; n];

        let mut s_lm = vec![vec![0.0_f64; nlm]; n];
        let mut s_u_lm = vec![vec![0.0_f64; nlm]; n];
        let mut s_v_lm = vec![vec![0.0_f64; nlm]; n];
        let mut s_uv_lm = vec![vec![0.0_f64; nlm]; n];

        let n_pairs = nl.pairs.len();
        let mut pair_w = vec![0.0_f64; n_pairs];
        let mut pair_wu = vec![0.0_f64; n_pairs];
        let mut pair_wv = vec![0.0_f64; n_pairs];
        let mut pair_wuv = vec![0.0_f64; n_pairs];

        let mut ylm = vec![0.0_f64; nlm];
        let mut dylm = vec![[0.0_f64; 3]; nlm];
        let mut dy_v = vec![0.0_f64; nlm];
        let mut ddy_v = vec![[0.0_f64; 3]; nlm];

        for i in 0..n {
            let mut wi_acc = Sum2::new();
            let mut wu_acc = Sum2::new();
            let mut wv_acc = Sum2::new();
            let mut wuv_acc = Sum2::new();
            let mut s_acc = vec![Sum2::new(); nlm];
            let mut su_acc = vec![Sum2::new(); nlm];
            let mut sv_acc = vec![Sum2::new(); nlm];
            let mut suv_acc = vec![Sum2::new(); nlm];

            for p_idx in nl.offsets[i]..nl.offsets[i + 1] {
                let p = nl.pairs[p_idx];
                let (w, dw_dr, d2w_dr2) = self
                    .config
                    .smoothing
                    .eval_deriv_and_second(p.dist, self.config.cutoff);
                if w == 0.0 && dw_dr == 0.0 && d2w_dr2 == 0.0 {
                    continue;
                }
                let du = [
                    u_atom[p.j][0] - u_atom[i][0],
                    u_atom[p.j][1] - u_atom[i][1],
                    u_atom[p.j][2] - u_atom[i][2],
                ];
                let dv = [
                    v_atom[p.j][0] - v_atom[i][0],
                    v_atom[p.j][1] - v_atom[i][1],
                    v_atom[p.j][2] - v_atom[i][2],
                ];

                let inv_r = 1.0 / p.dist;
                let ur = [p.vec[0] * inv_r, p.vec[1] * inv_r, p.vec[2] * inv_r];
                let r_u = ur[0] * du[0] + ur[1] * du[1] + ur[2] * du[2];
                let r_v = ur[0] * dv[0] + ur[1] * dv[1] + ur[2] * dv[2];
                let du_dot_dv = du[0] * dv[0] + du[1] * dv[1] + du[2] * dv[2];
                let r_uv = (du_dot_dv - r_u * r_v) * inv_r;

                let wu = dw_dr * r_u;
                let wv = dw_dr * r_v;
                let wuv = d2w_dr2 * r_u * r_v + dw_dr * r_uv;

                pair_w[p_idx] = w;
                pair_wu[p_idx] = wu;
                pair_wv[p_idx] = wv;
                pair_wuv[p_idx] = wuv;

                wi_acc.add(w);
                wu_acc.add(wu);
                wv_acc.add(wv);
                wuv_acc.add(wuv);

                real_spherical_harmonics_and_grad_jet(
                    p.vec, dv, self.l_max, &mut ylm, &mut dylm, &mut dy_v, &mut ddy_v,
                );

                for lm in 0..nlm {
                    let y = ylm[lm];
                    let dy = dylm[lm];
                    let y_u = dy[0] * du[0] + dy[1] * du[1] + dy[2] * du[2];
                    let y_v = dy_v[lm];
                    let ddy = ddy_v[lm];
                    let y_uv = ddy[0] * du[0] + ddy[1] * du[1] + ddy[2] * du[2];

                    s_acc[lm].add_prod(w, y);
                    su_acc[lm].add_prod(wu, y);
                    su_acc[lm].add_prod(w, y_u);
                    sv_acc[lm].add_prod(wv, y);
                    sv_acc[lm].add_prod(w, y_v);
                    suv_acc[lm].add_prod(wuv, y);
                    suv_acc[lm].add_prod(wu, y_v);
                    suv_acc[lm].add_prod(wv, y_u);
                    suv_acc[lm].add_prod(w, y_uv);
                }
            }

            w_sum[i] = wi_acc.value();
            w_u_sum[i] = wu_acc.value();
            w_v_sum[i] = wv_acc.value();
            w_uv_sum[i] = wuv_acc.value();
            for lm in 0..nlm {
                s_lm[i][lm] = s_acc[lm].value();
                s_u_lm[i][lm] = su_acc[lm].value();
                s_v_lm[i][lm] = sv_acc[lm].value();
                s_uv_lm[i][lm] = suv_acc[lm].value();
            }
        }

        // Stage 2: Local quotient q_{i, lm} = S_{i, lm} / W_i and 2nd-order jets.
        let mut q = vec![vec![0.0_f64; nlm]; n];
        let mut q_u = vec![vec![0.0_f64; nlm]; n];
        let mut q_v = vec![vec![0.0_f64; nlm]; n];
        let mut q_uv = vec![vec![0.0_f64; nlm]; n];
        for i in 0..n {
            if w_sum[i] > WEIGHT_SUM_TOL {
                let inv_w = 1.0 / w_sum[i];
                let wu = w_u_sum[i];
                let wv = w_v_sum[i];
                let wuv = w_uv_sum[i];
                for lm in 0..nlm {
                    let q0 = s_lm[i][lm] * inv_w;
                    let qu = (s_u_lm[i][lm] - wu * q0) * inv_w;
                    let qv = (s_v_lm[i][lm] - wv * q0) * inv_w;
                    let quv = (s_uv_lm[i][lm] - wuv * q0 - wu * qv - wv * qu) * inv_w;
                    q[i][lm] = q0;
                    q_u[i][lm] = qu;
                    q_v[i][lm] = qv;
                    q_uv[i][lm] = quv;
                }
            }
        }

        // Stage 3: Optional Lechner-Dellago averaged qbar_{i, lm}.
        let (eff, eff_u, eff_v, eff_uv) = if self.config.averaged_qbar {
            let mut e = vec![vec![0.0_f64; nlm]; n];
            let mut eu = vec![vec![0.0_f64; nlm]; n];
            let mut ev = vec![vec![0.0_f64; nlm]; n];
            let mut euv = vec![vec![0.0_f64; nlm]; n];
            for i in 0..n {
                let inv_d = 1.0 / (1.0 + w_sum[i]);
                let du_d = w_u_sum[i];
                let dv_d = w_v_sum[i];
                let duv_d = w_uv_sum[i];
                for lm in 0..nlm {
                    let mut t_acc = Sum2::from_value(q[i][lm]);
                    let mut tu_acc = Sum2::from_value(q_u[i][lm]);
                    let mut tv_acc = Sum2::from_value(q_v[i][lm]);
                    let mut tuv_acc = Sum2::from_value(q_uv[i][lm]);
                    for p_idx in nl.offsets[i]..nl.offsets[i + 1] {
                        let j = nl.pairs[p_idx].j;
                        let wp = pair_w[p_idx];
                        let wpu = pair_wu[p_idx];
                        let wpv = pair_wv[p_idx];
                        let wpuv = pair_wuv[p_idx];
                        let qj = q[j][lm];
                        let qju = q_u[j][lm];
                        let qjv = q_v[j][lm];
                        let qjuv = q_uv[j][lm];

                        t_acc.add_prod(wp, qj);
                        tu_acc.add_prod(wpu, qj);
                        tu_acc.add_prod(wp, qju);
                        tv_acc.add_prod(wpv, qj);
                        tv_acc.add_prod(wp, qjv);
                        tuv_acc.add_prod(wpuv, qj);
                        tuv_acc.add_prod(wpu, qjv);
                        tuv_acc.add_prod(wpv, qju);
                        tuv_acc.add_prod(wp, qjuv);
                    }
                    let e0 = t_acc.value() * inv_d;
                    let eu0 = (tu_acc.value() - du_d * e0) * inv_d;
                    let ev0 = (tv_acc.value() - dv_d * e0) * inv_d;
                    let euv0 = (tuv_acc.value() - duv_d * e0 - du_d * ev0 - dv_d * eu0) * inv_d;
                    e[i][lm] = e0;
                    eu[i][lm] = eu0;
                    ev[i][lm] = ev0;
                    euv[i][lm] = euv0;
                }
            }
            (e, eu, ev, euv)
        } else {
            (q, q_u, q_v, q_uv)
        };

        // Stage 4: Per-atom Steinhardt order parameters f_{i, li} and 2nd-order jets.
        let mut f_raw = vec![vec![0.0_f64; n_l_out]; n];
        let mut df_u_raw = vec![vec![0.0_f64; n_l_out]; n];
        let mut df_v_raw = vec![vec![0.0_f64; n_l_out]; n];
        let mut d2f_uv_raw = vec![vec![0.0_f64; n_l_out]; n];

        for i in 0..n {
            for (li, &l) in self.config.l_values.iter().enumerate() {
                let pref = 4.0 * PI / (2 * l + 1) as f64;
                let mut sig_acc = Sum2::new();
                let mut hu_acc = Sum2::new();
                let mut hv_acc = Sum2::new();
                let mut huv_acc = Sum2::new();
                for m in -(l as isize)..=(l as isize) {
                    let lm = lm_index(l, m);
                    let e0 = eff[i][lm];
                    let eu = eff_u[i][lm];
                    let ev = eff_v[i][lm];
                    let euv = eff_uv[i][lm];
                    sig_acc.add_prod(e0, e0);
                    hu_acc.add_prod(e0, eu);
                    hv_acc.add_prod(e0, ev);
                    huv_acc.add_prod(eu, ev);
                    huv_acc.add_prod(e0, euv);
                }
                let q_val = (pref * sig_acc.value() + self.config.norm_eps).sqrt();
                f_raw[i][li] = q_val;
                if q_val > unit_roundoff()
                    && (self.config.averaged_qbar || w_sum[i] > WEIGHT_SUM_TOL)
                {
                    let inv_q = 1.0 / q_val;
                    let fu = pref * hu_acc.value() * inv_q;
                    let fv = pref * hv_acc.value() * inv_q;
                    let fuv = (pref * huv_acc.value() - fu * fv) * inv_q;
                    df_u_raw[i][li] = fu;
                    df_v_raw[i][li] = fv;
                    d2f_uv_raw[i][li] = fuv;
                }
            }
        }

        // Stage 5: Aggregation + Normalization 2nd-order chain rule.
        match self.config.aggregation {
            Aggregation::PerAtom => {
                for i in 0..n {
                    let off = i * n_l_out;
                    apply_norm_second_order(
                        &f_raw[i],
                        &df_u_raw[i],
                        &df_v_raw[i],
                        &d2f_uv_raw[i],
                        self.config.normalization,
                        &mut out[off..off + n_l_out],
                    );
                }
            }
            Aggregation::SystemMean | Aggregation::SystemSum | Aggregation::SpeciesMean => {
                let wt = if matches!(self.config.aggregation, Aggregation::SystemSum) {
                    1.0
                } else {
                    1.0 / (n as f64)
                };
                let mut f_agg = vec![0.0_f64; n_l_out];
                let mut fu_agg = vec![0.0_f64; n_l_out];
                let mut fv_agg = vec![0.0_f64; n_l_out];
                let mut fuv_agg = vec![0.0_f64; n_l_out];
                for li in 0..n_l_out {
                    let mut a0 = Sum2::new();
                    let mut au = Sum2::new();
                    let mut av = Sum2::new();
                    let mut auv = Sum2::new();
                    for i in 0..n {
                        a0.add_prod(wt, f_raw[i][li]);
                        au.add_prod(wt, df_u_raw[i][li]);
                        av.add_prod(wt, df_v_raw[i][li]);
                        auv.add_prod(wt, d2f_uv_raw[i][li]);
                    }
                    f_agg[li] = a0.value();
                    fu_agg[li] = au.value();
                    fv_agg[li] = av.value();
                    fuv_agg[li] = auv.value();
                }
                apply_norm_second_order(
                    &f_agg,
                    &fu_agg,
                    &fv_agg,
                    &fuv_agg,
                    self.config.normalization,
                    out,
                );
            }
            Aggregation::SpeciesLeftover => {
                let wt = 1.0 / (n as f64);
                let mut mean = vec![0.0_f64; n_l_out];
                let mut mean_u = vec![0.0_f64; n_l_out];
                let mut mean_v = vec![0.0_f64; n_l_out];
                let mut mean_uv = vec![0.0_f64; n_l_out];
                for li in 0..n_l_out {
                    let mut a0 = Sum2::new();
                    let mut au = Sum2::new();
                    let mut av = Sum2::new();
                    let mut auv = Sum2::new();
                    for i in 0..n {
                        a0.add_prod(wt, f_raw[i][li]);
                        au.add_prod(wt, df_u_raw[i][li]);
                        av.add_prod(wt, df_v_raw[i][li]);
                        auv.add_prod(wt, d2f_uv_raw[i][li]);
                    }
                    mean[li] = a0.value();
                    mean_u[li] = au.value();
                    mean_v[li] = av.value();
                    mean_uv[li] = auv.value();
                }
                let mut raw = vec![0.0_f64; d];
                let mut raw_u = vec![0.0_f64; d];
                let mut raw_v = vec![0.0_f64; d];
                let mut raw_uv = vec![0.0_f64; d];
                for i in 0..n {
                    let off = i * n_l_out;
                    for li in 0..n_l_out {
                        raw[off + li] = f_raw[i][li] - mean[li];
                        raw_u[off + li] = df_u_raw[i][li] - mean_u[li];
                        raw_v[off + li] = df_v_raw[i][li] - mean_v[li];
                        raw_uv[off + li] = d2f_uv_raw[i][li] - mean_uv[li];
                    }
                }
                apply_norm_second_order(
                    &raw,
                    &raw_u,
                    &raw_v,
                    &raw_uv,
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
        let n = sys.n_atoms();
        if n == 0 || n_dof == 0 {
            return Ok(());
        }

        let n_l_out = self.config.l_values.len();
        let nlm = n_lm(self.l_max);
        let nl = build_neighbor_list(sys, self.config.cutoff)?;

        let mut atom_to_mov: Vec<Option<usize>> = vec![None; n];
        let mut v_atom = vec![[0.0_f64; 3]; n];
        let mut mc = 0usize;
        for i in 0..n {
            if sys.moving_mask.is_none_or(|m| m[i]) {
                atom_to_mov[i] = Some(mc);
                v_atom[i] = [v[3 * mc], v[3 * mc + 1], v[3 * mc + 2]];
                mc += 1;
            }
        }

        // Stage 1: Forward Dual 1-jet pass along v -> W_i, S_{i, lm}, and pair derivative jets.
        let n_pairs = nl.pairs.len();
        let mut w_sum = vec![Dual::default(); n];
        let mut s_lm = vec![vec![Dual::default(); nlm]; n];
        let mut pair_w = vec![Dual::default(); n_pairs];
        let mut pair_grad_w = vec![[Dual::default(); 3]; n_pairs];
        let mut pair_y: Vec<Vec<Dual>> = vec![Vec::new(); n_pairs];
        let mut pair_grad_y: Vec<Vec<[Dual; 3]>> = vec![Vec::new(); n_pairs];

        let mut ylm = vec![0.0_f64; nlm];
        let mut dylm = vec![[0.0_f64; 3]; nlm];
        let mut dy_v = vec![0.0_f64; nlm];
        let mut ddy_v = vec![[0.0_f64; 3]; nlm];

        for i in 0..n {
            let mut wi_acc = DualSum2::new();
            let mut s_acc = vec![DualSum2::new(); nlm];
            for p_idx in nl.offsets[i]..nl.offsets[i + 1] {
                let p = nl.pairs[p_idx];
                let (w0, dw_dr, d2w_dr2) = self
                    .config
                    .smoothing
                    .eval_deriv_and_second(p.dist, self.config.cutoff);
                if w0 == 0.0 && dw_dr == 0.0 && d2w_dr2 == 0.0 {
                    continue;
                }
                let active =
                    p.i != p.j && (atom_to_mov[p.i].is_some() || atom_to_mov[p.j].is_some());
                if !active {
                    let w_j = Dual::constant(w0);
                    pair_w[p_idx] = w_j;
                    wi_acc.add_dual(w_j);
                    real_spherical_harmonics_and_grad(p.vec, self.l_max, &mut ylm, &mut dylm);
                    for lm in 0..nlm {
                        s_acc[lm].add_prod(w_j, Dual::constant(ylm[lm]));
                    }
                    continue;
                }

                let dv = [
                    v_atom[p.j][0] - v_atom[i][0],
                    v_atom[p.j][1] - v_atom[i][1],
                    v_atom[p.j][2] - v_atom[i][2],
                ];
                let inv_r = 1.0 / p.dist;
                let ur = [p.vec[0] * inv_r, p.vec[1] * inv_r, p.vec[2] * inv_r];
                let dr = ur[0] * dv[0] + ur[1] * dv[1] + ur[2] * dv[2];
                let w_j = Dual::new(w0, dw_dr * dr);
                let dw_dr_j = Dual::new(dw_dr, d2w_dr2 * dr);
                let ur_j = [
                    Dual::new(ur[0], (dv[0] - dr * ur[0]) * inv_r),
                    Dual::new(ur[1], (dv[1] - dr * ur[1]) * inv_r),
                    Dual::new(ur[2], (dv[2] - dr * ur[2]) * inv_r),
                ];
                pair_w[p_idx] = w_j;
                pair_grad_w[p_idx] = [
                    dw_dr_j.mul(ur_j[0]),
                    dw_dr_j.mul(ur_j[1]),
                    dw_dr_j.mul(ur_j[2]),
                ];
                wi_acc.add_dual(w_j);

                real_spherical_harmonics_and_grad_jet(
                    p.vec, dv, self.l_max, &mut ylm, &mut dylm, &mut dy_v, &mut ddy_v,
                );
                let mut py = vec![Dual::default(); nlm];
                let mut pgy = vec![[Dual::default(); 3]; nlm];
                for lm in 0..nlm {
                    let yj = Dual::new(ylm[lm], dy_v[lm]);
                    py[lm] = yj;
                    pgy[lm] = [
                        Dual::new(dylm[lm][0], ddy_v[lm][0]),
                        Dual::new(dylm[lm][1], ddy_v[lm][1]),
                        Dual::new(dylm[lm][2], ddy_v[lm][2]),
                    ];
                    s_acc[lm].add_prod(w_j, yj);
                }
                pair_y[p_idx] = py;
                pair_grad_y[p_idx] = pgy;
            }
            w_sum[i] = wi_acc.value();
            for lm in 0..nlm {
                s_lm[i][lm] = s_acc[lm].value();
            }
        }

        // Stage 2: Local quotient q_{i, lm} = S_{i, lm} / W_i as Dual 1-jets.
        let mut q = vec![vec![Dual::default(); nlm]; n];
        for i in 0..n {
            if w_sum[i].v > WEIGHT_SUM_TOL {
                let wi = w_sum[i];
                for lm in 0..nlm {
                    q[i][lm] = s_lm[i][lm].div(wi);
                }
            }
        }

        // Stage 3: Optional Lechner-Dellago averaged qbar_{i, lm} as Dual 1-jets.
        let eff = if self.config.averaged_qbar {
            let mut e = vec![vec![Dual::default(); nlm]; n];
            for i in 0..n {
                let denom = w_sum[i].add(Dual::constant(1.0));
                for lm in 0..nlm {
                    let mut t_acc = DualSum2::new();
                    t_acc.add_dual(q[i][lm]);
                    for p_idx in nl.offsets[i]..nl.offsets[i + 1] {
                        let j = nl.pairs[p_idx].j;
                        t_acc.add_prod(pair_w[p_idx], q[j][lm]);
                    }
                    e[i][lm] = t_acc.value().div(denom);
                }
            }
            e
        } else {
            q.clone()
        };

        // Stage 4: Per-atom Steinhardt order parameters f_{i, li} as Dual 1-jets.
        let mut f_raw = vec![vec![Dual::default(); n_l_out]; n];
        for i in 0..n {
            for (li, &l) in self.config.l_values.iter().enumerate() {
                let pref = 4.0 * PI / (2 * l + 1) as f64;
                let mut sig_acc = DualSum2::new();
                for m in -(l as isize)..=(l as isize) {
                    let e0 = eff[i][lm_index(l, m)];
                    sig_acc.add_prod(e0, e0);
                }
                let sig = sig_acc.value();
                let arg = Dual::new(pref * sig.v + self.config.norm_eps, pref * sig.d);
                let q_val = arg.v.sqrt();
                f_raw[i][li] = if q_val > unit_roundoff()
                    && (self.config.averaged_qbar || w_sum[i].v > WEIGHT_SUM_TOL)
                {
                    arg.sqrt()
                } else {
                    Dual::new(q_val, 0.0)
                };
            }
        }

        // Stage 5: Reverse-over-forward through Normalization + Aggregation -> f_bar[i][li]: Dual.
        let mut f_bar = vec![vec![Dual::default(); n_l_out]; n];
        match self.config.aggregation {
            Aggregation::PerAtom => {
                let mut raw_i = vec![0.0_f64; n_l_out];
                let mut dv_i = vec![0.0_f64; n_l_out];
                let mut pb_i = vec![0.0_f64; n_l_out];
                let mut dpb_i = vec![0.0_f64; n_l_out];
                for i in 0..n {
                    for li in 0..n_l_out {
                        raw_i[li] = f_raw[i][li].v;
                        dv_i[li] = f_raw[i][li].d;
                    }
                    let off = i * n_l_out;
                    pullback_norm_jet(
                        &raw_i,
                        &dv_i,
                        &w[off..off + n_l_out],
                        self.config.normalization,
                        &mut pb_i,
                        &mut dpb_i,
                    );
                    for li in 0..n_l_out {
                        f_bar[i][li] = Dual::new(pb_i[li], dpb_i[li]);
                    }
                }
            }
            Aggregation::SystemMean | Aggregation::SystemSum | Aggregation::SpeciesMean => {
                let wt = if matches!(self.config.aggregation, Aggregation::SystemSum) {
                    1.0
                } else {
                    1.0 / (n as f64)
                };
                let mut raw_agg = vec![0.0_f64; n_l_out];
                let mut dv_agg = vec![0.0_f64; n_l_out];
                for li in 0..n_l_out {
                    let mut a0 = Sum2::new();
                    let mut ad = Sum2::new();
                    for i in 0..n {
                        a0.add_prod(wt, f_raw[i][li].v);
                        ad.add_prod(wt, f_raw[i][li].d);
                    }
                    raw_agg[li] = a0.value();
                    dv_agg[li] = ad.value();
                }
                let mut agg_bar = vec![0.0_f64; n_l_out];
                let mut d_agg_bar = vec![0.0_f64; n_l_out];
                pullback_norm_jet(
                    &raw_agg,
                    &dv_agg,
                    w,
                    self.config.normalization,
                    &mut agg_bar,
                    &mut d_agg_bar,
                );
                for i in 0..n {
                    for li in 0..n_l_out {
                        f_bar[i][li] = Dual::new(wt * agg_bar[li], wt * d_agg_bar[li]);
                    }
                }
            }
            Aggregation::SpeciesLeftover => {
                let wt = 1.0 / (n as f64);
                let mut mean_v = vec![0.0_f64; n_l_out];
                let mut mean_d = vec![0.0_f64; n_l_out];
                for li in 0..n_l_out {
                    let mut a0 = Sum2::new();
                    let mut ad = Sum2::new();
                    for i in 0..n {
                        a0.add_prod(wt, f_raw[i][li].v);
                        ad.add_prod(wt, f_raw[i][li].d);
                    }
                    mean_v[li] = a0.value();
                    mean_d[li] = ad.value();
                }
                let mut raw = vec![0.0_f64; d];
                let mut dv = vec![0.0_f64; d];
                for i in 0..n {
                    let off = i * n_l_out;
                    for li in 0..n_l_out {
                        raw[off + li] = f_raw[i][li].v - mean_v[li];
                        dv[off + li] = f_raw[i][li].d - mean_d[li];
                    }
                }
                let mut agg_bar = vec![0.0_f64; d];
                let mut d_agg_bar = vec![0.0_f64; d];
                pullback_norm_jet(
                    &raw,
                    &dv,
                    w,
                    self.config.normalization,
                    &mut agg_bar,
                    &mut d_agg_bar,
                );
                let mut bar_mean_v = vec![0.0_f64; n_l_out];
                let mut bar_mean_d = vec![0.0_f64; n_l_out];
                for li in 0..n_l_out {
                    let mut a0 = Sum2::new();
                    let mut ad = Sum2::new();
                    for i in 0..n {
                        let off = i * n_l_out;
                        a0.add_prod(wt, agg_bar[off + li]);
                        ad.add_prod(wt, d_agg_bar[off + li]);
                    }
                    bar_mean_v[li] = a0.value();
                    bar_mean_d[li] = ad.value();
                }
                for i in 0..n {
                    let off = i * n_l_out;
                    for li in 0..n_l_out {
                        f_bar[i][li] = Dual::new(
                            agg_bar[off + li] - bar_mean_v[li],
                            d_agg_bar[off + li] - bar_mean_d[li],
                        );
                    }
                }
            }
        }

        // Stage 6: Reverse-over-forward through f_{i, li} -> eff_bar[i][lm]: Dual.
        let mut eff_bar = vec![vec![Dual::default(); nlm]; n];
        for i in 0..n {
            for (li, &l) in self.config.l_values.iter().enumerate() {
                if f_raw[i][li].v <= unit_roundoff()
                    || (!self.config.averaged_qbar && w_sum[i].v <= WEIGHT_SUM_TOL)
                {
                    continue;
                }
                let pref = 4.0 * PI / (2 * l + 1) as f64;
                let coeff = f_bar[i][li].scale(pref).div(f_raw[i][li]);
                for m in -(l as isize)..=(l as isize) {
                    let lm = lm_index(l, m);
                    eff_bar[i][lm] = eff_bar[i][lm].add(coeff.mul(eff[i][lm]));
                }
            }
        }

        // Stage 7: Reverse-over-forward through Lechner-Dellago averaging (when enabled).
        let mut pair_w_bar_qbar = vec![Dual::default(); n_pairs];
        let q_bar = if self.config.averaged_qbar {
            let mut qb_acc = vec![vec![DualSum2::new(); nlm]; n];
            let mut t_bar_i = vec![Dual::default(); nlm];
            for i in 0..n {
                let denom = w_sum[i].add(Dual::constant(1.0));
                for lm in 0..nlm {
                    let tb = eff_bar[i][lm].div(denom);
                    t_bar_i[lm] = tb;
                    if tb.v != 0.0 || tb.d != 0.0 {
                        qb_acc[i][lm].add_dual(tb);
                    }
                }
                for p_idx in nl.offsets[i]..nl.offsets[i + 1] {
                    let j = nl.pairs[p_idx].j;
                    let wp = pair_w[p_idx];
                    let mut wb_acc = DualSum2::new();
                    for lm in 0..nlm {
                        let tb = t_bar_i[lm];
                        if tb.v == 0.0 && tb.d == 0.0 {
                            continue;
                        }
                        qb_acc[j][lm].add_prod(wp, tb);
                        wb_acc.add_prod(tb, q[j][lm].sub(eff[i][lm]));
                    }
                    pair_w_bar_qbar[p_idx] = wb_acc.value();
                }
            }
            let mut qb = vec![vec![Dual::default(); nlm]; n];
            for i in 0..n {
                for lm in 0..nlm {
                    qb[i][lm] = qb_acc[i][lm].value();
                }
            }
            qb
        } else {
            eff_bar
        };

        // Stage 8: Reverse-over-forward through local q_{i, lm} = S_{i, lm} / W_i and scatter to out.
        let mut out_acc = vec![Sum2::new(); n_dof];
        let mut q_bar_over_w = vec![Dual::default(); nlm];
        for i in 0..n {
            let mi = atom_to_mov[i];
            let has_q = w_sum[i].v > WEIGHT_SUM_TOL;
            if has_q {
                let wi = w_sum[i];
                for lm in 0..nlm {
                    q_bar_over_w[lm] = q_bar[i][lm].div(wi);
                }
            }
            for p_idx in nl.offsets[i]..nl.offsets[i + 1] {
                if pair_y[p_idx].is_empty() {
                    continue;
                }
                let p = nl.pairs[p_idx];
                let mj = atom_to_mov[p.j];
                let wp = pair_w[p_idx];
                let py = &pair_y[p_idx];
                let pgy = &pair_grad_y[p_idx];

                let mut w_bar_acc = DualSum2::new();
                w_bar_acc.add_dual(pair_w_bar_qbar[p_idx]);
                let mut g_acc = [DualSum2::new(), DualSum2::new(), DualSum2::new()];

                if has_q {
                    for lm in 0..nlm {
                        let qbw = q_bar_over_w[lm];
                        if qbw.v == 0.0 && qbw.d == 0.0 {
                            continue;
                        }
                        w_bar_acc.add_prod(qbw, py[lm].sub(q[i][lm]));
                        let y_bar = wp.mul(qbw);
                        let gy = pgy[lm];
                        g_acc[0].add_prod(y_bar, gy[0]);
                        g_acc[1].add_prod(y_bar, gy[1]);
                        g_acc[2].add_prod(y_bar, gy[2]);
                    }
                }

                let w_bar = w_bar_acc.value();
                let gw = pair_grad_w[p_idx];
                for ax in 0..3 {
                    g_acc[ax].add_prod(w_bar, gw[ax]);
                    let force_dot = g_acc[ax].value().d;
                    if let Some(sj) = mj {
                        out_acc[3 * sj + ax].add(force_dot);
                    }
                    if let Some(si) = mi {
                        out_acc[3 * si + ax].add(-force_dot);
                    }
                }
            }
        }

        for c in 0..n_dof {
            out[c] = out_acc[c].value();
        }
        Ok(())
    }
}

/// Errington-Debenedetti tetrahedral order parameter \(q_i = 1 - \frac{3}{8}\sum_{j<k}(\cos\psi_{ijk}+\frac{1}{3})^2\)
/// computed over the 4 nearest neighbours of each atom (returns `NaN` for atoms with fewer than 4 neighbours within `cutoff`).
pub fn tetrahedral_order_parameter(
    sys: &SystemView<'_>,
    cutoff: f64,
) -> Result<Vec<f64>, DescError> {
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

    fn verify_steinhardt_second_order(
        desc: &SteinhardtDescriptor,
        pos: &[[f64; 3]],
        cell: CellSpec,
        mask: Option<&[bool]>,
        u: &[f64],
        v: &[f64],
        label: &str,
    ) {
        use rgsafemath_core::dot2;

        assert!(
            desc.supports_second_order(),
            "{label}: supports_second_order must be true"
        );
        let sys = SystemView::new(pos, None, cell, mask).unwrap();
        let d = desc.dim_for_system(&sys).unwrap();
        let n_dof = 3 * sys.n_moving();
        assert_eq!(u.len(), n_dof);
        assert_eq!(v.len(), n_dof);

        let d2_uv = desc
            .compute_directional_second_derivative(&sys, u, v)
            .unwrap();
        let d2_vu = desc
            .compute_directional_second_derivative(&sys, v, u)
            .unwrap();
        assert_eq!(d2_uv.len(), d);

        // 1. Exact bilinear symmetry D^2 Phi[u, v] == D^2 Phi[v, u].
        for r in 0..d {
            let err = (d2_uv[r] - d2_vu[r]).abs();
            assert!(
                err < 1e-13 * (1.0 + d2_uv[r].abs()),
                "{label}: bilinear symmetry mismatch at r={r}: uv={}, vu={}, err={err:e}",
                d2_uv[r],
                d2_vu[r]
            );
        }

        // 2. Exact adjoint duality <u, (D_v J)^T w> == <w, D^2 Phi[u, v]>.
        let w: Vec<f64> = (0..d)
            .map(|k| ((k as f64 + 1.0) * 0.67).sin() + 0.35 * ((k as f64) * 1.13).cos())
            .collect();
        let hwv = desc.compute_weighted_hessian_vec(&sys, &w, v).unwrap();
        assert_eq!(hwv.len(), n_dof);
        let lhs = dot2(u, &hwv);
        let rhs = dot2(&w, &d2_uv);
        let dual_err = (lhs - rhs).abs();
        assert!(
            dual_err < 1e-13 * (1.0 + lhs.abs() + rhs.abs()),
            "{label}: adjoint duality mismatch: <u, H_w v>={lhs}, <w, D^2[u,v]>={rhs}, err={dual_err:e}"
        );

        // 3. Central finite-difference check against analytic eval_with_jacobian and VJP.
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
        let sys_p = SystemView::new(&pp, None, cell, mask).unwrap();
        let sys_m = SystemView::new(&pm, None, cell, mask).unwrap();
        let (_, jp) = desc.compute_with_jacobian(&sys_p).unwrap();
        let (_, jm) = desc.compute_with_jacobian(&sys_m).unwrap();
        for r in 0..d {
            let mut fd = 0.0;
            for c in 0..n_dof {
                fd += ((jp[[r, c]] - jm[[r, c]]) / (2.0 * h)) * u[c];
            }
            let err = (d2_uv[r] - fd).abs();
            assert!(
                err < 1e-7 * (1.0 + fd.abs()),
                "{label}: D^2 Phi[u,v] FD mismatch at r={r}: analytic={}, fd={fd}, err={err:e}",
                d2_uv[r]
            );
        }

        let mut vjp_p = vec![0.0; n_dof];
        let mut vjp_m = vec![0.0; n_dof];
        desc.vjp(&sys_p, &w, &mut vjp_p).unwrap();
        desc.vjp(&sys_m, &w, &mut vjp_m).unwrap();
        for c in 0..n_dof {
            let fd = (vjp_p[c] - vjp_m[c]) / (2.0 * h);
            let err = (hwv[c] - fd).abs();
            assert!(
                err < 1e-7 * (1.0 + fd.abs()),
                "{label}: weighted_hessian_vec FD mismatch at c={c}: analytic={}, fd={fd}, err={err:e}",
                hwv[c]
            );
        }
    }

    #[test]
    fn steinhardt_second_order_ql_and_qbar_all_aggregations_and_norms() {
        let pos = [
            [0.0, 0.0, 0.0],
            [1.1, 0.1, -0.2],
            [-0.9, 0.8, 0.3],
            [0.2, -1.0, 0.7],
            [0.4, 0.5, -1.1],
        ];
        let u15 = [
            0.23, -0.37, 0.19, -0.31, 0.41, -0.13, 0.17, 0.29, -0.27, -0.15, 0.33, 0.11, 0.21,
            -0.19, 0.25,
        ];
        let v15 = [
            -0.18, 0.31, -0.14, 0.35, -0.22, 0.27, -0.29, 0.16, 0.33, 0.21, -0.25, 0.13, -0.17,
            0.28, -0.12,
        ];

        for averaged in [false, true] {
            let smoothing = if averaged {
                CutoffSmoothing::PolynomialC2 { width: 0.7 }
            } else {
                CutoffSmoothing::ShiftedCosine { width: 0.7 }
            };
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
                    let desc = SteinhardtDescriptor::new(SteinhardtConfig {
                        cutoff: 2.5,
                        smoothing,
                        l_values: vec![4, 6],
                        averaged_qbar: averaged,
                        aggregation: agg,
                        normalization: norm,
                        ..Default::default()
                    })
                    .unwrap();
                    verify_steinhardt_second_order(
                        &desc,
                        &pos,
                        CellSpec::Free,
                        None,
                        &u15,
                        &v15,
                        &format!("steinhardt(qbar={averaged},{agg:?},{norm:?})"),
                    );
                }
            }
        }
    }

    #[test]
    fn steinhardt_second_order_pbc_frozen_polar_and_edge_cases() {
        // 1. Triclinic PBC with frozen atom 2 for both local q_l and 2-hop averaged qbar_l.
        let pbc_pos = [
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
        let u9 = [0.15, -0.22, 0.19, -0.18, 0.27, -0.11, 0.12, 0.14, -0.25];
        let v9 = [-0.21, 0.13, 0.24, 0.16, -0.19, 0.22, -0.14, 0.26, 0.09];

        for averaged in [false, true] {
            let desc = SteinhardtDescriptor::new(SteinhardtConfig {
                cutoff: 3.5,
                smoothing: CutoffSmoothing::PolynomialC2 { width: 0.6 },
                l_values: vec![2, 4, 6],
                averaged_qbar: averaged,
                aggregation: Aggregation::PerAtom,
                normalization: Normalization::ContractiveL2,
                ..Default::default()
            })
            .unwrap();
            verify_steinhardt_second_order(
                &desc,
                &pbc_pos,
                cell,
                Some(&mask),
                &u9,
                &v9,
                &format!("steinhardt_pbc_frozen(qbar={averaged})"),
            );
        }

        // 2. Polar-aligned geometry (pairs strictly on +z and -z axes) -- zero polar singularity.
        let polar_pos = [
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 1.35],
            [0.0, 0.0, -1.55],
            [1.15, 0.0, 0.25],
        ];
        let u12 = [
            0.21, -0.17, 0.13, -0.14, 0.25, -0.19, 0.18, 0.12, -0.23, -0.16, 0.22, 0.11,
        ];
        let v12 = [
            -0.19, 0.16, -0.24, 0.22, -0.11, 0.17, -0.15, 0.21, 0.14, 0.13, -0.18, 0.26,
        ];
        for averaged in [false, true] {
            let desc = SteinhardtDescriptor::new(SteinhardtConfig {
                cutoff: 3.2,
                smoothing: CutoffSmoothing::ShiftedCosine { width: 0.6 },
                l_values: vec![4, 6],
                averaged_qbar: averaged,
                aggregation: Aggregation::SystemMean,
                normalization: Normalization::L2Unit,
                ..Default::default()
            })
            .unwrap();
            verify_steinhardt_second_order(
                &desc,
                &polar_pos,
                CellSpec::Free,
                None,
                &u12,
                &v12,
                &format!("steinhardt_polar(qbar={averaged})"),
            );
        }

        // 3. Edge cases: empty system, all-frozen system, and dimension mismatches.
        let desc = SteinhardtDescriptor::new(SteinhardtConfig {
            cutoff: 3.2,
            averaged_qbar: true,
            ..Default::default()
        })
        .unwrap();
        let empty_sys = SystemView::new(&[], None, CellSpec::Free, None).unwrap();
        let d_empty = desc.dim_for_system(&empty_sys).unwrap();
        assert_eq!(
            desc.compute_directional_second_derivative(&empty_sys, &[], &[])
                .unwrap(),
            vec![0.0; d_empty]
        );
        assert!(
            desc.compute_weighted_hessian_vec(&empty_sys, &vec![1.0; d_empty], &[])
                .unwrap()
                .is_empty()
        );

        let all_frozen = [false; 4];
        let frozen_sys =
            SystemView::new(&polar_pos, None, CellSpec::Free, Some(&all_frozen)).unwrap();
        let d_froz = desc.dim_for_system(&frozen_sys).unwrap();
        assert_eq!(
            desc.compute_directional_second_derivative(&frozen_sys, &[], &[])
                .unwrap(),
            vec![0.0; d_froz]
        );
        assert!(
            desc.compute_weighted_hessian_vec(&frozen_sys, &vec![1.0; d_froz], &[])
                .unwrap()
                .is_empty()
        );

        let pol_sys = SystemView::new(&polar_pos, None, CellSpec::Free, None).unwrap();
        assert!(
            desc.compute_directional_second_derivative(&pol_sys, &[0.0; 3], &v12)
                .is_err()
        );
        assert!(
            desc.compute_weighted_hessian_vec(&pol_sys, &[0.0; 1], &v12)
                .is_err()
        );
    }

    #[test]
    fn steinhardt_isolated_atom_averaged_qbar_and_ql_derivatives_are_exact() {
        // 4 bonded atoms near the origin + 1 isolated atom at (50, 50, 50) far beyond cutoff
        // so w_sum[4] == 0.0 <= WEIGHT_SUM_TOL.
        let pos = [
            [0.0, 0.0, 0.0],
            [1.1, 0.1, -0.2],
            [-0.9, 0.8, 0.3],
            [0.2, -1.0, 0.7],
            [50.0, 50.0, 50.0],
        ];
        let u15 = [
            0.18, -0.27, 0.14, -0.23, 0.31, -0.11, 0.15, 0.21, -0.19, -0.13, 0.25, 0.09, 0.37,
            -0.29, 0.41,
        ];
        let v15 = [
            -0.14, 0.22, -0.17, 0.26, -0.18, 0.21, -0.24, 0.12, 0.28, 0.19, -0.21, 0.11, -0.33,
            0.27, -0.19,
        ];
        let sys = SystemView::new(&pos, None, CellSpec::Free, None).unwrap();

        for averaged in [false, true] {
            for norm_eps in [unit_roundoff(), 0.0] {
                let desc = SteinhardtDescriptor::new(SteinhardtConfig {
                    cutoff: 2.5,
                    smoothing: CutoffSmoothing::PolynomialC2 { width: 0.7 },
                    l_values: vec![4, 6],
                    averaged_qbar: averaged,
                    norm_eps,
                    aggregation: Aggregation::PerAtom,
                    normalization: Normalization::None,
                })
                .unwrap();

                let (val, jac) = desc.compute_with_jacobian(&sys).unwrap();
                assert!(val.iter().all(|x| x.is_finite()));
                assert!(jac.iter().all(|x| x.is_finite()));

                // Isolated atom (index 4 -> features 8, 9) has exact value sqrt(norm_eps)
                // and identically zero Jacobian rows and columns.
                for r in 8..10 {
                    assert!(
                        (val[r] - norm_eps.sqrt()).abs() <= 2.0 * unit_roundoff(),
                        "isolated atom feature {r} mismatch (averaged={averaged}, norm_eps={norm_eps}): {}",
                        val[r]
                    );
                    for c in 0..15 {
                        assert_eq!(jac[[r, c]], 0.0);
                    }
                }
                for r in 0..10 {
                    for c in 12..15 {
                        assert_eq!(jac[[r, c]], 0.0);
                    }
                }

                let d2 = desc
                    .compute_directional_second_derivative(&sys, &u15, &v15)
                    .unwrap();
                assert!(d2.iter().all(|x| x.is_finite()));
                assert_eq!(d2[8], 0.0);
                assert_eq!(d2[9], 0.0);

                let w = [1.0_f64; 10];
                let hwv = desc.compute_weighted_hessian_vec(&sys, &w, &v15).unwrap();
                assert!(hwv.iter().all(|x| x.is_finite()));
                assert_eq!(hwv[12..15], [0.0, 0.0, 0.0]);

                verify_steinhardt_second_order(
                    &desc,
                    &pos,
                    CellSpec::Free,
                    None,
                    &u15,
                    &v15,
                    &format!("steinhardt_isolated(qbar={averaged},norm_eps={norm_eps:e})"),
                );
            }
        }
    }
}
