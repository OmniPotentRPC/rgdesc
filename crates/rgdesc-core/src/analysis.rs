//! Analysis & geometry-inversion primitives:
//! - Constrained weighted Tikhonov Jacobian pullback `(J^T W J + lambda I)^{-1} J^T W delta_p`
//!   (lifting `anneal/src/descriptor_space/pullback.rs`, also used by `rgsaddle` descriptor-space NEB)
//! - Active-atom SOAP deviation detector (median spectrum + Wilson-Hilferty split-MAD outlier test
//!   + Parseval norm channel, lifting `amsel/src/soap_deviation.rs`)
//! - Pooled DECAF leader clustering in descriptor space (lifting `anneal/src/decaf.rs`).
//!
//! The OAS sample count is [`oas_sample_count`]: in a free cell,
//! \(\min(n_{\mathrm{active}}, N(N-1)/2 - F(F-1)/2)\), because a rotation- and
//! translation-invariant descriptor of \(N\) atoms is a function of the
//! interatomic distances, and distances between \(F\) frozen atoms do not vary.
//! A free cell with fewer than two atoms has no distance list. A periodic cell
//! keeps the active-row count.

use crate::error::DescError;
use ndarray::{Array1, Array2, ArrayView1, ArrayView2};
use rgsafemath_core::{
    OzakiMode, Sum2, blue_norm2, cbrt_certified, dot2, ldexp_f64, mgs2_reorthogonalize,
    ozaki2_gemm, ruiz_equilibrate, unit_roundoff,
};
use serde::{Deserialize, Serialize};

/// Exact normal-distribution consistency factor `1 / Phi^{-1}(3/4)` for MAD.
const NORMAL_MAD_SCALE: f64 = 1.482_602_218_505_602;
/// Crossover at or below which the normal-equations Gram matrix \(J_Z^T W J_Z\) is
/// formed with 106-bit SIMD compensated `rgsafemath_core::dot2` instead of
/// Strassen/faer GEMM, avoiding catastrophic cancellation on stiff Jacobians.
/// Shares a single source of truth with `crate::fast_gemm::STRASSEN_CROSSOVER`.
const COMPENSATED_GRAM_MAX_K: usize = crate::fast_gemm::STRASSEN_CROSSOVER;

/// Derived machine epsilon \(2 u = \varepsilon_{\mathrm{mach}}\) from
/// `rgsafemath_core::unit_roundoff()`.
#[inline]
pub(crate) fn mach_eps() -> f64 {
    2.0 * unit_roundoff()
}

/// Derived orthogonality threshold \(\sqrt{2 u} = \sqrt{\varepsilon_{\mathrm{mach}}}\)
/// (half the binary64 significand digits) for MGS2 constraint nullspace construction
/// and Ruiz equilibration convergence.
#[inline]
pub(crate) fn constraint_eps() -> f64 {
    mach_eps().sqrt()
}

/// Closed-form Oracle Approximating Shrinkage (OAS) coefficient
/// \(\rho_{\mathrm{OAS}} \in [\varepsilon_{\mathrm{mach}}, 1]\)
/// (Chen, Wiesel, Eldar, and Hero, *IEEE Trans. Signal Process.* 58(10),
/// 5016--5029, 2010, Eq. (23)).
pub fn oas_shrinkage(tr_a: f64, tr_a2: f64, k: usize, n_samples: usize) -> f64 {
    let eps = mach_eps();
    if k <= 1 || !(tr_a.is_finite() && tr_a > eps) || !tr_a2.is_finite() {
        return 1.0;
    }
    let kf = k as f64;
    let nf = (n_samples.max(1)) as f64;
    let iso = (tr_a * tr_a) / kf;
    let excess = tr_a2 - iso;
    if !(excess.is_finite() && excess > eps * iso) {
        return 1.0;
    }
    let num = (1.0 - 2.0 / kf) * tr_a2 + tr_a * tr_a;
    let den = (nf + 1.0 - 2.0 / kf) * excess;
    if !(den.is_finite() && den > 0.0) {
        return 1.0;
    }
    (num / den).clamp(eps, 1.0)
}

/// Sample count for [`oas_shrinkage`] on a descriptor Jacobian.
///
/// The rows of \(J = \partial\Phi/\partial x\) are not independent samples. In a
/// free cell (`periodic == false`) every rotation- and translation-invariant
/// descriptor of `n_atoms` atoms is a function of the interatomic distances.
/// Distances between `n_frozen` frozen atoms do not vary, so the moving
/// coordinates can change
/// \(P_F = N(N-1)/2 - F(F-1)/2\)
/// distances: \(J = (\partial\Phi/\partial d)\,(\partial d/\partial x)\) on that
/// list. The count is \(\min(\texttt{active\_rows}, P_F)\). `n_frozen` is
/// clamped to `n_atoms`. A periodic cell has no finite distance list, and the
/// count stays `active_rows`. There is no tunable constant.
///
/// A free cell with fewer than two atoms has no interatomic distance, so
/// \(P_F = 0\). Returning that zero makes the OAS denominator
/// \(n + 1 - 2/k\) vanish at \(k = 2\). The count is then
/// \(\max(\texttt{active\_rows}, 1)\): there is no pair list to cap, and the
/// denominator stays positive for every \(k \ge 2\).
///
/// A pair descriptor has one row per varying distance, so the cap leaves it
/// unchanged.
pub fn oas_sample_count(
    active_rows: usize,
    n_atoms: usize,
    n_frozen: usize,
    periodic: bool,
) -> usize {
    if periodic {
        return active_rows;
    }
    // No pair list. A zero sample count is the OAS denominator's root at k = 2.
    if n_atoms < 2 {
        return active_rows.max(1);
    }
    let frozen = n_frozen.min(n_atoms);
    let pairs = n_atoms.saturating_mul(n_atoms - 1) / 2;
    let frozen_pairs = frozen.saturating_mul(frozen.saturating_sub(1)) / 2;
    let variable = pairs.saturating_sub(frozen_pairs);
    active_rows.min(variable)
}

/// Accumulation precision mode for weighted Gram matrices \(G = J^T W J\).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum GramPrecision {
    /// Adaptive fast path: 106-bit SIMD compensated `rgsafemath_core::dot2` for
    /// `k <= 128`, and dyadically-prescaled Strassen-Winograd / `faer` GEMM above.
    #[default]
    AdaptiveCompensated,
    /// Certified Ozaki Scheme II modular CRT matrix product (`rgsafemath_core::ozaki2_gemm`
    /// with `OzakiMode::Certified`), providing outward-rounded entrywise forward-error bounds.
    OzakiCertified,
}

/// Symmetric weighted Gram matrix \(G = J^T W J\) with optional Ozaki Scheme II
/// outward-rounded entrywise forward-error bounds.
#[derive(Debug, Clone, PartialEq)]
pub struct CertifiedWeightedGram {
    /// Symmetric row-major `k x k` weighted Gram matrix `J^T W J`.
    pub matrix: Vec<f64>,
    /// Matrix dimension `k = J.ncols()`.
    pub dim: usize,
    /// Outward-rounded entrywise absolute forward-error bounds (`k x k`, row-major)
    /// when computed via Ozaki Scheme II.
    pub abs_bound: Option<Vec<f64>>,
    /// Number of covering CRT prime moduli used (0 when not using Ozaki Scheme II).
    pub moduli: usize,
}

/// Scaled outward 2-norm accumulator for nonnegative magnitudes.
#[derive(Clone, Copy, Default)]
struct GramNorm {
    scale: f64,
    sum: f64,
}

impl GramNorm {
    fn add(&mut self, x: f64) {
        if x == 0.0 || self.scale == f64::INFINITY {
            return;
        }
        if !x.is_finite() {
            self.scale = f64::INFINITY;
            self.sum = 1.0;
            return;
        }
        if x > self.scale {
            let q = if self.scale == 0.0 {
                0.0
            } else {
                rgsafemath_core::outward::div_up(self.scale, x)
            };
            self.sum = rgsafemath_core::outward::add_up(
                1.0,
                rgsafemath_core::outward::mul_up(self.sum, rgsafemath_core::outward::mul_up(q, q)),
            );
            self.scale = x;
        } else {
            let q = rgsafemath_core::outward::div_up(x, self.scale);
            self.sum =
                rgsafemath_core::outward::add_up(self.sum, rgsafemath_core::outward::mul_up(q, q));
        }
    }

    fn bound(self) -> f64 {
        if self.scale == 0.0 || !self.scale.is_finite() {
            self.scale
        } else {
            rgsafemath_core::outward::mul_up(
                self.scale,
                rgsafemath_core::outward::sqrt_up(self.sum),
            )
        }
    }
}

/// Outward upper bound on `|a * b - p|` via correctly rounded FMA plus one ULP
/// step to enclose any subnormal residual tail.
#[inline]
fn gram_residual(a: f64, b: f64, p: f64) -> f64 {
    if ((a == 0.0 || b == 0.0) && p == 0.0) || (a == 1.0 && b == p) || (b == 1.0 && a == p) {
        0.0
    } else {
        let d = a.mul_add(b, -p).abs();
        if d.is_nan() {
            f64::INFINITY
        } else {
            d.next_up()
        }
    }
}

/// Compute the symmetric weighted Gram matrix \(G = J^T W J\) using Ozaki Scheme II
/// certified modular arithmetic (`rgsafemath_core::ozaki2_gemm` with `OzakiMode::Certified`).
pub fn certified_weighted_gram(
    j: ArrayView2<'_, f64>,
    weights: ArrayView1<'_, f64>,
) -> Result<CertifiedWeightedGram, DescError> {
    let (d, _) = j.dim();
    if weights.len() != d {
        return Err(DescError::DimensionMismatch {
            expected: d,
            got: weights.len(),
        });
    }
    if j.iter().any(|x| !x.is_finite()) || weights.iter().any(|&w| !w.is_finite() || w <= 0.0) {
        return Err(DescError::InvalidConfig(
            "non-finite Jacobian or non-positive weight in certified_weighted_gram".into(),
        ));
    }
    certified_weighted_gram_nonneg(j, weights)
}

/// Internal Ozaki Scheme II certified weighted Gram accepting finite non-negative weights
/// (`w >= 0.0`), shared by [`certified_weighted_gram`] and [`assemble_raw_weighted_gram`].
pub(crate) fn certified_weighted_gram_nonneg(
    j: ArrayView2<'_, f64>,
    weights: ArrayView1<'_, f64>,
) -> Result<CertifiedWeightedGram, DescError> {
    let (d, k) = j.dim();
    if weights.len() != d {
        return Err(DescError::DimensionMismatch {
            expected: d,
            got: weights.len(),
        });
    }
    if j.iter().any(|x| !x.is_finite()) || weights.iter().any(|&w| !w.is_finite() || w < 0.0) {
        return Err(DescError::InvalidConfig(
            "non-finite Jacobian or negative weight in certified_weighted_gram".into(),
        ));
    }
    if k == 0 {
        return Ok(CertifiedWeightedGram {
            matrix: Vec::new(),
            dim: 0,
            abs_bound: Some(Vec::new()),
            moduli: 0,
        });
    }
    let mut sqrt_w = vec![0.0_f64; d];
    for r in 0..d {
        sqrt_w[r] = weights[r].sqrt();
    }
    let mut a = vec![0.0_f64; k * d];
    let mut b = vec![0.0_f64; d * k];
    let mut pn = vec![GramNorm::default(); k];
    let mut en = vec![GramNorm::default(); k];
    let mut tn = vec![GramNorm::default(); k];
    for r in 0..d {
        let sw = sqrt_w[r];
        let dr = gram_residual(sw, sw, weights[r]);
        let t = if dr == 0.0 {
            0.0
        } else {
            rgsafemath_core::outward::sqrt_up(dr)
        };
        let b_row = &mut b[r * k..(r + 1) * k];
        for col in 0..k {
            let v = sw * j[[r, col]];
            if !v.is_finite() {
                return Err(DescError::InvalidConfig(
                    "weighted Gram packing overflow".into(),
                ));
            }
            pn[col].add(v.abs());
            en[col].add(gram_residual(sw, j[[r, col]], v));
            tn[col].add(rgsafemath_core::outward::mul_up(t, j[[r, col]].abs()));
            a[col * d + r] = v;
            b_row[col] = v;
        }
    }
    let res = ozaki2_gemm(&a, &b, k, d, k, OzakiMode::Certified);
    let mut matrix = res.value;
    let mut abs_bound = res.abs_bound;
    let pn: Vec<f64> = pn.into_iter().map(GramNorm::bound).collect();
    let en: Vec<f64> = en.into_iter().map(GramNorm::bound).collect();
    let tn: Vec<f64> = tn.into_iter().map(GramNorm::bound).collect();
    for i in 0..k {
        for col in i..k {
            let idx = i * k + col;
            let rev = col * k + i;
            if !matrix[idx].is_finite() {
                return Err(DescError::InvalidConfig(
                    "non-finite weighted Gram result".into(),
                ));
            }
            if i == col {
                matrix[idx] = matrix[idx].max(0.0);
            }
            matrix[rev] = matrix[idx];
            if let Some(ref mut bnd) = abs_bound {
                let ep = rgsafemath_core::outward::add_up(
                    rgsafemath_core::outward::mul_up(pn[i], en[col]),
                    rgsafemath_core::outward::mul_up(en[i], pn[col]),
                );
                let ee = rgsafemath_core::outward::add_up(
                    rgsafemath_core::outward::mul_up(en[i], en[col]),
                    rgsafemath_core::outward::mul_up(tn[i], tn[col]),
                );
                bnd[idx] = rgsafemath_core::outward::add_up(
                    bnd[idx],
                    rgsafemath_core::outward::add_up(ep, ee),
                );
                bnd[rev] = bnd[idx];
            }
        }
    }
    Ok(CertifiedWeightedGram {
        matrix,
        dim: k,
        abs_bound,
        moduli: res.moduli,
    })
}

/// Numerical parameters for one constrained regularized pullback.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct PullbackConfig {
    /// Tikhonov damping parameter \(\lambda \ge 0\).
    /// Setting `damping == 0.0` selects parameter-free closed-form Oracle
    /// Approximating Shrinkage (OAS; Chen et al., 2010, Eq. 23) over the
    /// constrained subspace \(Z\).
    pub damping: f64,
    /// Largest accepted dimensionless step norm `||dx|| / length_scale`.
    pub trust_radius: f64,
    /// Canonical length scale (e.g. `1.0` Angstrom).
    pub length_scale: f64,
}

impl PullbackConfig {
    /// Construct a parameter-free OAS-regularized pullback configuration.
    pub fn oas(trust_radius: f64, length_scale: f64) -> Self {
        Self {
            damping: 0.0,
            trust_radius,
            length_scale,
        }
    }
}

impl Default for PullbackConfig {
    fn default() -> Self {
        Self {
            damping: 1e-2,
            trust_radius: 0.05,
            length_scale: 1.0,
        }
    }
}

/// Linear Cartesian modes excluded from a pullback.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PullbackConstraints {
    /// Coordinate-level frozen mask; true coordinates remain exactly zero.
    pub frozen_coordinates: Vec<bool>,
    /// Per-atom rigid-group labels (optional; empty means no rigid groups).
    pub rigid_group_labels: Vec<u32>,
    /// Remove the three global translational modes.
    pub remove_translation: bool,
}

impl PullbackConstraints {
    pub fn unconstrained(n_dof: usize) -> Self {
        Self {
            frozen_coordinates: vec![false; n_dof],
            rigid_group_labels: Vec::new(),
            remove_translation: false,
        }
    }
}

/// Output of `regularized_pullback`.
#[derive(Debug, Clone, PartialEq)]
pub struct PullbackResult {
    pub step: Array1<f64>,
    pub requested_weighted_norm: f64,
    pub realized_weighted_residual: f64,
    pub clipped: bool,
}

/// Pre-assembled reduced Jacobian, regularized weighted Gram matrix, and OAS diagnostics
/// shared between [`regularized_pullback`] and [`crate::geometry::PullbackMetric`].
pub(crate) struct AssembledPullbackGram {
    /// Reduced horizontal Jacobian \(J_Z = J Z\) of shape `[d, k]`.
    pub jz: Array2<f64>,
    /// Regularized symmetric row-major `k x k` metric \(G_\lambda\): either
    /// \(J_Z^T W J_Z + \lambda I_k\) for \(\lambda > 0\) or the smooth convex OAS
    /// estimator \((1 - \rho) J_Z^T W J_Z + \rho \bar{\mu} I_k\) for \(\lambda = 0\).
    pub gram_lambda: Vec<f64>,
    /// Optional normal-equations RHS \(J_Z^T W \Delta p\) (length `k`).
    pub rhs: Option<Vec<f64>>,
    /// Unregularized Gram trace \(\operatorname{tr}(J_Z^T W J_Z)\).
    pub trace_gram: f64,
    /// Mean diagonal \(\operatorname{tr}(J_Z^T W J_Z) / k\) (`0.0` when `k == 0`).
    pub mean_diag: f64,
    /// Effective diagonal regularization (\(\lambda\) for fixed damping, or
    /// \(\max(\rho \bar{\mu}, \varepsilon)\) under OAS zero-damping).
    pub eff_damping: f64,
    /// Closed-form OAS shrinkage coefficient when `damping == 0.0`, or `None` for fixed damping.
    pub oas_rho: Option<f64>,
    /// Optional Ozaki Scheme II outward-rounded entrywise error bounds (`k x k`, row-major).
    pub gram_abs_bound: Option<Vec<f64>>,
}

/// Build an orthonormal basis \(Z \in \mathbb{R}^{n_{\mathrm{dof}} \times k}\) for the
/// horizontal subspace orthogonal to all active constraints (frozen coordinates,
/// global translation removal, and linearized rigid-group bond constraints).
///
/// Uses two-pass Modified Gram-Schmidt (MGS2 / Kahan-Parlett reorthogonalization) with
/// 106-bit compensated `dot2`, overflow-safe `blue_norm2`, and a final full-basis
/// `rgsafemath_core::mgs2_reorthogonalize` polish pass so `||Z^T Z - I||_F = O(u)`
/// and `||Q_forb^T Z||_F = O(u)` even on large constrained systems.
pub(crate) fn build_nullspace_basis(
    n_dof: usize,
    reference_coordinates: Option<ArrayView1<'_, f64>>,
    constraints: &PullbackConstraints,
) -> Result<Vec<Vec<f64>>, DescError> {
    if constraints.frozen_coordinates.len() != n_dof {
        return Err(DescError::DimensionMismatch {
            expected: n_dof,
            got: constraints.frozen_coordinates.len(),
        });
    }

    let eps = constraint_eps();
    let mut forbidden_rows: Vec<Vec<f64>> = Vec::new();
    for (c, &frozen) in constraints.frozen_coordinates.iter().enumerate() {
        if frozen {
            let mut e = vec![0.0_f64; n_dof];
            e[c] = 1.0;
            forbidden_rows.push(e);
        }
    }
    if constraints.remove_translation {
        if !n_dof.is_multiple_of(3) {
            return Err(DescError::InvalidGeometry(
                "remove_translation requires n_dof to be a multiple of 3".into(),
            ));
        }
        let n_atoms = n_dof / 3;
        for ax in 0..3 {
            let mut t = vec![0.0_f64; n_dof];
            for a in 0..n_atoms {
                t[3 * a + ax] = 1.0;
            }
            forbidden_rows.push(t);
        }
    }
    if !constraints.rigid_group_labels.is_empty() {
        if !n_dof.is_multiple_of(3) || constraints.rigid_group_labels.len() != n_dof / 3 {
            return Err(DescError::DimensionMismatch {
                expected: n_dof / 3,
                got: constraints.rigid_group_labels.len(),
            });
        }
        let ref_x = reference_coordinates.ok_or_else(|| {
            DescError::InvalidConfig("rigid_group_labels requires reference_coordinates".into())
        })?;
        if ref_x.len() != n_dof {
            return Err(DescError::DimensionMismatch {
                expected: n_dof,
                got: ref_x.len(),
            });
        }
        if ref_x.iter().any(|x| !x.is_finite()) {
            return Err(DescError::InvalidConfig(
                "non-finite reference_coordinates in constraint builder".into(),
            ));
        }
        let n_atoms = n_dof / 3;
        for i in 0..n_atoms {
            for j in (i + 1)..n_atoms {
                if constraints.rigid_group_labels[i] == constraints.rigid_group_labels[j] {
                    let dx = [
                        ref_x[3 * j] - ref_x[3 * i],
                        ref_x[3 * j + 1] - ref_x[3 * i + 1],
                        ref_x[3 * j + 2] - ref_x[3 * i + 2],
                    ];
                    let norm = blue_norm2(&dx);
                    if !(norm.is_finite() && norm >= eps) {
                        return Err(DescError::InvalidGeometry(format!(
                            "coincident atoms {i} and {j} in same rigid group"
                        )));
                    }
                    let inv_norm = 1.0 / norm;
                    let mut row = vec![0.0_f64; n_dof];
                    for ax in 0..3 {
                        row[3 * j + ax] = dx[ax] * inv_norm;
                        row[3 * i + ax] = -dx[ax] * inv_norm;
                    }
                    forbidden_rows.push(row);
                }
            }
        }
    }

    // Fast exact canonical basis when no constraints are active.
    if forbidden_rows.is_empty() {
        let mut z_basis = Vec::with_capacity(n_dof);
        for c in 0..n_dof {
            let mut e = vec![0.0_f64; n_dof];
            e[c] = 1.0;
            z_basis.push(e);
        }
        return Ok(z_basis);
    }

    // Two-pass MGS2 (Kahan-Parlett / DGKS) orthonormalization of forbidden subspace Q_forb.
    let mut q_forb: Vec<Vec<f64>> = Vec::new();
    for mut v in forbidden_rows {
        let nrm0 = blue_norm2(&v);
        if !(nrm0.is_finite() && nrm0 > 0.0) {
            continue;
        }
        for _pass in 0..2 {
            for q in &q_forb {
                let dot = dot2(&v, q);
                if dot != 0.0 {
                    for (vi, &qi) in v.iter_mut().zip(q.iter()) {
                        *vi -= dot * qi;
                    }
                }
            }
        }
        let nrm = blue_norm2(&v);
        if nrm > eps * nrm0 {
            let inv = 1.0 / nrm;
            for vi in &mut v {
                *vi *= inv;
            }
            q_forb.push(v);
        }
    }

    // Two-pass MGS2 completion to horizontal nullspace basis Z (n_dof x k).
    let mut z_basis: Vec<Vec<f64>> = Vec::new();
    for c in 0..n_dof {
        if constraints.frozen_coordinates[c] {
            continue;
        }
        let mut e = vec![0.0_f64; n_dof];
        e[c] = 1.0;
        for _pass in 0..2 {
            for q in &q_forb {
                let dot = dot2(&e, q);
                if dot != 0.0 {
                    for (ei, &qi) in e.iter_mut().zip(q.iter()) {
                        *ei -= dot * qi;
                    }
                }
            }
            for z in &z_basis {
                let dot = dot2(&e, z);
                if dot != 0.0 {
                    for (ei, &zi) in e.iter_mut().zip(z.iter()) {
                        *ei -= dot * zi;
                    }
                }
            }
        }
        let nrm = blue_norm2(&e);
        if nrm > eps {
            let inv = 1.0 / nrm;
            for ei in &mut e {
                *ei *= inv;
            }
            z_basis.push(e);
        }
    }

    // Final full-basis DGKS polish via rgsafemath_core::mgs2_reorthogonalize on [Q_forb | Z].
    let n_forb = q_forb.len();
    let k = z_basis.len();
    if k > 0 && n_dof > 0 {
        let total = n_forb + k;
        let mut col_major = Vec::with_capacity(n_dof * total);
        for q in &q_forb {
            col_major.extend_from_slice(q);
        }
        for z in &z_basis {
            col_major.extend_from_slice(z);
        }
        let rank = mgs2_reorthogonalize(&mut col_major, n_dof, total);
        if rank != total {
            return Err(DescError::LinearAlgebra(format!(
                "MGS2 constraint nullspace polish rank drop: expected {total}, got {rank}"
            )));
        }
        for j in 0..k {
            let col = &col_major[(n_forb + j) * n_dof..(n_forb + j + 1) * n_dof];
            z_basis[j].copy_from_slice(col);
            for (m, &frozen) in constraints.frozen_coordinates.iter().enumerate() {
                if frozen {
                    z_basis[j][m] = 0.0;
                }
            }
        }
    }

    Ok(z_basis)
}

/// Pre-assembled unregularized reduced Jacobian \(J_Z = J Z\) and raw weighted Gram
/// matrix \(A = J_Z^T W J_Z\) before diagonal damping or unit-trace shrinkage is applied.
pub(crate) struct RawPullbackGram {
    /// Reduced horizontal Jacobian \(J_Z = J Z\) of shape `[d, k]`.
    pub jz: Array2<f64>,
    /// Unregularized symmetric row-major `k x k` Gram matrix \(A = J_Z^T W J_Z\).
    pub gram_raw: Vec<f64>,
    /// Optional normal-equations RHS \(J_Z^T W \Delta p\) (length `k`).
    pub rhs: Option<Vec<f64>>,
    /// Unregularized Gram trace \(\operatorname{tr}(J_Z^T W J_Z)\).
    pub trace_gram: f64,
    /// Unregularized squared Frobenius trace \(\operatorname{tr}((J_Z^T W J_Z)^2)\).
    pub trace_gram_sq: f64,
    /// Mean diagonal \(\operatorname{tr}(J_Z^T W J_Z) / k\) (`0.0` when `k == 0`).
    pub mean_diag: f64,
    /// Optional Ozaki Scheme II outward-rounded entrywise error bounds (`k x k`, row-major).
    pub gram_abs_bound: Option<Vec<f64>>,
}

/// Count descriptor rows whose weighted squared norm exceeds \(\varepsilon_{\mathrm{mach}} \bar{\mu}\).
pub(crate) fn count_active_weighted_rows(
    jz: ArrayView2<'_, f64>,
    weights: ArrayView1<'_, f64>,
    mean_diag: f64,
) -> usize {
    let (d, k) = jz.dim();
    let eps = mach_eps();
    let row_thresh = if mean_diag > 0.0 {
        eps * mean_diag
    } else {
        eps * eps
    };
    let mut active_rows = 0usize;
    for r in 0..d {
        let mut rn2 = Sum2::new();
        let wr = weights[r];
        for col in 0..k {
            let v = jz[[r, col]];
            rn2.add_prod(wr * v, v);
        }
        if rn2.value() > row_thresh {
            active_rows += 1;
        }
    }
    active_rows
}

/// Assemble reduced horizontal Jacobian \(J_Z = J Z\), unregularized symmetric weighted Gram
/// \(A = J_Z^T W J_Z\), exact traces \(\operatorname{tr}(A)\) and \(\operatorname{tr}(A^2)\),
/// and optional normal-equations RHS \(J_Z^T W \Delta p\).
pub(crate) fn assemble_raw_weighted_gram(
    jacobian: ArrayView2<'_, f64>,
    weights: ArrayView1<'_, f64>,
    z_basis: &[Vec<f64>],
    desired: Option<ArrayView1<'_, f64>>,
    precision: GramPrecision,
) -> Result<RawPullbackGram, DescError> {
    let d = jacobian.nrows();
    let n_dof = jacobian.ncols();
    let k = z_basis.len();

    if k == 0 {
        return Ok(RawPullbackGram {
            jz: Array2::zeros((d, 0)),
            gram_raw: Vec::new(),
            rhs: desired.map(|_| Vec::new()),
            trace_gram: 0.0,
            trace_gram_sq: 0.0,
            mean_diag: 0.0,
            gram_abs_bound: matches!(precision, GramPrecision::OzakiCertified).then(Vec::new),
        });
    }

    // Reduced Jacobian J_Z = J * Z (d x k) via compensated dot2 / Sum2.
    let mut jz = Array2::<f64>::zeros((d, k));
    for r in 0..d {
        let j_row = jacobian.row(r);
        if let Some(j_slice) = j_row.as_slice() {
            for col in 0..k {
                jz[[r, col]] = dot2(j_slice, &z_basis[col]);
            }
        } else {
            for col in 0..k {
                let mut acc = Sum2::new();
                let zb = &z_basis[col];
                for m in 0..n_dof {
                    acc.add_prod(jacobian[[r, m]], zb[m]);
                }
                jz[[r, col]] = acc.value();
            }
        }
    }

    let mut a_mat: Vec<f64>;
    let mut rhs = desired.map(|_| vec![0.0_f64; k]);
    let mut tr_a_acc = Sum2::new();
    let mut tr_a2_acc = Sum2::new();
    let mut gram_abs_bound = None;

    match precision {
        GramPrecision::OzakiCertified => {
            let cert = certified_weighted_gram_nonneg(jz.view(), weights)?;
            a_mat = cert.matrix;
            gram_abs_bound = cert.abs_bound;
            for i in 0..k {
                let diag = a_mat[i * k + i].max(0.0);
                a_mat[i * k + i] = diag;
                tr_a_acc.add(diag);
                tr_a2_acc.add_prod(diag, diag);
                for j in (i + 1)..k {
                    let g = a_mat[i * k + j];
                    tr_a2_acc.add_prod(2.0 * g, g);
                }
            }
            if let (Some(des), Some(rhs_vec)) = (desired, rhs.as_mut()) {
                let mut rhs_acc = vec![Sum2::new(); k];
                for r in 0..d {
                    let w_dp = weights[r] * des[r];
                    for i in 0..k {
                        rhs_acc[i].add_prod(jz[[r, i]], w_dp);
                    }
                }
                for i in 0..k {
                    rhs_vec[i] = rhs_acc[i].value();
                }
            }
        }
        GramPrecision::AdaptiveCompensated if k <= COMPENSATED_GRAM_MAX_K => {
            a_mat = vec![0.0_f64; k * k];
            let mut wj_cols = vec![0.0_f64; k * d];
            let mut sqrt_w = vec![0.0_f64; d];
            let mut w_dp_sqrt = desired.map(|_| vec![0.0_f64; d]);
            for r in 0..d {
                let sw = weights[r].sqrt();
                sqrt_w[r] = sw;
                if let (Some(des), Some(buf)) = (desired, w_dp_sqrt.as_mut()) {
                    buf[r] = sw * des[r];
                }
            }
            for col in 0..k {
                let dst = &mut wj_cols[col * d..(col + 1) * d];
                for r in 0..d {
                    dst[r] = sqrt_w[r] * jz[[r, col]];
                }
            }
            for i in 0..k {
                let ci = &wj_cols[i * d..(i + 1) * d];
                let diag = dot2(ci, ci).max(0.0);
                tr_a_acc.add(diag);
                tr_a2_acc.add_prod(diag, diag);
                a_mat[i * k + i] = diag;
                if let (Some(buf), Some(rhs_vec)) = (w_dp_sqrt.as_deref(), rhs.as_mut()) {
                    rhs_vec[i] = dot2(ci, buf);
                }
                for j in (i + 1)..k {
                    let cj = &wj_cols[j * d..(j + 1) * d];
                    let g = dot2(ci, cj);
                    tr_a2_acc.add_prod(2.0 * g, g);
                    a_mat[i * k + j] = g;
                    a_mat[j * k + i] = g;
                }
            }
        }
        GramPrecision::AdaptiveCompensated => {
            a_mat = vec![0.0_f64; k * k];
            // Above crossover, use calibrated Strassen-Winograd / faer SIMD fast GEMM.
            let gram = crate::fast_gemm::weighted_gram(
                jz.view(),
                weights,
                crate::fast_gemm::MatmulBackend::default(),
            )?;
            for i in 0..k {
                let diag = gram[[i, i]].max(0.0);
                tr_a_acc.add(diag);
                tr_a2_acc.add_prod(diag, diag);
                a_mat[i * k + i] = diag;
                for j in (i + 1)..k {
                    let g = 0.5 * (gram[[i, j]] + gram[[j, i]]);
                    tr_a2_acc.add_prod(2.0 * g, g);
                    a_mat[i * k + j] = g;
                    a_mat[j * k + i] = g;
                }
            }
            if let (Some(des), Some(rhs_vec)) = (desired, rhs.as_mut()) {
                let mut rhs_acc = vec![Sum2::new(); k];
                for r in 0..d {
                    let w_dp = weights[r] * des[r];
                    for i in 0..k {
                        rhs_acc[i].add_prod(jz[[r, i]], w_dp);
                    }
                }
                for i in 0..k {
                    rhs_vec[i] = rhs_acc[i].value();
                }
            }
        }
    }

    let tr_a = tr_a_acc.value().max(0.0);
    let tr_a2 = tr_a2_acc.value().max(0.0);
    let mean_diag = tr_a / (k as f64);

    Ok(RawPullbackGram {
        jz,
        gram_raw: a_mat,
        rhs,
        trace_gram: tr_a,
        trace_gram_sq: tr_a2,
        mean_diag,
        gram_abs_bound,
    })
}

/// Assemble reduced horizontal Jacobian \(J_Z = J Z\), weighted Gram matrix
/// \(G_\lambda\) (either Tikhonov \(J_Z^T W J_Z + \lambda I_k\) for \(\lambda > 0\)
/// or the smooth convex OAS estimator \((1 - \rho) J_Z^T W J_Z + \rho \bar{\mu} I_k\)
/// for \(\lambda = 0\)), optional RHS \(J_Z^T W \Delta p\), and closed-form OAS
/// shrinkage intensity when `damping == 0.0`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn assemble_weighted_gram_and_oas(
    jacobian: ArrayView2<'_, f64>,
    weights: ArrayView1<'_, f64>,
    z_basis: &[Vec<f64>],
    desired: Option<ArrayView1<'_, f64>>,
    damping: f64,
    precision: GramPrecision,
    n_atoms: usize,
    n_frozen: usize,
    periodic: bool,
) -> Result<AssembledPullbackGram, DescError> {
    let k = z_basis.len();
    let eps = mach_eps();
    let mut raw = assemble_raw_weighted_gram(jacobian, weights, z_basis, desired, precision)?;

    if k == 0 {
        return Ok(AssembledPullbackGram {
            jz: raw.jz,
            gram_lambda: raw.gram_raw,
            rhs: raw.rhs,
            trace_gram: 0.0,
            mean_diag: 0.0,
            eff_damping: if damping == 0.0 { eps } else { damping },
            oas_rho: (damping == 0.0).then_some(1.0),
            gram_abs_bound: raw.gram_abs_bound,
        });
    }

    let (eff_damping, oas_rho) = if damping == 0.0 {
        let active_rows = count_active_weighted_rows(raw.jz.view(), weights, raw.mean_diag);
        let n_samples = oas_sample_count(active_rows, n_atoms, n_frozen, periodic);
        let rho = oas_shrinkage(raw.trace_gram, raw.trace_gram_sq, k, n_samples);
        // Smooth convex OAS estimator: Sigma = (1 - rho) * A + rho * mu * I.
        // Continuous through rho -> 1- where Sigma -> mu * I with zero cliff.
        let mu = raw.mean_diag.max(eps);
        let one_m = (1.0 - rho).max(0.0);
        for g in &mut raw.gram_raw {
            *g *= one_m;
        }
        if let Some(bounds) = raw.gram_abs_bound.as_mut() {
            for b in bounds {
                *b *= one_m;
            }
        }
        let diag_floor = (rho * mu).max(eps);
        for i in 0..k {
            raw.gram_raw[i * k + i] += diag_floor;
        }
        (diag_floor, Some(rho))
    } else {
        for i in 0..k {
            raw.gram_raw[i * k + i] += damping;
        }
        (damping, None)
    };

    Ok(AssembledPullbackGram {
        jz: raw.jz,
        gram_lambda: raw.gram_raw,
        rhs: raw.rhs,
        trace_gram: raw.trace_gram,
        mean_diag: raw.mean_diag,
        eff_damping,
        oas_rho,
        gram_abs_bound: raw.gram_abs_bound,
    })
}

/// Symmetrize `a_row_major` and apply two-sided Ruiz `l_inf` diagonal equilibration
/// (`rgsafemath_core::ruiz_equilibrate`), returning `(A_eq, d_scale)` such that
/// `A_eq = diag(d_scale) * A_sym * diag(d_scale)` preserves SPD inertia identically.
fn ruiz_equilibrate_symmetric(
    n: usize,
    a_row_major: &[f64],
) -> Result<(Vec<f64>, Vec<f64>), DescError> {
    let mut a_eq = a_row_major.to_vec();
    for i in 0..n {
        for j in (i + 1)..n {
            let s = 0.5 * (a_eq[i * n + j] + a_eq[j * n + i]);
            a_eq[i * n + j] = s;
            a_eq[j * n + i] = s;
        }
    }
    let max_iters = f64::MANTISSA_DIGITS as usize;
    let tol = constraint_eps();
    let (dr, dc) = ruiz_equilibrate(&mut a_eq, n, n, max_iters, tol);
    if dr.len() != dc.len()
        || dr
            .iter()
            .zip(dc.iter())
            .any(|(r, c)| r != c || !(r.is_finite() && *r > 0.0))
    {
        return Err(DescError::LinearAlgebra(
            "Ruiz equilibration produced non-symmetric, non-positive, or non-finite scaling".into(),
        ));
    }
    // Enforce exact bit-level symmetry after scaling.
    for i in 0..n {
        for j in (i + 1)..n {
            let s = 0.5 * (a_eq[i * n + j] + a_eq[j * n + i]);
            a_eq[i * n + j] = s;
            a_eq[j * n + i] = s;
        }
    }
    Ok((a_eq, dr))
}

/// Exact dyadic (power-of-two) diagonal-jitter schedule for numerical loss of SPD
/// when `||J^T W J|| >> eff_damping`. Uses exact `ldexp_f64` shifts (zero mantissa
/// rounding, zero decimal magic constants).
fn dyadic_jitter_schedule(mean_diag: f64, eff_damping: f64) -> Vec<f64> {
    let base_bump = (mean_diag * constraint_eps())
        .max(eff_damping)
        .max(mach_eps());
    let n_steps = (f64::MANTISSA_DIGITS as i32) / 2;
    let mut bumps = Vec::with_capacity(n_steps as usize);
    for step in 0..n_steps {
        let bump = ldexp_f64(base_bump, 4 * step);
        if !bump.is_finite() {
            break;
        }
        bumps.push(bump);
    }
    bumps
}

/// Compensated (`Sum2`) lower-triangular Cholesky factorization `A = L L^T`.
fn cholesky_factor_compensated(n: usize, a_row_major: &[f64]) -> Result<Vec<f64>, DescError> {
    let mut l = vec![0.0_f64; n * n];
    for i in 0..n {
        let li = i * n;
        for j in 0..=i {
            let lj = j * n;
            let mut acc = Sum2::from_value(a_row_major[li + j]);
            for p in 0..j {
                acc.add_prod(-l[li + p], l[lj + p]);
            }
            let sum = acc.value();
            if i == j {
                if !(sum.is_finite() && sum > 0.0) {
                    return Err(DescError::LinearAlgebra(
                        "SPD Cholesky factorization failed".into(),
                    ));
                }
                l[li + j] = sum.sqrt();
            } else {
                l[li + j] = sum / l[lj + j];
            }
        }
    }
    Ok(l)
}

/// Compensated (`Sum2`) forward and backward triangular solve for `(L L^T) x = rhs`.
fn cholesky_solve_from_factor(n: usize, l: &[f64], rhs: &[f64]) -> Vec<f64> {
    let mut y = vec![0.0_f64; n];
    for i in 0..n {
        let li = i * n;
        let mut acc = Sum2::from_value(rhs[i]);
        for j in 0..i {
            acc.add_prod(-l[li + j], y[j]);
        }
        y[i] = acc.value() / l[li + i];
    }
    let mut x = vec![0.0_f64; n];
    for i in (0..n).rev() {
        let mut acc = Sum2::from_value(y[i]);
        for j in (i + 1)..n {
            acc.add_prod(-l[j * n + i], x[j]);
        }
        x[i] = acc.value() / l[i * n + i];
    }
    x
}

/// Direct Cholesky solve without equilibration (`faer` when enabled, compensated fallback otherwise).
fn cholesky_solve_raw(n: usize, a_row_major: &[f64], rhs: &[f64]) -> Result<Vec<f64>, DescError> {
    #[cfg(feature = "faer")]
    {
        use faer::linalg::solvers::Solve;
        use faer::{Mat, Side};
        let a = Mat::from_fn(n, n, |i, j| a_row_major[i * n + j]);
        let b = Mat::from_fn(n, 1, |i, _| rhs[i]);
        let chol = a
            .llt(Side::Lower)
            .map_err(|_| DescError::LinearAlgebra("SPD Cholesky factorization failed".into()))?;
        let x = chol.solve(&b);
        Ok((0..n).map(|i| x[(i, 0)]).collect())
    }
    #[cfg(not(feature = "faer"))]
    {
        let l = cholesky_factor_compensated(n, a_row_major)?;
        Ok(cholesky_solve_from_factor(n, &l, rhs))
    }
}

/// Pre-factored symmetric positive-definite linear operator `A = D^{-1} (L L^T) D^{-1}`
/// supporting `O(n^2)` repeated solves with optional Ruiz diagonal equilibration.
#[derive(Debug, Clone)]
pub(crate) struct SpdFactor {
    n: usize,
    l_lower: Vec<f64>,
    ruiz_scale: Option<Vec<f64>>,
}

impl SpdFactor {
    /// Factor an `n x n` SPD matrix via compensated Cholesky, falling back to symmetric
    /// Ruiz equilibration (`rgsafemath_core::ruiz_equilibrate`) before declaring failure.
    pub(crate) fn factor(n: usize, a_row_major: &[f64]) -> Result<Self, DescError> {
        if a_row_major.len() != n * n {
            return Err(DescError::DimensionMismatch {
                expected: n * n,
                got: a_row_major.len(),
            });
        }
        if n == 0 {
            return Ok(Self {
                n: 0,
                l_lower: Vec::new(),
                ruiz_scale: None,
            });
        }
        if let Ok(l_lower) = cholesky_factor_compensated(n, a_row_major) {
            return Ok(Self {
                n,
                l_lower,
                ruiz_scale: None,
            });
        }
        let (a_eq, d_scale) = ruiz_equilibrate_symmetric(n, a_row_major)?;
        let l_lower = cholesky_factor_compensated(n, &a_eq)?;
        Ok(Self {
            n,
            l_lower,
            ruiz_scale: Some(d_scale),
        })
    }

    /// Factor `A`, trying raw Cholesky -> Ruiz-equilibrated Cholesky -> dyadic diagonal shifts.
    /// Returns `(factor, added_diagonal_bump)` so callers can keep `eff_damping` exact.
    pub(crate) fn factor_with_fallback(
        n: usize,
        a_row_major: &[f64],
        mean_diag: f64,
        eff_damping: f64,
    ) -> Result<(Self, f64), DescError> {
        if let Ok(fac) = Self::factor(n, a_row_major) {
            return Ok((fac, 0.0));
        }
        for bump in dyadic_jitter_schedule(mean_diag, eff_damping) {
            let mut retry = a_row_major.to_vec();
            for i in 0..n {
                retry[i * n + i] += bump;
            }
            if let Ok(fac) = Self::factor(n, &retry) {
                return Ok((fac, bump));
            }
        }
        Err(DescError::LinearAlgebra(
            "SPD Cholesky factorization failed even after Ruiz equilibration and dyadic regularization"
                .into(),
        ))
    }

    /// Solve `A x = rhs` in `O(n^2)` using the pre-computed Cholesky factor.
    pub(crate) fn solve(&self, rhs: &[f64]) -> Result<Vec<f64>, DescError> {
        if rhs.len() != self.n {
            return Err(DescError::DimensionMismatch {
                expected: self.n,
                got: rhs.len(),
            });
        }
        if self.n == 0 {
            return Ok(Vec::new());
        }
        match &self.ruiz_scale {
            None => Ok(cholesky_solve_from_factor(self.n, &self.l_lower, rhs)),
            Some(d) => {
                let rhs_eq: Vec<f64> = (0..self.n).map(|i| d[i] * rhs[i]).collect();
                let y = cholesky_solve_from_factor(self.n, &self.l_lower, &rhs_eq);
                Ok((0..self.n).map(|i| d[i] * y[i]).collect())
            }
        }
    }

    /// Solve `L^T y = rhs` and apply symmetric Ruiz post-scaling `x = D y` when active,
    /// returning `x = M^{-T} rhs` for `A = M M^T` (`M = D^{-1} L`).
    ///
    /// Solving against the canonical basis vectors `e_a` produces columns `c_a` satisfying
    /// `c_a^T A c_b = delta_{ab}` to machine precision even under Ruiz equilibration.
    pub(crate) fn solve_upper_transpose(&self, rhs: &[f64]) -> Result<Vec<f64>, DescError> {
        if rhs.len() != self.n {
            return Err(DescError::DimensionMismatch {
                expected: self.n,
                got: rhs.len(),
            });
        }
        if self.n == 0 {
            return Ok(Vec::new());
        }
        let mut y = vec![0.0_f64; self.n];
        for i in (0..self.n).rev() {
            let mut acc = Sum2::from_value(rhs[i]);
            for j in (i + 1)..self.n {
                acc.add_prod(-self.l_lower[j * self.n + i], y[j]);
            }
            y[i] = acc.value() / self.l_lower[i * self.n + i];
        }
        match &self.ruiz_scale {
            None => Ok(y),
            Some(d) => Ok((0..self.n).map(|i| d[i] * y[i]).collect()),
        }
    }
}

/// Solve an SPD normal-equations system with Ruiz equilibration and dyadic diagonal
/// fallback if floating-point loss of SPD occurs when `||J^T W J|| >> eff_damping`.
/// Returns `(solution, added_diagonal_bump)`.
pub(crate) fn solve_spd_with_equilibration(
    k: usize,
    a_row_major: &[f64],
    rhs: &[f64],
    mean_diag: f64,
    eff_damping: f64,
) -> Result<(Vec<f64>, f64), DescError> {
    if let Ok(sol) = solve_spd(k, a_row_major, rhs) {
        return Ok((sol, 0.0));
    }
    for bump in dyadic_jitter_schedule(mean_diag, eff_damping) {
        let mut retry = a_row_major.to_vec();
        for i in 0..k {
            retry[i * k + i] += bump;
        }
        if let Ok(sol) = solve_spd(k, &retry, rhs) {
            return Ok((sol, bump));
        }
    }
    Err(DescError::LinearAlgebra(
        "SPD Cholesky factorization failed even after Ruiz equilibration and dyadic regularization"
            .into(),
    ))
}

/// Solve the constrained weighted pullback linear system \(G_\lambda y = J_Z^T W \Delta p\)
/// on the horizontal subspace \(Z\) (`C dx = 0`), with \(G_\lambda = J_Z^T W J_Z + \lambda I_k\)
/// for fixed damping \(\lambda > 0\) or the smooth convex OAS metric
/// \(G_{\mathrm{OAS}} = (1 - \rho) J_Z^T W J_Z + \rho \bar{\mu} I_k\) when `config.damping == 0.0`,
/// followed by lifting \(\Delta x = Z y\) and trust-radius clipping at `trust_radius * length_scale`.
///
/// The Jacobian does not say which cell it came from, so the OAS sample count
/// stays the active-row count. [`crate::geometry::PullbackMetric::from_descriptor`]
/// and [`crate::geometry::PullbackMetric::from_descriptor_with_basis`] apply
/// [`oas_sample_count`] from the system.
pub fn regularized_pullback(
    jacobian: ArrayView2<'_, f64>,
    desired: ArrayView1<'_, f64>,
    weights: ArrayView1<'_, f64>,
    reference_coordinates: Option<ArrayView1<'_, f64>>,
    constraints: &PullbackConstraints,
    config: PullbackConfig,
) -> Result<PullbackResult, DescError> {
    let d = jacobian.nrows();
    let n_dof = jacobian.ncols();
    if desired.len() != d {
        return Err(DescError::DimensionMismatch {
            expected: d,
            got: desired.len(),
        });
    }
    if weights.len() != d {
        return Err(DescError::DimensionMismatch {
            expected: d,
            got: weights.len(),
        });
    }
    if constraints.frozen_coordinates.len() != n_dof {
        return Err(DescError::DimensionMismatch {
            expected: n_dof,
            got: constraints.frozen_coordinates.len(),
        });
    }
    if !config.damping.is_finite() || config.damping < 0.0 {
        return Err(DescError::InvalidConfig(
            "pullback damping must be finite and non-negative".into(),
        ));
    }
    if !config.trust_radius.is_finite() || config.trust_radius < 0.0 {
        return Err(DescError::InvalidConfig(
            "pullback trust_radius must be finite and non-negative".into(),
        ));
    }
    if !config.length_scale.is_finite() || config.length_scale <= 0.0 {
        return Err(DescError::InvalidConfig(
            "pullback length_scale must be finite and positive".into(),
        ));
    }
    if jacobian.iter().any(|x| !x.is_finite())
        || desired.iter().any(|x| !x.is_finite())
        || weights.iter().any(|&w| !w.is_finite() || w <= 0.0)
    {
        return Err(DescError::InvalidConfig(
            "non-finite pullback input or non-positive weight".into(),
        ));
    }

    let req_weighted: Vec<f64> = desired
        .iter()
        .zip(weights.iter())
        .map(|(&dp, &w)| w.sqrt() * dp)
        .collect();
    let req_norm = blue_norm2(&req_weighted);

    let z_basis = build_nullspace_basis(n_dof, reference_coordinates, constraints)?;
    let k = z_basis.len();
    if k == 0 || config.trust_radius == 0.0 {
        return Ok(PullbackResult {
            step: Array1::zeros(n_dof),
            requested_weighted_norm: req_norm,
            realized_weighted_residual: req_norm,
            clipped: false,
        });
    }

    // No atomic system is in scope: keep the active-row count. Callers that
    // know the cell pass it through `PullbackMetric`.
    let assembled = assemble_weighted_gram_and_oas(
        jacobian,
        weights,
        &z_basis,
        Some(desired),
        config.damping,
        GramPrecision::AdaptiveCompensated,
        0,
        0,
        true,
    )?;
    let rhs = assembled.rhs.as_deref().unwrap_or(&[]);
    let (y, _bump) = solve_spd_with_equilibration(
        k,
        &assembled.gram_lambda,
        rhs,
        assembled.mean_diag,
        assembled.eff_damping,
    )?;
    if y.iter().any(|v| !v.is_finite()) {
        return Err(DescError::LinearAlgebra(
            "non-finite pullback solution".into(),
        ));
    }

    // Lift back to Cartesian coordinates: dx = Z * y via compensated Sum2.
    let mut step = Array1::<f64>::zeros(n_dof);
    for m in 0..n_dof {
        if constraints.frozen_coordinates[m] {
            step[m] = 0.0;
        } else {
            let mut acc = Sum2::new();
            for col in 0..k {
                acc.add_prod(y[col], z_basis[col][m]);
            }
            step[m] = acc.value();
        }
    }

    let step_norm = step
        .as_slice()
        .map(blue_norm2)
        .unwrap_or_else(|| blue_norm2(&step.to_vec()));
    let max_step = config.trust_radius * config.length_scale;
    let mut clipped = false;
    if step_norm > max_step && step_norm > 0.0 {
        let s = max_step / step_norm;
        step.mapv_inplace(|v| v * s);
        clipped = true;
    }

    // Residual ||W^{1/2}(J dx - desired)|| via compensated dot2 / Sum2 + overflow-safe blue_norm2.
    let mut weighted_res = vec![0.0_f64; d];
    let step_slice = step.as_slice();
    for r in 0..d {
        let j_row = jacobian.row(r);
        let pred = match (j_row.as_slice(), step_slice) {
            (Some(js), Some(ss)) => dot2(js, ss),
            _ => {
                let mut acc = Sum2::new();
                for m in 0..n_dof {
                    acc.add_prod(jacobian[[r, m]], step[m]);
                }
                acc.value()
            }
        };
        weighted_res[r] = weights[r].sqrt() * (pred - desired[r]);
    }

    Ok(PullbackResult {
        step,
        requested_weighted_norm: req_norm,
        realized_weighted_residual: blue_norm2(&weighted_res),
        clipped,
    })
}

/// Solve an SPD linear system `A x = b` of size `n x n` via Cholesky (`L L^T`),
/// using `faer` when enabled and compensated pure-Rust Cholesky fallback otherwise.
///
/// When direct Cholesky fails on a severely ill-scaled matrix, applies symmetric
/// two-sided Ruiz `l_inf` diagonal equilibration (`rgsafemath_core::ruiz_equilibrate`)
/// before retrying Cholesky.
pub fn solve_spd(n: usize, a_row_major: &[f64], rhs: &[f64]) -> Result<Vec<f64>, DescError> {
    if a_row_major.len() != n * n {
        return Err(DescError::DimensionMismatch {
            expected: n * n,
            got: a_row_major.len(),
        });
    }
    if rhs.len() != n {
        return Err(DescError::DimensionMismatch {
            expected: n,
            got: rhs.len(),
        });
    }
    if n == 0 {
        return Ok(Vec::new());
    }
    if let Ok(sol) = cholesky_solve_raw(n, a_row_major, rhs) {
        return Ok(sol);
    }
    let (a_eq, d_scale) = ruiz_equilibrate_symmetric(n, a_row_major)?;
    let rhs_eq: Vec<f64> = (0..n).map(|i| d_scale[i] * rhs[i]).collect();
    let y = cholesky_solve_raw(n, &a_eq, &rhs_eq)?;
    Ok((0..n).map(|i| d_scale[i] * y[i]).collect())
}

/// Active-atom SOAP deviation result (matching `amsel/src/soap_deviation.rs` core channel).
#[derive(Debug, Clone)]
pub struct ActiveAtomReport {
    /// Per-atom squared Euclidean distance from coordinate-wise cell median spectrum.
    pub deviations: Vec<f64>,
    /// Standardized robust Wilson-Hilferty cube-root z-scores.
    pub robust_z: Vec<f64>,
    /// Indices of atoms flagged as active outliers.
    pub active_indices: Vec<usize>,
}

/// Detect structurally defective / active atoms from per-atom descriptor spectra
/// using the coordinate-wise median reference and Wilson-Hilferty cube-root split-MAD z-score.
pub fn select_active_atoms(
    per_atom: ArrayView2<'_, f64>,
    z_threshold: f64,
) -> Result<ActiveAtomReport, DescError> {
    let n = per_atom.nrows();
    let d = per_atom.ncols();
    if n == 0 || d == 0 {
        return Ok(ActiveAtomReport {
            deviations: Vec::new(),
            robust_z: Vec::new(),
            active_indices: Vec::new(),
        });
    }

    // 1. Coordinate-wise median spectrum across all atoms
    let mut median = vec![0.0; d];
    let mut col_buf = vec![0.0; n];
    for f in 0..d {
        for i in 0..n {
            col_buf[i] = per_atom[[i, f]];
        }
        col_buf.sort_by(|a, b| a.total_cmp(b));
        median[f] = if n % 2 == 1 {
            col_buf[n / 2]
        } else {
            0.5 * (col_buf[n / 2 - 1] + col_buf[n / 2])
        };
    }

    // 2. Squared Euclidean deviation from median spectrum (compensated Sum2)
    let mut deviations = vec![0.0; n];
    for i in 0..n {
        let mut s2 = Sum2::new();
        for f in 0..d {
            let diff = per_atom[[i, f]] - median[f];
            s2.add_prod(diff, diff);
        }
        deviations[i] = s2.value().max(0.0);
    }

    // 3. Wilson-Hilferty cube-root transform + robust upper split-MAD scale
    let transformed: Vec<f64> = deviations
        .iter()
        .map(|&v| cbrt_certified(v.max(0.0)))
        .collect();
    let mut sorted_t = transformed.clone();
    sorted_t.sort_by(|a, b| a.total_cmp(b));
    let med_t = if n % 2 == 1 {
        sorted_t[n / 2]
    } else {
        0.5 * (sorted_t[n / 2 - 1] + sorted_t[n / 2])
    };
    let mut upper_devs: Vec<f64> = transformed
        .iter()
        .filter_map(|&v| (v >= med_t).then_some(v - med_t))
        .collect();
    upper_devs.sort_by(|a, b| a.total_cmp(b));
    let upper_mad = if upper_devs.is_empty() {
        0.0
    } else if upper_devs.len() % 2 == 1 {
        upper_devs[upper_devs.len() / 2]
    } else {
        0.5 * (upper_devs[upper_devs.len() / 2 - 1] + upper_devs[upper_devs.len() / 2])
    };
    let scale = (NORMAL_MAD_SCALE * upper_mad).max(mach_eps());

    let mut robust_z = vec![0.0; n];
    let mut active_indices = Vec::new();
    for i in 0..n {
        let z = (transformed[i] - med_t) / scale;
        robust_z[i] = z;
        if z > z_threshold {
            active_indices.push(i);
        }
    }

    Ok(ActiveAtomReport {
        deviations,
        robust_z,
        active_indices,
    })
}

/// Pooled DECAF leader clustering in descriptor space (lifting `anneal/src/decaf.rs`).
#[derive(Debug, Clone)]
pub struct LeaderClustering {
    pub centers: Vec<Vec<f64>>,
    pub assignments: Vec<usize>,
    pub counts: Vec<usize>,
}

/// Greedy radius-threshold leader clustering over descriptor rows `[n_rows, d]`.
pub fn leader_cluster(
    rows: ArrayView2<'_, f64>,
    radius: f64,
) -> Result<LeaderClustering, DescError> {
    if !radius.is_finite() || radius <= 0.0 {
        return Err(DescError::InvalidConfig(
            "leader cluster radius must be finite and positive".into(),
        ));
    }
    let r2 = radius * radius;
    let n = rows.nrows();
    let mut centers: Vec<Vec<f64>> = Vec::new();
    let mut assignments = Vec::with_capacity(n);
    let mut counts: Vec<usize> = Vec::new();

    for i in 0..n {
        let row = rows.row(i);
        let mut best_c = None;
        let mut best_d2 = r2;
        for (c_idx, center) in centers.iter().enumerate() {
            let mut d2 = Sum2::new();
            for (a, b) in row.iter().zip(center.iter()) {
                let diff = a - b;
                d2.add_prod(diff, diff);
            }
            let d2_val = d2.value().max(0.0);
            if d2_val <= best_d2 {
                best_d2 = d2_val;
                best_c = Some(c_idx);
            }
        }
        if let Some(c_idx) = best_c {
            assignments.push(c_idx);
            counts[c_idx] += 1;
        } else {
            let new_idx = centers.len();
            centers.push(row.to_vec());
            assignments.push(new_idx);
            counts.push(1);
        }
    }

    Ok(LeaderClustering {
        centers,
        assignments,
        counts,
    })
}

#[cfg(test)]
#[allow(clippy::disallowed_methods)]
mod tests {
    use super::*;

    #[test]
    fn pullback_respects_frozen_translation_and_trust_radius() {
        let j = Array2::from_shape_vec(
            (2, 6),
            vec![1.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, -1.0, 0.0],
        )
        .unwrap();
        let desired = Array1::from_vec(vec![0.4, -0.2]);
        let weights = Array1::from_vec(vec![1.0, 1.0]);
        let constraints = PullbackConstraints {
            frozen_coordinates: vec![false, false, true, false, false, true],
            rigid_group_labels: Vec::new(),
            remove_translation: true,
        };
        let res = regularized_pullback(
            j.view(),
            desired.view(),
            weights.view(),
            None,
            &constraints,
            PullbackConfig {
                damping: 1e-4,
                trust_radius: 10.0,
                length_scale: 1.0,
            },
        )
        .unwrap();
        // Frozen z coords stay 0
        assert_eq!(res.step[2], 0.0);
        assert_eq!(res.step[5], 0.0);
        // Net translation along x, y is 0
        assert!((res.step[0] + res.step[3]).abs() < 1e-12);
        assert!((res.step[1] + res.step[4]).abs() < 1e-12);
        assert!(res.realized_weighted_residual < 1e-3);
    }

    #[test]
    fn active_atom_selector_flags_defect_outlier() {
        // 19 bulk atoms + 1 defect atom
        let mut rows = Array2::<f64>::zeros((20, 4));
        for i in 0..19 {
            let eps = (i as f64) * 1e-3;
            rows[[i, 0]] = 1.0 + eps;
            rows[[i, 1]] = 2.0 - eps;
        }
        rows[[19, 0]] = 5.0;
        rows[[19, 1]] = 6.0;
        let rep = select_active_atoms(rows.view(), 3.0).unwrap();
        assert!(rep.active_indices.contains(&19));
    }

    #[test]
    fn pullback_compensated_gram_preserves_precision_on_canceling_jacobian() {
        // Construct a Jacobian whose columns have large opposing feature entries
        // (+/- 1e7) that cancel analytically down to an O(1) orthogonal signal.
        // Naive f64 Gram accumulation loses >12 digits of the orthogonal signal
        // (giving large error), whereas rgsafemath_core::dot2 recovers dx to < 1e-11.
        let big = 1e7_f64;
        let mut data = Vec::with_capacity(6 * 2);
        // Rows 0..4: large canceling contributions to both columns
        data.extend_from_slice(&[big, big]);
        data.extend_from_slice(&[1.0, 0.0]);
        data.extend_from_slice(&[0.0, 1.0]);
        data.extend_from_slice(&[-big, -big]);
        // Repeat a second canceling pair to ensure cancellation spans multiple SIMD lanes
        data.extend_from_slice(&[big, -big]);
        data.extend_from_slice(&[-big, big]);
        // Wait: J^T J = diag(4*big^2 + 1, 4*big^2 + 1) if rows have +big and -big;
        // instead cancel the OFF-DIAGONAL inner product <c0, c1> to exact 0 while
        // keeping diagonal moderate, by pairing [+big, +big] with [+big, -big]
        // and checking the exact orthogonal cancellation against desired = J * dx_true.
        data.clear();
        // 4 pairs of canceling rows where <c0, c1> cancels exact +big^2 - big^2 = 0
        // and each row's residual cancels cleanly, plus a unit signal row.
        let n_rows = 20usize;
        let mut j = Array2::<f64>::zeros((n_rows, 2));
        for k in 0..8 {
            j[[2 * k, 0]] = big;
            j[[2 * k, 1]] = big;
            j[[2 * k + 1, 0]] = big;
            j[[2 * k + 1, 1]] = -big;
        }
        // Remaining 4 rows give an O(1) signal along a single direction when we test
        // dot2 on the RHS J^T W desired where desired has exact canceling +/- big terms.
        j[[16, 0]] = 1.0;
        j[[17, 1]] = 1.0;
        // Use a well-scaled Jacobian (big = 1e4 so G_ii ~ 1.6e9, kappa = 1) where
        // RHS = J^T * desired has +/- 1e14 cancellation down to O(1).
        let big_rhs = 1e3_f64;
        j.fill(0.0);
        j[[0, 0]] = big_rhs;
        j[[1, 0]] = 1.0;
        j[[2, 0]] = -big_rhs;
        j[[3, 1]] = big_rhs;
        j[[4, 1]] = 1.0;
        j[[5, 1]] = -big_rhs;
        // Exact dx_true = [0.75, -0.5] -> desired = J * dx_true + orthogonal huge noise
        // Orthogonal vector u = [1e10, 0, 1e10, 1e10, 0, 1e10] satisfies J^T u = 0 EXACTLY,
        // but naive f64 summation of J^T (J dx + u) suffers ~1e13 cancellation!
        let dx_true = [0.75_f64, -0.5_f64];
        let noise = 1e10_f64;
        let mut desired = Array1::<f64>::zeros(n_rows);
        desired[0] = big_rhs * dx_true[0] + noise;
        desired[1] = dx_true[0];
        desired[2] = -big_rhs * dx_true[0] + noise;
        desired[3] = big_rhs * dx_true[1] + noise;
        desired[4] = dx_true[1];
        desired[5] = -big_rhs * dx_true[1] + noise;
        let weights = Array1::<f64>::ones(n_rows);
        let constraints = PullbackConstraints::unconstrained(2);
        let res = regularized_pullback(
            j.view(),
            desired.view(),
            weights.view(),
            None,
            &constraints,
            PullbackConfig {
                damping: 1e-12,
                trust_radius: 10.0,
                length_scale: 1.0,
            },
        )
        .unwrap();
        assert!(
            (res.step[0] - dx_true[0]).abs() < 1e-10 && (res.step[1] - dx_true[1]).abs() < 1e-10,
            "compensated pullback lost accuracy under +/- 1e13 cancellation: got {:?}, expected {:?}",
            res.step,
            dx_true
        );
    }

    #[test]
    fn pullback_oas_zero_damping_is_scale_invariant_and_finite() {
        // Rank-deficient 3x4 Jacobian scaled by 1.0 vs 1e3: OAS pullback (damping == 0.0)
        // must remain SPD, finite, and invariant under uniform rescaling of (J, desired).
        let j = Array2::from_shape_vec(
            (3, 4),
            vec![
                1.0, 0.2, 0.0, 0.0, 0.0, 0.8, -0.3, 0.0, 0.5, 0.5, -0.15, 0.0,
            ],
        )
        .unwrap();
        let desired = Array1::from_vec(vec![0.1, -0.05, 0.025]);
        let weights = Array1::ones(3);
        let constraints = PullbackConstraints::unconstrained(4);
        let cfg = PullbackConfig::oas(10.0, 1.0);

        let r1 = regularized_pullback(
            j.view(),
            desired.view(),
            weights.view(),
            None,
            &constraints,
            cfg,
        )
        .unwrap();
        let j_scaled = &j * 1e3;
        let d_scaled = &desired * 1e3;
        let r2 = regularized_pullback(
            j_scaled.view(),
            d_scaled.view(),
            weights.view(),
            None,
            &constraints,
            cfg,
        )
        .unwrap();

        assert!(r1.step.iter().all(|v| v.is_finite()));
        assert_eq!(r1.step[3], 0.0);
        for i in 0..4 {
            assert!(
                (r1.step[i] - r2.step[i]).abs() < 1e-12,
                "OAS pullback not scale-invariant at {i}: {} vs {}",
                r1.step[i],
                r2.step[i]
            );
        }
    }

    #[test]
    fn mgs2_nullspace_basis_is_machine_orthonormal_under_rigid_and_translation_constraints() {
        // 4 atoms (n_dof = 12): rigid non-collinear triangle on atoms 0,1,2 (3 bond constraints)
        // + global translation removal (3 modes) + frozen z on atom 3 (1 mode) => k = 12 - 7 = 5.
        let ref_x = Array1::from_vec(vec![
            0.0, 0.0, 0.0, // atom 0
            1.2, 0.1, -0.2, // atom 1
            0.3, 1.4, 0.5, // atom 2
            -0.8, 0.7, 1.1, // atom 3
        ]);
        let mut frozen = vec![false; 12];
        frozen[11] = true;
        let constraints = PullbackConstraints {
            frozen_coordinates: frozen,
            rigid_group_labels: vec![0, 0, 0, 1],
            remove_translation: true,
        };
        let z = build_nullspace_basis(12, Some(ref_x.view()), &constraints).unwrap();
        assert_eq!(z.len(), 5);

        // Verify Z^T Z == I_5 to machine precision.
        for i in 0..z.len() {
            for j in 0..z.len() {
                let target = if i == j { 1.0 } else { 0.0 };
                let err = (dot2(&z[i], &z[j]) - target).abs();
                assert!(
                    err < 1e-14,
                    "MGS2 nullspace lost orthogonality at ({i},{j}): err={err:e}"
                );
            }
        }
        // Verify exact frozen coord, zero net translation, and zero linearized rigid-bond stretch.
        for col in &z {
            assert_eq!(col[11], 0.0);
            for ax in 0..3 {
                let net_t: f64 = (0..4).map(|a| col[3 * a + ax]).sum();
                assert!(
                    net_t.abs() < 1e-14,
                    "non-zero translation on axis {ax}: {net_t:e}"
                );
            }
            for &(i, j) in &[(0usize, 1usize), (0, 2), (1, 2)] {
                let mut stretch = 0.0;
                for ax in 0..3 {
                    let dx = ref_x[3 * j + ax] - ref_x[3 * i + ax];
                    stretch += dx * (col[3 * j + ax] - col[3 * i + ax]);
                }
                assert!(
                    stretch.abs() < 1e-14,
                    "non-zero rigid-bond stretch on ({i},{j}): {stretch:e}"
                );
            }
        }
    }

    #[test]
    fn solve_spd_recovers_extreme_mixed_scale_via_ruiz_equilibration() {
        // Congruent SPD matrix A = D * B * D spanning 400 orders of magnitude in diagonal entries.
        let s = 1e100_f64;
        let inv_s = 1e-100_f64;
        let a = [
            2.0 * inv_s * inv_s,
            0.5 * inv_s,
            -0.25,
            0.5 * inv_s,
            2.0,
            0.5 * s,
            -0.25,
            0.5 * s,
            2.0 * s * s,
        ];
        let x_true = [s, 1.5, -inv_s];
        let b = [3.0 * inv_s, 3.0, -1.5 * s];

        // Verify Ruiz equilibration directly brings every row/col l_inf norm to ~1.
        let (a_eq, d_scale) = ruiz_equilibrate_symmetric(3, &a).unwrap();
        assert_eq!(d_scale.len(), 3);
        for i in 0..3 {
            let row_inf = (0..3)
                .map(|j| a_eq[i * 3 + j].abs())
                .fold(0.0_f64, f64::max);
            assert!(
                (row_inf - 1.0).abs() < 1e-6,
                "Ruiz row {i} l_inf norm not near 1: {row_inf}"
            );
        }

        let x = solve_spd(3, &a, &b).unwrap();
        let fac = SpdFactor::factor(3, &a).unwrap();
        let x_fac = fac.solve(&b).unwrap();
        for i in 0..3 {
            let rel = (x[i] - x_true[i]).abs() / x_true[i].abs();
            let rel_fac = (x_fac[i] - x_true[i]).abs() / x_true[i].abs();
            assert!(rel < 1e-13, "solve_spd rel err at {i}: {rel:e}");
            assert!(rel_fac < 1e-13, "SpdFactor rel err at {i}: {rel_fac:e}");
        }

        // Verify solve_upper_transpose produces exact A-orthonormal columns c_p^T A c_q == delta_{pq}.
        let mut cols = Vec::with_capacity(3);
        for p in 0..3 {
            let mut e = [0.0_f64; 3];
            e[p] = 1.0;
            cols.push(fac.solve_upper_transpose(&e).unwrap());
        }
        for p in 0..3 {
            for q in 0..3 {
                let mut acc = Sum2::new();
                for i in 0..3 {
                    for j in 0..3 {
                        acc.add_prod(cols[p][i] * a[i * 3 + j], cols[q][j]);
                    }
                }
                let target = if p == q { 1.0 } else { 0.0 };
                assert!(
                    (acc.value() - target).abs() < 1e-13,
                    "solve_upper_transpose A-orthonormality failed at ({p},{q}): got {}",
                    acc.value()
                );
            }
        }

        // Indefinite matrix must still cleanly fail SPD factorization.
        let indef = [1.0, 2.0, 2.0, 1.0];
        assert!(solve_spd(2, &indef, &[1.0, 1.0]).is_err());
    }

    #[test]
    fn certified_weighted_gram_matches_compensated_gram_within_error_bounds() {
        let mut j = Array2::<f64>::zeros((16, 4));
        for r in 0_usize..16 {
            let sign = if r.is_multiple_of(2) { 1.0 } else { -1.0 };
            j[[r, 0]] = sign * 1e4 + (r as f64) * 0.25;
            j[[r, 1]] = sign * 1e4 - (r as f64) * 0.125;
            j[[r, 2]] = ((r as f64) * 0.7).sin();
            j[[r, 3]] = ((r as f64) * 1.1).cos() * 10.0;
        }
        let w = Array1::from_shape_fn(16, |r| 0.5 + 0.1 * (r as f64));
        let cert = certified_weighted_gram(j.view(), w.view()).unwrap();
        assert_eq!(cert.dim, 4);
        assert!(cert.moduli > 0);
        let bounds = cert
            .abs_bound
            .as_ref()
            .expect("OzakiCertified produces bounds");

        // Compare against 106-bit compensated dot2 reference.
        for a in 0..4 {
            for b in 0..4 {
                assert_eq!(cert.matrix[a * 4 + b], cert.matrix[b * 4 + a]);
                let mut acc = Sum2::new();
                for r in 0..16 {
                    let sw = w[r].sqrt();
                    acc.add_prod(sw * j[[r, a]], sw * j[[r, b]]);
                }
                let ref_val = acc.value();
                let diff = (cert.matrix[a * 4 + b] - ref_val).abs();
                let bnd = bounds[a * 4 + b];
                assert!(bnd.is_finite() && bnd >= 0.0);
                assert!(
                    diff <= bnd.max(1e-13 * ref_val.abs().max(1.0)),
                    "Ozaki Gram mismatch at ({a},{b}): diff={diff:e}, bound={bnd:e}, ref={ref_val:e}"
                );
            }
        }
    }

    #[test]
    fn oas_smooth_convex_estimator_is_continuous_at_rho_one_and_exact_on_isotropic_jacobian() {
        // Isotropic Jacobian J = alpha * I_3 => A = alpha^2 * I_3 => rho_OAS = 1.0.
        // Smooth convex OAS Sigma = (1 - rho) A + rho * mu * I = alpha^2 * I gives the exact
        // minimum-norm pullback step dx = (1 / alpha) * dp with zero discontinuity as rho -> 1^-.
        let alpha = 3.5_f64;
        let j_iso = Array2::from_diag(&Array1::from_vec(vec![alpha, alpha, alpha]));
        let dp = Array1::from_vec(vec![0.7, -0.35, 1.05]);
        let w = Array1::ones(3);
        let uncon = PullbackConstraints::unconstrained(3);
        let cfg = PullbackConfig::oas(10.0, 1.0);
        let res_iso = regularized_pullback(j_iso.view(), dp.view(), w.view(), None, &uncon, cfg)
            .expect("isotropic OAS pullback");
        for i in 0..3 {
            let expected = dp[i] / alpha;
            assert!(
                (res_iso.step[i] - expected).abs() < 1e-14,
                "isotropic OAS step mismatch at {i}: got {}, expected {expected}",
                res_iso.step[i]
            );
        }

        // Unregularized Gram trace must stay positive even when OAS hits rho = 1.0.
        let m_iso = crate::geometry::PullbackMetric::from_jacobian(
            j_iso.view(),
            w.view(),
            None,
            &uncon,
            0.0,
        )
        .expect("isotropic OAS PullbackMetric");
        assert_eq!(m_iso.oas_rho(), Some(1.0));
        assert!(
            (m_iso.trace_gram() - 3.0 * alpha * alpha).abs() < 1e-12,
            "isotropic OAS trace_gram mismatch: got {}, expected {}",
            m_iso.trace_gram(),
            3.0 * alpha * alpha
        );

        // Near-isotropic perturbation (rho strictly < 1, approaching 1^-) must converge smoothly
        // to the rho = 1 step rather than exhibiting a 2x discontinuity cliff.
        let eps_p = 1e-7_f64;
        let j_near =
            Array2::from_diag(&Array1::from_vec(vec![alpha + eps_p, alpha, alpha - eps_p]));
        let res_near = regularized_pullback(j_near.view(), dp.view(), w.view(), None, &uncon, cfg)
            .expect("near-isotropic OAS pullback");
        for i in 0..3 {
            assert!(
                (res_near.step[i] - res_iso.step[i]).abs() < 1e-6,
                "OAS discontinuity near rho=1 at {i}: near={} vs iso={}",
                res_near.step[i],
                res_iso.step[i]
            );
        }
    }

    #[test]
    fn regularized_pullback_reports_weights_dimension_mismatch() {
        let j = Array2::eye(3);
        let dp = Array1::ones(3);
        let bad_w = Array1::ones(2);
        let uncon = PullbackConstraints::unconstrained(3);
        let err = regularized_pullback(
            j.view(),
            dp.view(),
            bad_w.view(),
            None,
            &uncon,
            PullbackConfig::oas(1.0, 1.0),
        )
        .unwrap_err();
        assert!(
            matches!(
                err,
                DescError::DimensionMismatch {
                    expected: 3,
                    got: 2
                }
            ),
            "unexpected error: {err:?}"
        );
    }

    #[test]
    fn oas_sample_count_caps_a_free_cell_at_the_pair_list() {
        // P = N(N-1)/2 - F(F-1)/2. Six atoms have 15 distances; two frozen
        // atoms remove their one pair. A periodic cell does not cap.
        assert_eq!(oas_sample_count(4_000, 6, 0, false), 15);
        assert_eq!(oas_sample_count(15, 6, 0, false), 15);
        assert_eq!(oas_sample_count(7, 6, 0, false), 7);
        assert_eq!(oas_sample_count(4_000, 6, 2, false), 14);
        assert_eq!(oas_sample_count(14, 6, 2, false), 14);
        assert_eq!(oas_sample_count(7, 6, 2, false), 7);
        assert_eq!(oas_sample_count(4_000, 6, 3, false), 12);
        assert_eq!(oas_sample_count(4_000, 6, 1, false), 15);
        assert_eq!(oas_sample_count(4_000, 6, 6, false), 0);
        assert_eq!(oas_sample_count(4_000, 6, 100, false), 0);
        assert_eq!(oas_sample_count(4_000, 6, 0, true), 4_000);
        assert_eq!(oas_sample_count(4_000, 6, 2, true), 4_000);
        assert_eq!(oas_sample_count(0, 6, 0, false), 0);
        // Fewer than two atoms: the pair list is empty. n = 0 makes
        // n + 1 - 2/k = 0 at k = 2.
        assert_eq!(oas_sample_count(9, 1, 0, false), 9);
        assert_eq!(oas_sample_count(0, 1, 0, false), 1);
        assert_eq!(oas_sample_count(0, 0, 0, false), 1);
        assert_eq!(oas_sample_count(0, 1, 0, true), 0);
        let n_edge = oas_sample_count(0, 1, 0, false);
        let den = n_edge as f64 + 1.0 - 2.0 / 2.0;
        assert!(den > 0.0, "k = 2 denominator vanished at n = {n_edge}");
        let rho = oas_shrinkage(3.0, 5.0, 2, n_edge);
        assert!(rho.is_finite() && (mach_eps()..=1.0).contains(&rho));
        // saturating_mul keeps N(N-1)/2 inside usize.
        assert_eq!(
            oas_sample_count(usize::MAX, usize::MAX, 0, false),
            usize::MAX / 2
        );
    }

    #[test]
    fn certified_weighted_gram_bounds_original_weights_not_sqrt_packed_operands() {
        let j = Array2::from_shape_vec(
            (2, 2),
            [
                0x3fdc_9f25_c500_5f67_u64,
                0x3fdc_9f25_c500_5f64,
                0x3fdc_9f25_c560_38ef,
                0xbfdc_9f25_c560_38ef,
            ]
            .map(f64::from_bits)
            .to_vec(),
        )
        .unwrap();
        let w = Array1::from_vec(
            [0x3ff4_0000_00c8_f660_u64, 0x3ff4_0000_0043_0220]
                .map(f64::from_bits)
                .to_vec(),
        );
        let got = certified_weighted_gram(j.view(), w.view()).unwrap();
        let reference = -8.00551600550516e-18_f64;
        let radius = got.abs_bound.as_ref().unwrap()[1];
        assert!(
            (got.matrix[1] - reference).abs() <= radius + 1e-32,
            "off-diagonal {} missed reference {} with radius {}",
            got.matrix[1],
            reference,
            radius
        );
        assert_eq!(got.matrix[1], got.matrix[2]);
        assert_eq!(
            got.abs_bound.as_ref().unwrap()[1],
            got.abs_bound.as_ref().unwrap()[2]
        );
    }

    #[test]
    fn certified_weighted_gram_does_not_overflow_from_mirroring() {
        let x = f64::from_bits(0x5fe8_0000_0000_0000);
        let j = Array2::from_elem((1, 2), x);
        let w = Array1::from_elem(1, 1.0);
        let got = certified_weighted_gram(j.view(), w.view()).unwrap();
        assert!(got.matrix[1].is_finite());
        assert_eq!(got.matrix[1], x * x);
        assert_eq!(got.matrix[2], x * x);
    }

    #[test]
    fn certified_weighted_gram_rejects_packing_overflow() {
        let j = Array2::from_elem((1, 2), f64::MAX);
        let w = Array1::from_elem(1, 16.0);
        assert!(matches!(
            certified_weighted_gram(j.view(), w.view()),
            Err(DescError::InvalidConfig(_))
        ));
    }
}
