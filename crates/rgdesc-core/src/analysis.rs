//! Analysis & geometry-inversion primitives:
//! - Constrained weighted Tikhonov Jacobian pullback `(J^T W J + lambda I)^{-1} J^T W delta_p`
//!   (lifting `anneal/src/descriptor_space/pullback.rs`, also used by `rgsaddle` descriptor-space NEB)
//! - Active-atom SOAP deviation detector (median spectrum + Wilson-Hilferty split-MAD outlier test
//!   + Parseval norm channel, lifting `amsel/src/soap_deviation.rs`)
//! - Pooled DECAF leader clustering in descriptor space (lifting `anneal/src/decaf.rs`).

use crate::error::DescError;
use ndarray::{Array1, Array2, ArrayView1, ArrayView2};
use rgsafemath_core::{Sum2, dot2};
use serde::{Deserialize, Serialize};

/// Orthogonality threshold `sqrt(f64::EPSILON) ~ 1.49e-8` (half the binary64
/// significand digits) for modified Gram-Schmidt constraint nullspace construction.
const CONSTRAINT_EPS: f64 = 1.490_116_119_384_765_6e-8;
/// Exact normal-distribution consistency factor `1 / Phi^{-1}(3/4)` for MAD.
const NORMAL_MAD_SCALE: f64 = 1.482_602_218_505_602;
/// Crossover below which the normal-equations Gram matrix \(J_Z^T W J_Z\) is
/// formed with 106-bit SIMD compensated `rgsafemath_core::dot2` instead of
/// Strassen/faer GEMM, avoiding catastrophic cancellation on stiff Jacobians.
const COMPENSATED_GRAM_MAX_K: usize = 128;

/// Closed-form Oracle Approximating Shrinkage (OAS) coefficient
/// \(\rho_{\mathrm{OAS}} \in [\varepsilon_{\mathrm{mach}}, 1]\)
/// (Chen, Wiesel, Eldar, and Hero, *IEEE Trans. Signal Process.* 58(10),
/// 5016--5029, 2010, Eq. (23)).
pub fn oas_shrinkage(tr_a: f64, tr_a2: f64, k: usize, n_samples: usize) -> f64 {
    if k <= 1 || !(tr_a.is_finite() && tr_a > f64::EPSILON) || !tr_a2.is_finite() {
        return 1.0;
    }
    let kf = k as f64;
    let nf = (n_samples.max(1)) as f64;
    let iso = (tr_a * tr_a) / kf;
    let excess = tr_a2 - iso;
    if !(excess.is_finite() && excess > f64::EPSILON * iso) {
        return 1.0;
    }
    let num = (1.0 - 2.0 / kf) * tr_a2 + tr_a * tr_a;
    let den = (nf + 1.0 - 2.0 / kf) * excess;
    if !(den.is_finite() && den > 0.0) {
        return 1.0;
    }
    (num / den).clamp(f64::EPSILON, 1.0)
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

/// Solve the constrained weighted Tikhonov pullback:
/// \[
///   \Delta x = \arg\min_{C \Delta x = 0} \left( \|W^{1/2}(J \Delta x - \Delta p)\|_2^2 + \lambda \|\Delta x\|_2^2 \right)
/// \]
/// followed by trust-radius clipping at `trust_radius * length_scale`.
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
    if desired.len() != d || weights.len() != d {
        return Err(DescError::DimensionMismatch {
            expected: d,
            got: desired.len(),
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

    let mut req_acc = Sum2::new();
    for (&dp, &w) in desired.iter().zip(weights.iter()) {
        req_acc.add_prod(w * dp, dp);
    }
    let req_norm = req_acc.value().max(0.0).sqrt();

    // Build orthonormal basis Q of forbidden Cartesian constraint subspace (frozen + translation + rigid groups).
    let mut forbidden_rows: Vec<Vec<f64>> = Vec::new();
    for (c, &frozen) in constraints.frozen_coordinates.iter().enumerate() {
        if frozen {
            let mut e = vec![0.0; n_dof];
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
            let mut t = vec![0.0; n_dof];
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
        let n_atoms = n_dof / 3;
        for i in 0..n_atoms {
            for j in (i + 1)..n_atoms {
                if constraints.rigid_group_labels[i] == constraints.rigid_group_labels[j] {
                    let dx = [
                        ref_x[3 * j] - ref_x[3 * i],
                        ref_x[3 * j + 1] - ref_x[3 * i + 1],
                        ref_x[3 * j + 2] - ref_x[3 * i + 2],
                    ];
                    let norm = (dx[0] * dx[0] + dx[1] * dx[1] + dx[2] * dx[2]).sqrt();
                    if norm < CONSTRAINT_EPS {
                        return Err(DescError::InvalidGeometry(format!(
                            "coincident atoms {i} and {j} in same rigid group"
                        )));
                    }
                    let mut row = vec![0.0; n_dof];
                    for ax in 0..3 {
                        row[3 * j + ax] = dx[ax] / norm;
                        row[3 * i + ax] = -dx[ax] / norm;
                    }
                    forbidden_rows.push(row);
                }
            }
        }
    }

    // Orthonormalize forbidden_rows via modified Gram-Schmidt with compensated dot2,
    // then form nullspace basis Z (n_dof x k_free).
    let mut q_forb: Vec<Vec<f64>> = Vec::new();
    for mut v in forbidden_rows {
        for q in &q_forb {
            let dot = dot2(&v, q);
            for (vi, qi) in v.iter_mut().zip(q.iter()) {
                *vi -= dot * qi;
            }
        }
        let nrm = dot2(&v, &v).max(0.0).sqrt();
        if nrm > CONSTRAINT_EPS {
            for vi in &mut v {
                *vi /= nrm;
            }
            q_forb.push(v);
        }
    }

    let mut z_basis: Vec<Vec<f64>> = Vec::new();
    for c in 0..n_dof {
        let mut e = vec![0.0; n_dof];
        e[c] = 1.0;
        for q in &q_forb {
            let dot = q[c];
            for (ei, qi) in e.iter_mut().zip(q.iter()) {
                *ei -= dot * qi;
            }
        }
        for z in &z_basis {
            let dot = dot2(&e, z);
            for (ei, zi) in e.iter_mut().zip(z.iter()) {
                *ei -= dot * zi;
            }
        }
        let nrm = dot2(&e, &e).max(0.0).sqrt();
        if nrm > CONSTRAINT_EPS {
            for ei in &mut e {
                *ei /= nrm;
            }
            z_basis.push(e);
        }
    }

    let k = z_basis.len();
    if k == 0 || config.trust_radius == 0.0 {
        return Ok(PullbackResult {
            step: Array1::zeros(n_dof),
            requested_weighted_norm: req_norm,
            realized_weighted_residual: req_norm,
            clipped: false,
        });
    }

    // Reduced Jacobian J_z = J * Z (d x k) via compensated dot2 / Sum2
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

    // Normal equations: A = J_z^T W J_z + lambda_eff I_k, rhs = J_z^T W desired.
    // Below `COMPENSATED_GRAM_MAX_K`, form the symmetric Gram matrix and RHS with
    // 106-bit SIMD compensated `rgsafemath_core::dot2` to prevent catastrophic
    // cancellation in normal equations on stiff molecular/surface Jacobians.
    let mut a_mat = vec![0.0; k * k];
    let mut rhs = vec![0.0; k];
    let mut tr_a_acc = Sum2::new();
    let mut tr_a2_acc = Sum2::new();
    if k <= COMPENSATED_GRAM_MAX_K {
        let mut wj_cols = vec![0.0_f64; k * d];
        let mut sqrt_w = vec![0.0_f64; d];
        let mut w_dp_sqrt = vec![0.0_f64; d];
        for r in 0..d {
            let sw = weights[r].sqrt();
            sqrt_w[r] = sw;
            w_dp_sqrt[r] = sw * desired[r];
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
            rhs[i] = dot2(ci, &w_dp_sqrt);
            for j in (i + 1)..k {
                let cj = &wj_cols[j * d..(j + 1) * d];
                let g = dot2(ci, cj);
                tr_a2_acc.add_prod(2.0 * g, g);
                a_mat[i * k + j] = g;
                a_mat[j * k + i] = g;
            }
        }
    } else {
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
        let mut rhs_acc = vec![Sum2::new(); k];
        for r in 0..d {
            let w_dp = weights[r] * desired[r];
            for i in 0..k {
                rhs_acc[i].add_prod(jz[[r, i]], w_dp);
            }
        }
        for i in 0..k {
            rhs[i] = rhs_acc[i].value();
        }
    }

    let tr_a = tr_a_acc.value().max(0.0);
    let tr_a2 = tr_a2_acc.value().max(0.0);
    let mean_diag = tr_a / (k as f64);
    let eff_damping = if config.damping == 0.0 {
        let row_thresh = f64::EPSILON * mean_diag.max(f64::EPSILON);
        let mut active_rows = 0usize;
        for r in 0..d {
            let mut rn2 = 0.0_f64;
            let wr = weights[r];
            for col in 0..k {
                let v = jz[[r, col]];
                rn2 += wr * v * v;
            }
            if rn2 > row_thresh {
                active_rows += 1;
            }
        }
        let rho = oas_shrinkage(tr_a, tr_a2, k, active_rows);
        let ratio = if rho >= 1.0 - f64::EPSILON {
            1.0
        } else {
            rho / (1.0 - rho)
        };
        (ratio * mean_diag).max(f64::EPSILON)
    } else {
        config.damping
    };
    for i in 0..k {
        a_mat[i * k + i] += eff_damping;
    }

    let mut y = solve_spd(k, &a_mat, &rhs);
    if y.is_err() {
        // Floating-point loss of SPD when ||J^T W J|| >> eff_damping (e.g. close atomic pairs).
        let base_bump = (mean_diag * f64::EPSILON.sqrt()).max(eff_damping);
        for exp in 0..10 {
            let bump = base_bump * 10.0_f64.powi(exp);
            let mut retry = a_mat.clone();
            for i in 0..k {
                retry[i * k + i] += bump;
            }
            if let Ok(sol) = solve_spd(k, &retry, &rhs) {
                y = Ok(sol);
                break;
            }
        }
    }
    let y = y?;

    // Lift back to Cartesian coordinates: dx = Z * y
    let mut step = Array1::<f64>::zeros(n_dof);
    for col in 0..k {
        let yc = y[col];
        let zb = &z_basis[col];
        for m in 0..n_dof {
            step[m] += yc * zb[m];
        }
    }
    // Enforce exact zero on frozen coordinates
    for (m, &frozen) in constraints.frozen_coordinates.iter().enumerate() {
        if frozen {
            step[m] = 0.0;
        }
    }

    let step_norm = step
        .as_slice()
        .map_or_else(
            || {
                let mut acc = Sum2::new();
                for &x in &step {
                    acc.add_prod(x, x);
                }
                acc.value()
            },
            |s| dot2(s, s),
        )
        .max(0.0)
        .sqrt();
    let max_step = config.trust_radius * config.length_scale;
    let mut clipped = false;
    if step_norm > max_step && step_norm > 0.0 {
        let s = max_step / step_norm;
        step.mapv_inplace(|v| v * s);
        clipped = true;
    }

    // Residual ||W^{1/2}(J dx - desired)|| via compensated Sum2 / dot2
    let mut res2 = Sum2::new();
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
        let diff = pred - desired[r];
        res2.add_prod(weights[r] * diff, diff);
    }

    Ok(PullbackResult {
        step,
        requested_weighted_norm: req_norm,
        realized_weighted_residual: res2.value().max(0.0).sqrt(),
        clipped,
    })
}

/// Solve an SPD linear system `A x = b` of size `n x n` via Cholesky (`L L^T`),
/// using `faer` when enabled and pure-Rust Cholesky fallback otherwise.
pub fn solve_spd(n: usize, a_row_major: &[f64], rhs: &[f64]) -> Result<Vec<f64>, DescError> {
    if n == 0 {
        return Ok(Vec::new());
    }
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
        let mut l = vec![0.0; n * n];
        for i in 0..n {
            for j in 0..=i {
                let mut sum = a_row_major[i * n + j];
                for p in 0..j {
                    sum -= l[i * n + p] * l[j * n + p];
                }
                if i == j {
                    if sum <= 0.0 || !sum.is_finite() {
                        return Err(DescError::LinearAlgebra(
                            "SPD Cholesky factorization failed".into(),
                        ));
                    }
                    l[i * n + j] = sum.sqrt();
                } else {
                    l[i * n + j] = sum / l[j * n + j];
                }
            }
        }
        let mut y = vec![0.0; n];
        for i in 0..n {
            let mut sum = rhs[i];
            for j in 0..i {
                sum -= l[i * n + j] * y[j];
            }
            y[i] = sum / l[i * n + i];
        }
        let mut x = vec![0.0; n];
        for i in (0..n).rev() {
            let mut sum = y[i];
            for j in (i + 1)..n {
                sum -= l[j * n + i] * x[j];
            }
            x[i] = sum / l[i * n + i];
        }
        Ok(x)
    }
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
    let transformed: Vec<f64> = deviations.iter().map(|&v| v.max(0.0).cbrt()).collect();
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
    let scale = (NORMAL_MAD_SCALE * upper_mad).max(f64::EPSILON);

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
pub fn leader_cluster(rows: ArrayView2<'_, f64>, radius: f64) -> Result<LeaderClustering, DescError> {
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
                1.0, 0.2, 0.0, 0.0,
                0.0, 0.8, -0.3, 0.0,
                0.5, 0.5, -0.15, 0.0,
            ],
        )
        .unwrap();
        let desired = Array1::from_vec(vec![0.1, -0.05, 0.025]);
        let weights = Array1::ones(3);
        let constraints = PullbackConstraints::unconstrained(4);
        let cfg = PullbackConfig::oas(10.0, 1.0);

        let r1 = regularized_pullback(j.view(), desired.view(), weights.view(), None, &constraints, cfg)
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
}
