//! Analysis & geometry-inversion primitives:
//! - Constrained weighted Tikhonov Jacobian pullback `(J^T W J + lambda I)^{-1} J^T W delta_p`
//!   (lifting `anneal/src/descriptor_space/pullback.rs`, also used by `rgsaddle` descriptor-space NEB)
//! - Active-atom SOAP deviation detector (median spectrum + Wilson-Hilferty split-MAD outlier test
//!   + Parseval norm channel, lifting `amsel/src/soap_deviation.rs`)
//! - Pooled DECAF leader clustering in descriptor space (lifting `anneal/src/decaf.rs`).

use crate::error::DescError;
use ndarray::{Array1, Array2, ArrayView1, ArrayView2};
use serde::{Deserialize, Serialize};

const CONSTRAINT_EPS: f64 = 1e-12;

/// Numerical parameters for one constrained regularized pullback.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct PullbackConfig {
    /// Positive Tikhonov damping parameter \(\lambda\).
    pub damping: f64,
    /// Largest accepted dimensionless step norm `||dx|| / length_scale`.
    pub trust_radius: f64,
    /// Canonical length scale (e.g. `1.0` Angstrom).
    pub length_scale: f64,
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
    if !config.damping.is_finite() || config.damping <= 0.0 {
        return Err(DescError::InvalidConfig(
            "pullback damping must be finite and positive".into(),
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

    let req_norm = desired
        .iter()
        .zip(weights.iter())
        .map(|(&dp, &w)| w * dp * dp)
        .sum::<f64>()
        .sqrt();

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

    // Orthonormalize forbidden_rows via modified Gram-Schmidt, then form nullspace basis Z (n_dof x k_free).
    let mut q_forb: Vec<Vec<f64>> = Vec::new();
    for mut v in forbidden_rows {
        for q in &q_forb {
            let dot: f64 = v.iter().zip(q.iter()).map(|(a, b)| a * b).sum();
            for (vi, qi) in v.iter_mut().zip(q.iter()) {
                *vi -= dot * qi;
            }
        }
        let nrm = v.iter().map(|x| x * x).sum::<f64>().sqrt();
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
            let dot: f64 = e.iter().zip(z.iter()).map(|(a, b)| a * b).sum();
            for (ei, zi) in e.iter_mut().zip(z.iter()) {
                *ei -= dot * zi;
            }
        }
        let nrm = e.iter().map(|x| x * x).sum::<f64>().sqrt();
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

    // Reduced Jacobian J_z = J * Z (d x k)
    let mut jz = Array2::<f64>::zeros((d, k));
    for r in 0..d {
        for col in 0..k {
            let mut acc = 0.0;
            let zb = &z_basis[col];
            for m in 0..n_dof {
                acc += jacobian[[r, m]] * zb[m];
            }
            jz[[r, col]] = acc;
        }
    }

    // Normal equations: A = J_z^T W J_z + lambda I_k, rhs = J_z^T W desired
    // Uses calibrated Strassen-Winograd fast GEMM (with exact power-of-two prescaling)
    // automatically for large problems and faer SIMD leaf GEMM below the crossover.
    let gram = crate::fast_gemm::weighted_gram(
        jz.view(),
        weights,
        crate::fast_gemm::MatmulBackend::default(),
    )?;
    let mut a_mat = vec![0.0; k * k];
    for i in 0..k {
        for j in 0..k {
            a_mat[i * k + j] = gram[[i, j]];
        }
        a_mat[i * k + i] += config.damping;
    }
    let mut rhs = vec![0.0; k];
    for r in 0..d {
        let w_dp = weights[r] * desired[r];
        for i in 0..k {
            rhs[i] += jz[[r, i]] * w_dp;
        }
    }

    let mut y = solve_spd(k, &a_mat, &rhs);
    if y.is_err() {
        // Floating-point loss of SPD when ||J^T W J|| >> config.damping (e.g. close atomic pairs).
        let mean_diag = (0..k).map(|i| gram[[i, i]].abs()).sum::<f64>() / (k as f64);
        let base_bump = (mean_diag * 1e-10).max(config.damping);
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

    let step_norm = step.iter().map(|x| x * x).sum::<f64>().sqrt();
    let max_step = config.trust_radius * config.length_scale;
    let mut clipped = false;
    if step_norm > max_step && step_norm > 0.0 {
        let s = max_step / step_norm;
        step.mapv_inplace(|v| v * s);
        clipped = true;
    }

    // Residual ||W^{1/2}(J dx - desired)||
    let mut res2 = 0.0;
    for r in 0..d {
        let mut pred = 0.0;
        for m in 0..n_dof {
            pred += jacobian[[r, m]] * step[m];
        }
        let diff = pred - desired[r];
        res2 += weights[r] * diff * diff;
    }

    Ok(PullbackResult {
        step,
        requested_weighted_norm: req_norm,
        realized_weighted_residual: res2.sqrt(),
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

    // 2. Squared Euclidean deviation from median spectrum
    let mut deviations = vec![0.0; n];
    for i in 0..n {
        let mut s2 = 0.0;
        for f in 0..d {
            let diff = per_atom[[i, f]] - median[f];
            s2 += diff * diff;
        }
        deviations[i] = s2;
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
    let scale = (1.4826 * upper_mad).max(1e-12);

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
            let mut d2 = 0.0;
            for (a, b) in row.iter().zip(center.iter()) {
                let diff = a - b;
                d2 += diff * diff;
            }
            if d2 <= best_d2 {
                best_d2 = d2;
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
}
