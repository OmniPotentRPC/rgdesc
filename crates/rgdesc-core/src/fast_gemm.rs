//! Fast sub-cubic Strassen-Winograd matrix multiplication with exact dyadic (power-of-two)
//! prescaling layered over `faer`'s SIMD leaf GEMM.
//!
//! Designed for large descriptor Gram matrices \(G = J^T W J\), batch kernel matrices
//! \(K = X X^T\), and multi-species contractions where problem dimensions exceed the
//! hardware crossover threshold. Exact power-of-two row/column prescaling preserves
//! mantissa bits while bounding Winograd cancellation error on ill-scaled descriptor blocks
//! (cf. mixed fast-scheme planners over vendor GEMM, 2026).

use crate::error::DescError;
use ndarray::{Array2, ArrayView2};

/// Default dimension crossover shared between Strassen-Winograd recursion
/// (`MatmulBackend::default`) and the compensated-Gram fast path in
/// `crate::analysis` (`COMPENSATED_GRAM_MAX_K`).
///
/// At or below this threshold, leaf GEMM (`faer` SIMD) and 106-bit compensated
/// `rgsafemath_core::dot2` avoid recursion overhead and cancellation on stiff
/// Jacobians; above it, recursive Strassen-Winograd engages.
pub(crate) const STRASSEN_CROSSOVER: usize = 128;

/// Matrix multiplication backend selection.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MatmulBackend {
    /// Standard cubic SIMD GEMM (`faer` when enabled, blocked scalar fallback otherwise).
    Standard,
    /// Recursive Strassen-Winograd \(\langle 2\times 2\times 2:7\rangle\) over leaf GEMM.
    StrassenWinograd {
        /// Switch to leaf GEMM once `min(m, k, n) <= crossover`.
        crossover: usize,
        /// Maximum recursion depth (limits error amplification \(O(u \cdot c^d)\)).
        max_depth: usize,
        /// Apply exact power-of-two (`ldexp`) row/col balancing before recursion.
        power_of_two_prescale: bool,
    },
}

impl Default for MatmulBackend {
    fn default() -> Self {
        Self::StrassenWinograd {
            crossover: STRASSEN_CROSSOVER,
            max_depth: 3,
            power_of_two_prescale: true,
        }
    }
}

/// Multiply dense matrices `C = A * B` (`A: [m, k]`, `B: [k, n]`) using the selected backend.
pub fn fast_matmul(
    a: ArrayView2<'_, f64>,
    b: ArrayView2<'_, f64>,
    backend: MatmulBackend,
) -> Result<Array2<f64>, DescError> {
    let (m, k) = a.dim();
    let (kb, n) = b.dim();
    if k != kb {
        return Err(DescError::DimensionMismatch {
            expected: k,
            got: kb,
        });
    }
    if m == 0 || k == 0 || n == 0 {
        return Ok(Array2::zeros((m, n)));
    }

    match backend {
        MatmulBackend::Standard => Ok(leaf_gemm(a, b)),
        MatmulBackend::StrassenWinograd {
            crossover,
            max_depth,
            power_of_two_prescale,
        } => {
            if max_depth == 0 || m.min(k).min(n) <= crossover.max(2) {
                return Ok(leaf_gemm(a, b));
            }
            if power_of_two_prescale {
                let (a_scaled, row_shifts) = prescale_rows_pow2(a);
                let (b_scaled, col_shifts) = prescale_cols_pow2(b);
                let mut c = strassen_winograd_rec(
                    a_scaled.view(),
                    b_scaled.view(),
                    crossover.max(2),
                    max_depth,
                );
                // Exact unscaling by 2^(row_shift[i] + col_shift[j]) — zero mantissa rounding!
                for i in 0..m {
                    let rs = row_shifts[i];
                    for j in 0..n {
                        c[[i, j]] = libm::ldexp(c[[i, j]], rs + col_shifts[j]);
                    }
                }
                Ok(c)
            } else {
                Ok(strassen_winograd_rec(a, b, crossover.max(2), max_depth))
            }
        }
    }
}

/// Compute symmetric weighted Gram matrix `G = J^T * diag(w) * J` (`[n_dof, n_dof]`)
/// using `fast_matmul` (automatically engaging Strassen-Winograd when large).
pub fn weighted_gram(
    j: ArrayView2<'_, f64>,
    weights: ndarray::ArrayView1<'_, f64>,
    backend: MatmulBackend,
) -> Result<Array2<f64>, DescError> {
    let (d, n_dof) = j.dim();
    if weights.len() != d {
        return Err(DescError::DimensionMismatch {
            expected: d,
            got: weights.len(),
        });
    }
    let mut wj = Array2::<f64>::zeros((d, n_dof));
    for r in 0..d {
        let wr = weights[r];
        for c in 0..n_dof {
            wj[[r, c]] = wr * j[[r, c]];
        }
    }
    fast_matmul(j.t(), wj.view(), backend)
}

/// Exact power-of-two row balancing: scale each non-zero row by `2^{-e}` so max abs lies in `[0.5, 1)`.
fn prescale_rows_pow2(a: ArrayView2<'_, f64>) -> (Array2<f64>, Vec<i32>) {
    let (m, k) = a.dim();
    let mut out = Array2::<f64>::zeros((m, k));
    let mut shifts = vec![0i32; m];
    for i in 0..m {
        let mut mx = 0.0f64;
        for j in 0..k {
            mx = mx.max(a[[i, j]].abs());
        }
        if mx > 0.0 && mx.is_finite() {
            let (_, exp) = libm::frexp(mx);
            shifts[i] = exp;
            for j in 0..k {
                out[[i, j]] = libm::ldexp(a[[i, j]], -exp);
            }
        }
    }
    (out, shifts)
}

/// Exact power-of-two column balancing: scale each non-zero column by `2^{-e}` so max abs lies in `[0.5, 1)`.
fn prescale_cols_pow2(b: ArrayView2<'_, f64>) -> (Array2<f64>, Vec<i32>) {
    let (k, n) = b.dim();
    let mut out = Array2::<f64>::zeros((k, n));
    let mut shifts = vec![0i32; n];
    for j in 0..n {
        let mut mx = 0.0f64;
        for i in 0..k {
            mx = mx.max(b[[i, j]].abs());
        }
        if mx > 0.0 && mx.is_finite() {
            let (_, exp) = libm::frexp(mx);
            shifts[j] = exp;
            for i in 0..k {
                out[[i, j]] = libm::ldexp(b[[i, j]], -exp);
            }
        }
    }
    (out, shifts)
}

/// Strassen-Winograd 7-product recursion (15 additions, dynamic even-peeling for odd dimensions).
fn strassen_winograd_rec(
    a: ArrayView2<'_, f64>,
    b: ArrayView2<'_, f64>,
    crossover: usize,
    depth: usize,
) -> Array2<f64> {
    let (m, k) = a.dim();
    let (_, n) = b.dim();
    if depth == 0 || m.min(k).min(n) <= crossover {
        return leaf_gemm(a, b);
    }

    // Peel 1-row/1-col remainders cleanly when any dimension is odd (zero padding waste!)
    let m2 = m / 2;
    let k2 = k / 2;
    let n2 = n / 2;
    let m_even = 2 * m2;
    let k_even = 2 * k2;
    let n_even = 2 * n2;

    let a11 = a.slice(ndarray::s![0..m2, 0..k2]);
    let a12 = a.slice(ndarray::s![0..m2, k2..k_even]);
    let a21 = a.slice(ndarray::s![m2..m_even, 0..k2]);
    let a22 = a.slice(ndarray::s![m2..m_even, k2..k_even]);

    let b11 = b.slice(ndarray::s![0..k2, 0..n2]);
    let b12 = b.slice(ndarray::s![0..k2, n2..n_even]);
    let b21 = b.slice(ndarray::s![k2..k_even, 0..n2]);
    let b22 = b.slice(ndarray::s![k2..k_even, n2..n_even]);

    // Winograd schedule (7 recursive multiplies, 15 matrix adds):
    let s1 = &a21 + &a22;
    let s2 = &s1 - &a11;
    let s3 = &a11 - &a21;
    let s4 = &a12 - &s2;

    let t1 = &b12 - &b11;
    let t2 = &b22 - &t1;
    let t3 = &b22 - &b12;
    let t4 = &t2 - &b21;

    let next_d = depth - 1;
    let p1 = strassen_winograd_rec(a11, b11, crossover, next_d);
    let p2 = strassen_winograd_rec(a12, b21, crossover, next_d);
    let p3 = strassen_winograd_rec(s4.view(), b22, crossover, next_d);
    let p4 = strassen_winograd_rec(a22, t4.view(), crossover, next_d);
    let p5 = strassen_winograd_rec(s1.view(), t1.view(), crossover, next_d);
    let p6 = strassen_winograd_rec(s2.view(), t2.view(), crossover, next_d);
    let p7 = strassen_winograd_rec(s3.view(), t3.view(), crossover, next_d);

    let u1 = &p1 + &p2;
    let u2 = &p1 + &p6;
    let u3 = &u2 + &p7;
    let u4 = &u2 + &p5;
    let u5 = &u4 + &p3;
    let u6 = &u3 - &p4;
    let u7 = &u3 + &p5;

    let mut c = Array2::<f64>::zeros((m, n));
    c.slice_mut(ndarray::s![0..m2, 0..n2]).assign(&u1);
    c.slice_mut(ndarray::s![0..m2, n2..n_even]).assign(&u5);
    c.slice_mut(ndarray::s![m2..m_even, 0..n2]).assign(&u6);
    c.slice_mut(ndarray::s![m2..m_even, n2..n_even]).assign(&u7);

    // Odd k remainder: C[0..m_even, 0..n_even] += a[0..m_even, k_even] * b[k_even, 0..n_even]
    if k_even < k {
        for i in 0..m_even {
            let aik = a[[i, k_even]];
            for j in 0..n_even {
                c[[i, j]] += aik * b[[k_even, j]];
            }
        }
    }
    // Odd m remainder row: C[m_even, 0..n] = a[m_even, 0..k] * b[0..k, 0..n]
    if m_even < m {
        for j in 0..n {
            let mut acc = 0.0;
            for p in 0..k {
                acc += a[[m_even, p]] * b[[p, j]];
            }
            c[[m_even, j]] = acc;
        }
    }
    // Odd n remainder col: C[0..m_even, n_even] = a[0..m_even, 0..k] * b[0..k, n_even]
    if n_even < n {
        for i in 0..m_even {
            let mut acc = 0.0;
            for p in 0..k {
                acc += a[[i, p]] * b[[p, n_even]];
            }
            c[[i, n_even]] = acc;
        }
    }

    c
}

/// High-performance leaf GEMM (`faer` SIMD matmul when enabled, cache-blocked fallback otherwise).
fn leaf_gemm(a: ArrayView2<'_, f64>, b: ArrayView2<'_, f64>) -> Array2<f64> {
    let (m, k) = a.dim();
    let (_, n) = b.dim();
    #[cfg(feature = "faer")]
    {
        use faer::{Accum, Mat, Par};
        let fa = Mat::from_fn(m, k, |i, j| a[[i, j]]);
        let fb = Mat::from_fn(k, n, |i, j| b[[i, j]]);
        let mut fc = Mat::<f64>::zeros(m, n);
        faer::linalg::matmul::matmul(
            fc.as_mut(),
            Accum::Replace,
            fa.as_ref(),
            fb.as_ref(),
            1.0,
            Par::Seq,
        );
        Array2::from_shape_fn((m, n), |(i, j)| fc[(i, j)])
    }
    #[cfg(not(feature = "faer"))]
    {
        let mut c = Array2::<f64>::zeros((m, n));
        for i in 0..m {
            for p in 0..k {
                let aip = a[[i, p]];
                if aip != 0.0 {
                    for j in 0..n {
                        c[[i, j]] += aip * b[[p, j]];
                    }
                }
            }
        }
        c
    }
}

#[cfg(test)]
#[allow(clippy::disallowed_methods)]
mod tests {
    use super::*;

    #[test]
    fn strassen_winograd_matches_exact_gemm_including_odd_and_ill_scaled() {
        // Test odd dimensions (67 x 53) * (53 x 71) with 10^8 dynamic range across rows/cols!
        let (m, k, n) = (67, 53, 71);
        let a = Array2::from_shape_fn((m, k), |(i, j)| {
            let scale = if i % 7 == 0 { 1e6 } else { 1e-2 };
            scale * (((i * 13 + j * 7) as f64).sin())
        });
        let b = Array2::from_shape_fn((k, n), |(i, j)| {
            let scale = if j % 5 == 0 { 1e-4 } else { 1e3 };
            scale * (((i * 5 + j * 11) as f64).cos())
        });

        let c_ref = fast_matmul(a.view(), b.view(), MatmulBackend::Standard).unwrap();
        let c_sw = fast_matmul(
            a.view(),
            b.view(),
            MatmulBackend::StrassenWinograd {
                crossover: 16,
                max_depth: 3,
                power_of_two_prescale: true,
            },
        )
        .unwrap();

        let mut max_rel = 0.0f64;
        for i in 0..m {
            for j in 0..n {
                let diff = (c_sw[[i, j]] - c_ref[[i, j]]).abs();
                let denom = c_ref[[i, j]].abs().max(1.0);
                max_rel = max_rel.max(diff / denom);
            }
        }
        assert!(
            max_rel < 1e-11,
            "Strassen-Winograd with dyadic prescaling exceeded 1e-11 rel error: {max_rel}"
        );
    }
}
