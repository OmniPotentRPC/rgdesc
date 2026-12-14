//! Optional LLVM Enzyme automatic differentiation (`std::autodiff`) backend.
//!
//! When built on an Enzyme-enabled nightly Rust toolchain with
//! `RUSTFLAGS="-Z autodiff=Enable" cargo build --features enzyme`, this module
//! exposes reverse-mode (`autodiff_reverse`) and forward-mode (`autodiff_forward`)
//! LLVM IR differentiation hooks for composite descriptor objectives, custom
//! collective variables, and differential verification against hand-derived
//! analytic Jacobians.
//!
//! On stable Rust (default features), `is_enzyme_enabled()` returns `false` and
//! `rgdesc-core` uses its hand-derived analytic Jacobians with zero nightly or
//! LLVM plugin requirement.

/// Returns `true` when compiled with the `enzyme` feature enabled.
#[inline]
pub const fn is_enzyme_enabled() -> bool {
    cfg!(feature = "enzyme")
}

/// Scalar potential / descriptor-distance kernel suitable for LLVM Enzyme reverse-mode AD.
///
/// Computes \(L(\mathbf{r}) = \frac{1}{2} \sum_{i < j} w_{ij} (1/r_{ij} - q_{ij}^{\mathrm{ref}})^2\).
#[inline]
pub fn pairwise_invdist_loss(pos: &[f64], ref_invd: &[f64], weights: &[f64]) -> f64 {
    let n = pos.len() / 3;
    let mut loss = 0.0;
    let mut idx = 0usize;
    for i in 0..n {
        let (xi, yi, zi) = (pos[3 * i], pos[3 * i + 1], pos[3 * i + 2]);
        for j in (i + 1)..n {
            let dx = pos[3 * j] - xi;
            let dy = pos[3 * j + 1] - yi;
            let dz = pos[3 * j + 2] - zi;
            let inv_r = 1.0 / (dx * dx + dy * dy + dz * dz + 1e-18).sqrt();
            let diff = inv_r - ref_invd[idx];
            loss += 0.5 * weights[idx] * diff * diff;
            idx += 1;
        }
    }
    loss
}

/// Analytic gradient of `pairwise_invdist_loss` (also serves as differential reference
/// when Enzyme reverse-mode AD is enabled).
pub fn pairwise_invdist_loss_grad(
    pos: &[f64],
    ref_invd: &[f64],
    weights: &[f64],
    grad_out: &mut [f64],
) -> f64 {
    grad_out.fill(0.0);
    let n = pos.len() / 3;
    let mut loss = 0.0;
    let mut idx = 0usize;
    for i in 0..n {
        let (xi, yi, zi) = (pos[3 * i], pos[3 * i + 1], pos[3 * i + 2]);
        for j in (i + 1)..n {
            let dx = pos[3 * j] - xi;
            let dy = pos[3 * j + 1] - yi;
            let dz = pos[3 * j + 2] - zi;
            let r2 = dx * dx + dy * dy + dz * dz + 1e-18;
            let inv_r = 1.0 / r2.sqrt();
            let diff = inv_r - ref_invd[idx];
            let w = weights[idx];
            loss += 0.5 * w * diff * diff;
            let coeff = -w * diff * inv_r / r2;
            let gx = coeff * dx;
            let gy = coeff * dy;
            let gz = coeff * dz;
            grad_out[3 * j] += gx;
            grad_out[3 * j + 1] += gy;
            grad_out[3 * j + 2] += gz;
            grad_out[3 * i] -= gx;
            grad_out[3 * i + 1] -= gy;
            grad_out[3 * i + 2] -= gz;
            idx += 1;
        }
    }
    loss
}

#[cfg(feature = "enzyme")]
pub mod autodiff_kernels {
    use std::autodiff::autodiff_reverse;

    /// LLVM Enzyme reverse-mode differentiated `pairwise_invdist_loss`.
    #[autodiff_reverse(
        d_pairwise_invdist_loss,
        Duplicated,
        Const,
        Const,
        Active
    )]
    pub fn pairwise_invdist_loss_ad(pos: &[f64], ref_invd: &[f64], weights: &[f64]) -> f64 {
        super::pairwise_invdist_loss(pos, ref_invd, weights)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn analytic_pairwise_invdist_grad_matches_fd() {
        let pos = [0.0, 0.0, 0.0, 1.2, 0.3, -0.4, -0.7, 1.5, 0.8];
        let ref_invd = [0.7, 0.5, 0.6];
        let weights = [1.0, 2.5, 0.8];
        let mut grad = [0.0; 9];
        let _ = pairwise_invdist_loss_grad(&pos, &ref_invd, &weights, &mut grad);
        let h = 1e-6;
        for i in 0..9 {
            let mut p = pos;
            p[i] += h;
            let lp = pairwise_invdist_loss(&p, &ref_invd, &weights);
            p[i] -= 2.0 * h;
            let lm = pairwise_invdist_loss(&p, &ref_invd, &weights);
            let fd = (lp - lm) / (2.0 * h);
            assert!((grad[i] - fd).abs() < 1e-8, "i={i}: {} vs {fd}", grad[i]);
        }
    }

    #[cfg(feature = "enzyme")]
    #[test]
    fn enzyme_reverse_matches_analytic_grad() {
        let pos = [0.0, 0.0, 0.0, 1.2, 0.3, -0.4, -0.7, 1.5, 0.8];
        let ref_invd = [0.7, 0.5, 0.6];
        let weights = [1.0, 2.5, 0.8];
        let mut grad_analytic = [0.0; 9];
        let l_ref = pairwise_invdist_loss_grad(&pos, &ref_invd, &weights, &mut grad_analytic);
        let mut grad_enzyme = [0.0; 9];
        let l_ad = autodiff_kernels::d_pairwise_invdist_loss(
            &pos,
            &mut grad_enzyme,
            &ref_invd,
            &weights,
            1.0,
        );
        assert!((l_ref - l_ad).abs() < 1e-12);
        for i in 0..9 {
            assert!(
                (grad_analytic[i] - grad_enzyme[i]).abs() < 1e-12,
                "Enzyme mismatch at {i}: {} vs {}",
                grad_analytic[i],
                grad_enzyme[i]
            );
        }
    }
}
