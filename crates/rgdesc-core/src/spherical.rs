//! Real orthonormal Cartesian spherical harmonics, smooth cutoffs, and radial bases
//! with exact analytic Cartesian gradients.
//!
//! Uses homogeneous solid harmonics \(R_{lm}(\mathbf{r}) = r^l Y_{lm}(\hat{r})\)
//! so both \(Y_{lm}\) and \(\nabla_{\mathbf{r}} Y_{lm}\) are completely free of
//! polar coordinate singularities at \(x = y = 0, z = \pm r\).

use crate::error::DescError;
use serde::{Deserialize, Serialize};
use std::f64::consts::{FRAC_1_SQRT_2, PI, SQRT_2};

/// Index into packed `(l, m)` storage: `l * l + (m + l)` for `0 <= l <= l_max`, `-l <= m <= l`.
#[inline]
pub fn lm_index(l: usize, m: isize) -> usize {
    l * l + (m + l as isize) as usize
}

/// Number of real spherical harmonic components up to `l_max`: `(l_max + 1)^2`.
#[inline]
pub fn n_lm(l_max: usize) -> usize {
    (l_max + 1) * (l_max + 1)
}

/// Compute real orthonormal spherical harmonics \(Y_{lm}(\hat{r})\) and their
/// exact Cartesian gradients \(\nabla_{\mathbf{r}} Y_{lm}(\hat{r})\) for `0 <= l <= l_max`.
///
/// Convention: real spherical harmonics orthonormal on the unit sphere
/// (\(\int Y_{lm} Y_{l'm'} d\Omega = \delta_{ll'}\delta_{mm'}\)), matching `featomic`
/// and `sphericart` (with Condon-Shortley phase excluded in the real basis:
/// \(Y_{l,0} = \sqrt{\frac{2l+1}{4\pi}} P_l(\cos\theta)\),
/// \(Y_{l,m>0} = \sqrt{2} N_{lm} P_l^m(\cos\theta)\cos(m\phi)\),
/// \(Y_{l,m<0} = \sqrt{2} N_{l|m|} P_l^{|m|}(\cos\theta)\sin(|m|\phi)\)).
///
/// Output buffers `ylm` and `dylm` (`[n_lm]`) must have length `(l_max + 1)^2`.
pub fn real_spherical_harmonics_and_grad(
    vec: [f64; 3],
    l_max: usize,
    ylm: &mut [f64],
    dylm: &mut [[f64; 3]],
) {
    let total = n_lm(l_max);
    debug_assert_eq!(ylm.len(), total);
    debug_assert_eq!(dylm.len(), total);

    let x = vec[0];
    let y = vec[1];
    let z = vec[2];
    let r2 = x * x + y * y + z * z;
    let r = r2.sqrt();

    let inv_sqrt_4pi = 1.0 / (4.0 * PI).sqrt();
    ylm[0] = inv_sqrt_4pi;
    dylm[0] = [0.0, 0.0, 0.0];
    if l_max == 0 || r == 0.0 {
        for k in 1..total {
            ylm[k] = 0.0;
            dylm[k] = [0.0, 0.0, 0.0];
        }
        return;
    }

    // Work on unit vector u = vec / r to keep polynomial magnitudes O(1),
    // compute homogeneous solid harmonics Q_{lm}(u) = Y_{lm}(u) and their
    // polynomial gradients g = grad_u Q_{lm}(u), then project to the unit sphere:
    //   grad_r Y_{lm}(r / |r|) = (g - (g . u) u) / r
    // Because Q_{lm} is homogeneous of degree l in u, (g . u) = l * Q_{lm}(u)!
    let inv_r = 1.0 / r;
    let ux = x * inv_r;
    let uy = y * inv_r;
    let uz = z * inv_r;

    // Unnormalized real solid harmonics S_{l,m}(u) where:
    //   S_{0,0} = 1
    //   S_{l,m} = r^l P_l^m(cos theta) cos(m phi)   (m >= 0, positive Ferrer P_l^m without (-1)^m)
    //   S_{l,-m} = r^l P_l^m(cos theta) sin(m phi)  (m > 0)
    // evaluated at |u| = 1 along with exact partial derivatives wrt (ux, uy, uz) of
    // the homogeneous degree-l polynomial S_{l,m}(ux, uy, uz)!
    let mut s = vec![0.0f64; total];
    let mut ds = vec![[0.0f64; 3]; total];

    s[0] = 1.0;
    ds[0] = [0.0, 0.0, 0.0];

    // 1. Sectoral harmonics (m = l and m = -l) via:
    //    S_{l, l}  = (2l - 1) * (ux * S_{l-1, l-1} - uy * S_{l-1, -(l-1)})
    //    S_{l, -l} = (2l - 1) * (uy * S_{l-1, l-1} + ux * S_{l-1, -(l-1)})
    for l in 1..=l_max {
        let f = (2 * l - 1) as f64;
        if l == 1 {
            s[lm_index(1, 1)] = ux;
            ds[lm_index(1, 1)] = [1.0, 0.0, 0.0];
            s[lm_index(1, -1)] = uy;
            ds[lm_index(1, -1)] = [0.0, 1.0, 0.0];
        } else {
            let sp = s[lm_index(l - 1, (l - 1) as isize)];
            let sm = s[lm_index(l - 1, -((l - 1) as isize))];
            let dsp = ds[lm_index(l - 1, (l - 1) as isize)];
            let dsm = ds[lm_index(l - 1, -((l - 1) as isize))];

            let idx_p = lm_index(l, l as isize);
            let idx_m = lm_index(l, -(l as isize));

            s[idx_p] = f * (ux * sp - uy * sm);
            ds[idx_p] = [
                f * (sp + ux * dsp[0] - uy * dsm[0]),
                f * (-sm + ux * dsp[1] - uy * dsm[1]),
                f * (ux * dsp[2] - uy * dsm[2]),
            ];

            s[idx_m] = f * (uy * sp + ux * sm);
            ds[idx_m] = [
                f * (sm + uy * dsp[0] + ux * dsm[0]),
                f * (sp + uy * dsp[1] + ux * dsm[1]),
                f * (uy * dsp[2] + ux * dsm[2]),
            ];
        }
    }

    // 2. Sub-sectoral harmonics (|m| = l - 1):
    //    S_{l, ±(l-1)} = (2l - 1) * uz * S_{l-1, ±(l-1)}
    for l in 1..=l_max {
        let f = (2 * l - 1) as f64;
        let m_abs = (l - 1) as isize;
        let signs: &[isize] = if m_abs == 0 { &[0] } else { &[-m_abs, m_abs] };
        for &m in signs {
            let prev = lm_index(l - 1, m);
            let cur = lm_index(l, m);
            s[cur] = f * uz * s[prev];
            ds[cur] = [
                f * uz * ds[prev][0],
                f * uz * ds[prev][1],
                f * (s[prev] + uz * ds[prev][2]),
            ];
        }
    }

    // 3. Remaining harmonics (0 <= |m| <= l - 2) via homogeneous three-term recurrence:
    //    (l - |m|) S_{l, m} = (2l - 1) uz S_{l-1, m} - (l + |m| - 1) (ux^2 + uy^2 + uz^2) S_{l-2, m}
    // Note that at |u|=1, u^2 = 1 and grad(u^2) = 2 u!
    for l in 2..=l_max {
        let c1 = (2 * l - 1) as f64;
        for m_abs in 0..=(l - 2) {
            let inv_denom = 1.0 / (l - m_abs) as f64;
            let c2 = (l + m_abs - 1) as f64;
            let m_i = m_abs as isize;
            let signs: &[isize] = if m_abs == 0 { &[0] } else { &[-m_i, m_i] };
            for &m in signs {
                let i1 = lm_index(l - 1, m);
                let i2 = lm_index(l - 2, m);
                let cur = lm_index(l, m);
                let s1 = s[i1];
                let s2 = s[i2];
                let ds1 = ds[i1];
                let ds2 = ds[i2];

                s[cur] = inv_denom * (c1 * uz * s1 - c2 * s2);
                ds[cur] = [
                    inv_denom * (c1 * uz * ds1[0] - c2 * (2.0 * ux * s2 + ds2[0])),
                    inv_denom * (c1 * uz * ds1[1] - c2 * (2.0 * uy * s2 + ds2[1])),
                    inv_denom * (c1 * (s1 + uz * ds1[2]) - c2 * (2.0 * uz * s2 + ds2[2])),
                ];
            }
        }
    }

    // 4. Normalize to orthonormal real Y_{lm} and project homogeneous gradient to sphere:
    //    N_{l,m} = sqrt( (2l+1)/(4 pi) * (l - |m|)! / (l + |m|)! ) * (sqrt(2) if m != 0 else 1)
    for l in 0..=l_max {
        let base_norm = ((2 * l + 1) as f64 / (4.0 * PI)).sqrt();
        let mut ratio = 1.0f64; // (l - m)! / (l + m)!
        for m_abs in 0..=l {
            if m_abs > 0 {
                ratio /= ((l + m_abs) * (l - m_abs + 1)) as f64;
            }
            let norm = if m_abs == 0 {
                base_norm
            } else {
                base_norm * SQRT_2 * ratio.sqrt()
            };
            let m_i = m_abs as isize;
            let signs: &[isize] = if m_abs == 0 { &[0] } else { &[-m_i, m_i] };
            for &m in signs {
                let idx = lm_index(l, m);
                let y_val = norm * s[idx];
                ylm[idx] = y_val;
                // Euler homogeneity: ds . u = l * s
                let lf = l as f64;
                let gx = norm * ds[idx][0] - lf * y_val * ux;
                let gy = norm * ds[idx][1] - lf * y_val * uy;
                let gz = norm * ds[idx][2] - lf * y_val * uz;
                dylm[idx] = [gx * inv_r, gy * inv_r, gz * inv_r];
            }
        }
    }
}

/// Smooth cutoff envelope options.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub enum CutoffSmoothing {
    /// Shifted cosine switching over `[cutoff - width, cutoff]` (matches `featomic`).
    ShiftedCosine { width: f64 },
    /// \(C^2\) quintic polynomial switching \(1 - 10 u^3 + 15 u^4 - 6 u^5\) over `[cutoff - width, cutoff]`.
    PolynomialC2 { width: f64 },
    /// Hard step cutoff (non-differentiable at `cutoff`).
    None,
}

impl CutoffSmoothing {
    /// Evaluate `(f_cut(r), df_cut/dr)` for `r >= 0` and cutoff radius `rc`.
    #[inline]
    pub fn eval_and_deriv(self, r: f64, rc: f64) -> (f64, f64) {
        if r >= rc {
            return (0.0, 0.0);
        }
        match self {
            CutoffSmoothing::None => (1.0, 0.0),
            CutoffSmoothing::ShiftedCosine { width } => {
                if width <= 0.0 || r <= rc - width {
                    return (1.0, 0.0);
                }
                let u = (r - (rc - width)) / width; // in (0, 1)
                let val = 0.5 * (1.0 + (PI * u).cos());
                let deriv = -0.5 * (PI / width) * (PI * u).sin();
                (val, deriv)
            }
            CutoffSmoothing::PolynomialC2 { width } => {
                if width <= 0.0 || r <= rc - width {
                    return (1.0, 0.0);
                }
                let u = (r - (rc - width)) / width;
                let u2 = u * u;
                let u3 = u2 * u;
                let val = 1.0 - u3 * (10.0 - u * (15.0 - 6.0 * u));
                let deriv = (-30.0 * u2 * (1.0 - u) * (1.0 - u)) / width;
                (val, deriv)
            }
        }
    }
}

/// Radial basis choice for spherical expansions.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum RadialBasisKind {
    /// Orthonormalized Gaussian-Type Orbitals (matches `featomic` GTO basis).
    Gto,
    /// Shifted Chebyshev polynomials of the first kind on `[0, rc]`.
    Chebyshev,
    /// Normalized spherical Bessel basis `sqrt(2/rc) sin((n+1) pi r / rc) / r` regularized at `r=0`.
    SphericalBessel,
}

/// Precomputed radial basis evaluator for `g_n(r)` (or GTO radial integral `I_{nl}(r)`).
#[derive(Debug, Clone)]
pub struct RadialBasis {
    pub kind: RadialBasisKind,
    pub max_radial: usize,
    pub max_angular: usize,
    pub cutoff: f64,
    pub gaussian_width: f64,
    /// Gauss-Legendre quadrature nodes and weights on `[0, cutoff + 6*gaussian_width]` for GTO integral.
    gl_nodes: Vec<f64>,
    gl_weights: Vec<f64>,
    /// Precomputed orthonormalized GTO basis values `phi_n(r_q)` at quadrature nodes `r_q`,
    /// indexed `[n * n_quad + q]`.
    gto_quad_vals: Vec<f64>,
}

impl RadialBasis {
    /// Construct a radial basis for the specified parameters.
    pub fn new(
        kind: RadialBasisKind,
        max_radial: usize,
        max_angular: usize,
        cutoff: f64,
        gaussian_width: f64,
    ) -> Result<Self, DescError> {
        if max_radial == 0 {
            return Err(DescError::InvalidConfig(
                "max_radial must be at least 1".into(),
            ));
        }
        if !cutoff.is_finite() || cutoff <= 0.0 {
            return Err(DescError::InvalidConfig(
                "cutoff must be finite and positive".into(),
            ));
        }
        if !gaussian_width.is_finite() || gaussian_width <= 0.0 {
            return Err(DescError::InvalidConfig(
                "gaussian_width must be finite and positive".into(),
            ));
        }

        let mut gl_nodes = Vec::new();
        let mut gl_weights = Vec::new();
        let mut gto_quad_vals = Vec::new();

        if kind == RadialBasisKind::Gto {
            // Match featomic's GTO radial basis definition:
            //   sigma_n = max(sqrt(n), 1) * cutoff / max_radial
            //   alpha_n = 1 / (2 * sigma_n^2)
            //   R_n(r) = N_n * r^n * exp(-alpha_n * r^2)
            // with N_n = sqrt(2 / Gamma(n + 3/2)) * (2 * alpha_n)^((2n+3)/4)
            // and symmetric Löwdin orthogonalization S^{-1/2} on [0, infinity).
            let mut gto_alpha = Vec::with_capacity(max_radial);
            let mut gto_norm = Vec::with_capacity(max_radial);
            for n in 0..max_radial {
                let sigma = ((n as f64).sqrt().max(1.0)) * cutoff / (max_radial as f64);
                let alpha = 0.5 / (sigma * sigma);
                let log_gamma = libm::lgamma(n as f64 + 1.5);
                let norm = (2.0 / log_gamma.exp()).sqrt()
                    * (2.0 * alpha).powf((2 * n + 3) as f64 / 4.0);
                gto_alpha.push(alpha);
                gto_norm.push(norm);
            }

            // Analytical overlap matrix S_{nm} = int_0^inf r^2 R_n(r) R_m(r) dr
            let mut s_mat = vec![vec![0.0; max_radial]; max_radial];
            for n in 0..max_radial {
                for m in 0..max_radial {
                    let sum_a = gto_alpha[n] + gto_alpha[m];
                    let p = 0.5 * (n + m + 3) as f64;
                    let integral = 0.5 * libm::lgamma(p).exp() / sum_a.powf(p);
                    s_mat[n][m] = gto_norm[n] * gto_norm[m] * integral;
                }
            }
            let gto_ortho = symmetric_inv_sqrt(&s_mat)?;

            // High-accuracy Gauss-Legendre quadrature on [0, r_max] for the
            // exact radial Gaussian-density integral I_{nl}(r).
            let r_max = cutoff + 6.0 * gaussian_width;
            let n_quad = 64usize;
            let (nodes, weights) = gauss_legendre(n_quad, 0.0, r_max);
            gto_quad_vals = vec![0.0; max_radial * n_quad];
            for q in 0..n_quad {
                let rq = nodes[q];
                let rq2 = rq * rq;
                let mut raw = vec![0.0; max_radial];
                let mut r_pow = 1.0;
                for n in 0..max_radial {
                    raw[n] = gto_norm[n] * r_pow * (-gto_alpha[n] * rq2).exp();
                    r_pow *= rq;
                }
                for n in 0..max_radial {
                    let mut acc = 0.0;
                    for m in 0..max_radial {
                        acc += gto_ortho[n][m] * raw[m];
                    }
                    gto_quad_vals[n * n_quad + q] = acc;
                }
            }
            gl_nodes = nodes;
            gl_weights = weights;
        }

        Ok(Self {
            kind,
            max_radial,
            max_angular,
            cutoff,
            gaussian_width,
            gl_nodes,
            gl_weights,
            gto_quad_vals,
        })
    }

    /// Evaluate the center-atom (`r = 0`) contribution to `c_{n, l=0, m=0}` (times `Y_{00}`
    /// handled by caller, i.e., returns `I_{n,0}(0)`).
    pub fn eval_center_contribution(&self, out: &mut [f64]) {
        debug_assert_eq!(out.len(), self.max_radial);
        match self.kind {
            RadialBasisKind::Gto => {
                // At r = 0, only l = 0 survives:
                // I_{n,0}(0) = 4 pi / (2 pi sigma^2)^(3/2) * int_0^inf r'^2 phi_n(r') exp(-r'^2/(2 sigma^2)) dr'
                // Note: featomic defines density rho(r') = 1/(pi sigma^2)^(3/2) exp(-|r'-r_ij|^2/(2 sigma^2))
                // Wait: normalized 3D Gaussian is (2 pi sigma^2)^(-3/2), and
                // expansion over solid angle yields 4 pi * i_l(r r' / sigma^2).
                let inv_2s2 = 0.5 / (self.gaussian_width * self.gaussian_width);
                let pref = 4.0 * PI / (2.0 * PI * self.gaussian_width * self.gaussian_width).powf(1.5);
                let nq = self.gl_nodes.len();
                for n in 0..self.max_radial {
                    let mut acc = 0.0;
                    let row = &self.gto_quad_vals[n * nq..(n + 1) * nq];
                    for q in 0..nq {
                        let rq = self.gl_nodes[q];
                        acc += self.gl_weights[q] * rq * rq * row[q] * (-inv_2s2 * rq * rq).exp();
                    }
                    out[n] = pref * acc;
                }
            }
            RadialBasisKind::Chebyshev => {
                // Smooth delta-like center weight evaluated at r = 0 (u = -1): T_n(-1) = (-1)^n
                for n in 0..self.max_radial {
                    out[n] = if n % 2 == 0 { 1.0 } else { -1.0 };
                }
            }
            RadialBasisKind::SphericalBessel => {
                let s = (2.0 / self.cutoff).sqrt();
                for n in 0..self.max_radial {
                    let kn = (n + 1) as f64 * PI / self.cutoff;
                    out[n] = s * kn;
                }
            }
        }
    }

    /// Evaluate radial weights `g[n * (l_max + 1) + l]` and their exact radial derivatives
    /// `dg[n * (l_max + 1) + l]` at pair distance `r > 0`.
    pub fn eval_and_deriv(&self, r: f64, g: &mut [f64], dg: &mut [f64]) {
        let nl = self.max_angular + 1;
        debug_assert_eq!(g.len(), self.max_radial * nl);
        debug_assert_eq!(dg.len(), self.max_radial * nl);

        match self.kind {
            RadialBasisKind::Gto => {
                // Exact Gaussian-density spherical integral:
                //   I_{n,l}(r) = 4 pi / (2 pi sigma^2)^(3/2)
                //                * int_0^inf r'^2 phi_n(r') exp(-(r - r')^2 / (2 sigma^2)) * [exp(-x) i_l(x)] dr'
                // where x = r r' / sigma^2, using exponentially scaled modified spherical Bessel
                // functions e^{-x} i_l(x) for complete overflow immunity at all x >= 0!
                let s2 = self.gaussian_width * self.gaussian_width;
                let inv_2s2 = 0.5 / s2;
                let inv_s2 = 1.0 / s2;
                let pref = 4.0 * PI / (2.0 * PI * s2).powf(1.5);
                let nq = self.gl_nodes.len();

                g.fill(0.0);
                dg.fill(0.0);

                let mut il_scaled = vec![0.0; nl];
                let mut dil_scaled = vec![0.0; nl];

                for q in 0..nq {
                    let rq = self.gl_nodes[q];
                    let dr = r - rq;
                    let env = (-inv_2s2 * dr * dr).exp();
                    if env < 1e-30 {
                        continue;
                    }
                    let x = r * rq * inv_s2;
                    scaled_mod_spherical_bessel_and_deriv(x, self.max_angular, &mut il_scaled, &mut dil_scaled);

                    // d/dr [ exp(-(r-rq)^2 / (2 s^2)) * (e^{-x} i_l(x)) ]
                    //   = exp(-(r-rq)^2/(2 s^2)) * [ -(r-rq)/s^2 * e^{-x} i_l(x) + (rq/s^2) * d/dx(e^{-x} i_l(x)) ]
                    let w_rq2 = self.gl_weights[q] * rq * rq * pref * env;
                    let d_env_factor = -dr * inv_s2;
                    let dx_dr = rq * inv_s2;

                    for n in 0..self.max_radial {
                        let phi_w = w_rq2 * self.gto_quad_vals[n * nq + q];
                        let base = n * nl;
                        for l in 0..nl {
                            let b = il_scaled[l];
                            let db = dil_scaled[l];
                            g[base + l] += phi_w * b;
                            dg[base + l] += phi_w * (d_env_factor * b + dx_dr * db);
                        }
                    }
                }
            }
            RadialBasisKind::Chebyshev => {
                // Shifted Chebyshev T_n(u) with u = 2 r / rc - 1, independent of l.
                let inv_rc = 1.0 / self.cutoff;
                let u = 2.0 * r * inv_rc - 1.0;
                let du_dr = 2.0 * inv_rc;

                let mut t = vec![0.0; self.max_radial];
                let mut dt = vec![0.0; self.max_radial];
                t[0] = 1.0;
                dt[0] = 0.0;
                if self.max_radial > 1 {
                    t[1] = u;
                    dt[1] = du_dr;
                }
                for n in 2..self.max_radial {
                    t[n] = 2.0 * u * t[n - 1] - t[n - 2];
                    dt[n] = 2.0 * du_dr * t[n - 1] + 2.0 * u * dt[n - 1] - dt[n - 2];
                }
                for n in 0..self.max_radial {
                    let base = n * nl;
                    for l in 0..nl {
                        g[base + l] = t[n];
                        dg[base + l] = dt[n];
                    }
                }
            }
            RadialBasisKind::SphericalBessel => {
                // g_n(r) = sqrt(2 / rc) * sin(k_n r) / r, k_n = (n+1) pi / rc
                let s = (2.0 / self.cutoff).sqrt();
                for n in 0..self.max_radial {
                    let kn = (n + 1) as f64 * PI / self.cutoff;
                    let kr = kn * r;
                    let (val, dval) = if kr.abs() < 1e-5 {
                        // Taylor series: sin(kr)/r = kn * (1 - kr^2/6 + kr^4/120)
                        let kr2 = kr * kr;
                        let v = s * kn * (1.0 - kr2 / 6.0 + kr2 * kr2 / 120.0);
                        let dv = s * kn * kn * kr * (-1.0 / 3.0 + kr2 / 30.0);
                        (v, dv)
                    } else {
                        let sn = kr.sin();
                        let cs = kr.cos();
                        let v = s * sn / r;
                        let dv = s * (kn * r * cs - sn) / (r * r);
                        (v, dv)
                    };
                    let base = n * nl;
                    for l in 0..nl {
                        g[base + l] = val;
                        dg[base + l] = dval;
                    }
                }
            }
        }
    }
}

/// Compute exponentially scaled modified spherical Bessel functions of the first kind:
/// `f_l(x) = exp(-x) * i_l(x)` and their derivatives `f'_l(x) = d/dx [exp(-x) * i_l(x)]`
/// for `0 <= l <= l_max` and `x >= 0`.
///
/// Uses Taylor series for small `x` and stable Miller downward recurrence for larger `x`.
pub fn scaled_mod_spherical_bessel_and_deriv(
    x: f64,
    l_max: usize,
    f: &mut [f64],
    df: &mut [f64],
) {
    let nl = l_max + 1;
    debug_assert_eq!(f.len(), nl);
    debug_assert_eq!(df.len(), nl);

    if x <= 1e-12 {
        f.fill(0.0);
        df.fill(0.0);
        f[0] = 1.0;
        df[0] = -1.0; // d/dx (e^-x * (1 + x^2/6)) at 0 = -1
        if l_max >= 1 {
            df[1] = 1.0 / 3.0; // i_1(x) ~ x/3
        }
        return;
    }

    if x < 0.5 {
        // Direct power series for i_l(x) = x^l / (2l+1)!! * sum_{k=0}^inf (x^2/2)^k / (k! (2l+3)(2l+5)...(2l+2k+1))
        let ex = (-x).exp();
        let half_x2 = 0.5 * x * x;
        let mut x_pow = 1.0;
        let mut dbl_fact = 1.0;
        for l in 0..=l_max {
            if l > 0 {
                x_pow *= x;
                dbl_fact *= (2 * l + 1) as f64;
            }
            let mut sum = 1.0;
            let mut term = 1.0;
            for k in 1..20 {
                term *= half_x2 / ((k as f64) * ((2 * l + 2 * k + 1) as f64));
                sum += term;
                if term.abs() < 1e-16 * sum.abs() {
                    break;
                }
            }
            f[l] = ex * (x_pow / dbl_fact) * sum;
        }
    } else {
        // Miller downward recurrence for i_l(x):
        //   i_{l-1}(x) = (2l + 1)/x * i_l(x) + i_{l+1}(x)
        // This is unconditionally stable downwards for all x > 0!
        let m_start = l_max + 25 + (x as usize).min(40);
        let mut next = 0.0f64;
        let mut curr = 1e-300f64;
        let mut vals = vec![0.0f64; nl];
        for k in (0..=m_start).rev() {
            if k <= l_max {
                vals[k] = curr;
            }
            if k == 0 {
                break;
            }
            let prev = ((2 * k + 1) as f64 / x) * curr + next;
            next = curr;
            curr = prev;
            // Rescale periodically to prevent overflow
            if curr > 1e150 {
                let scale = 1e-150;
                curr *= scale;
                next *= scale;
                for v in &mut vals {
                    *v *= scale;
                }
            }
        }
        // Normalize against exact f_0(x) = exp(-x) * sinh(x) / x = (1 - exp(-2x)) / (2x)
        let f0 = (1.0 - (-2.0 * x).exp()) / (2.0 * x);
        let ratio = f0 / vals[0];
        for l in 0..=l_max {
            f[l] = vals[l] * ratio;
        }
    }

    // Exact derivatives of f_l(x) = e^{-x} i_l(x):
    // Since i'_0(x) = i_1(x) and i'_l(x) = i_{l-1}(x) - (l+1)/x * i_l(x):
    //   f'_0(x) = f_1(x) - f_0(x)
    //   f'_l(x) = f_{l-1}(x) - (1 + (l+1)/x) * f_l(x)   for l >= 1
    if l_max == 0 {
        let f1 = if x < 0.5 {
            // Exact e^{-x} i_1(x)
            let ex = (-x).exp();
            ex * ((x.cosh() - x.sinh() / x) / x)
        } else {
            let e2 = (-2.0 * x).exp();
            ((1.0 + e2) * 0.5 - (1.0 - e2) / (2.0 * x)) / x
        };
        df[0] = f1 - f[0];
    } else {
        df[0] = f[1] - f[0];
        for l in 1..=l_max {
            df[l] = f[l - 1] - (1.0 + (l + 1) as f64 / x) * f[l];
        }
    }
}

/// Compute symmetric inverse square root `S^{-1/2}` of a small symmetric positive-definite matrix
/// via Jacobi eigendecomposition (zero external LAPACK dependency).
fn symmetric_inv_sqrt(a: &[Vec<f64>]) -> Result<Vec<Vec<f64>>, DescError> {
    let n = a.len();
    let mut m = a.to_vec();
    let mut v = vec![vec![0.0; n]; n];
    for i in 0..n {
        v[i][i] = 1.0;
    }

    for _ in 0..(100 * n * n).max(50) {
        let mut p = 0;
        let mut q = 1;
        let mut max_off = 0.0;
        for i in 0..n {
            for j in (i + 1)..n {
                let val = m[i][j].abs();
                if val > max_off {
                    max_off = val;
                    p = i;
                    q = j;
                }
            }
        }
        if max_off < 1e-15 {
            break;
        }
        let app = m[p][p];
        let aqq = m[q][q];
        let apq = m[p][q];
        let tau = (aqq - app) / (2.0 * apq);
        let t = if tau >= 0.0 {
            1.0 / (tau + (1.0 + tau * tau).sqrt())
        } else {
            -1.0 / (-tau + (1.0 + tau * tau).sqrt())
        };
        let c = 1.0 / (1.0 + t * t).sqrt();
        let s = t * c;

        m[p][p] = app - t * apq;
        m[q][q] = aqq + t * apq;
        m[p][q] = 0.0;
        m[q][p] = 0.0;

        for r in 0..n {
            if r != p && r != q {
                let mrp = m[r][p];
                let mrq = m[r][q];
                m[r][p] = c * mrp - s * mrq;
                m[p][r] = m[r][p];
                m[r][q] = s * mrp + c * mrq;
                m[q][r] = m[r][q];
            }
            let vrp = v[r][p];
            let vrq = v[r][q];
            v[r][p] = c * vrp - s * vrq;
            v[r][q] = s * vrp + c * vrq;
        }
    }

    let mut inv_sqrt_d = vec![0.0; n];
    for i in 0..n {
        if m[i][i] <= 1e-14 {
            return Err(DescError::LinearAlgebra(format!(
                "radial basis overlap matrix is not positive definite (eig[{i}] = {})",
                m[i][i]
            )));
        }
        inv_sqrt_d[i] = 1.0 / m[i][i].sqrt();
    }

    let mut out = vec![vec![0.0; n]; n];
    for i in 0..n {
        for j in 0..n {
            let mut acc = 0.0;
            for k in 0..n {
                acc += v[i][k] * inv_sqrt_d[k] * v[j][k];
            }
            out[i][j] = acc;
        }
    }
    Ok(out)
}

/// Gauss-Legendre quadrature nodes and weights on `[a, b]` via Golub-Welsch / Newton iteration.
fn gauss_legendre(n: usize, a: f64, b: f64) -> (Vec<f64>, Vec<f64>) {
    let mut nodes = vec![0.0; n];
    let mut weights = vec![0.0; n];
    let m = n.div_ceil(2);
    let xm = 0.5 * (b + a);
    let xl = 0.5 * (b - a);

    for i in 0..m {
        let mut z = (PI * ((i as f64) + 0.75) / ((n as f64) + 0.5)).cos();
        let mut pp;
        loop {
            let mut p1 = 1.0;
            let mut p2 = 0.0;
            for j in 1..=n {
                let p3 = p2;
                p2 = p1;
                p1 = ((2.0 * j as f64 - 1.0) * z * p2 - (j as f64 - 1.0) * p3) / (j as f64);
            }
            pp = (n as f64) * (z * p1 - p2) / (z * z - 1.0);
            let z1 = z;
            z = z1 - p1 / pp;
            if (z - z1).abs() < 1e-15 {
                break;
            }
        }
        nodes[i] = xm - xl * z;
        nodes[n - 1 - i] = xm + xl * z;
        let w = 2.0 * xl / ((1.0 - z * z) * pp * pp);
        weights[i] = w;
        weights[n - 1 - i] = w;
    }
    (nodes, weights)
}

/// Helper for complex-to-real conversion factor (`1 / sqrt(2)`).
#[inline]
pub const fn frac_1_sqrt_2() -> f64 {
    FRAC_1_SQRT_2
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ylm_orthonormality_and_fd_gradient() {
        let l_max = 6;
        let total = n_lm(l_max);
        let vec = [0.73, -1.19, 0.42];
        let mut ylm = vec![0.0; total];
        let mut dylm = vec![[0.0; 3]; total];
        real_spherical_harmonics_and_grad(vec, l_max, &mut ylm, &mut dylm);

        // Addition theorem: sum_{m=-l}^l Y_{lm}(u)^2 == (2l+1) / (4 pi)
        for l in 0..=l_max {
            let mut s = 0.0;
            for m in -(l as isize)..=(l as isize) {
                let v = ylm[lm_index(l, m)];
                s += v * v;
            }
            let expected = (2 * l + 1) as f64 / (4.0 * PI);
            assert!(
                (s - expected).abs() < 1e-12,
                "addition theorem failed at l={l}: got {s}, expected {expected}"
            );
        }

        // Central finite-difference check of grad Y_{lm} including polar vector!
        for test_vec in [vec, [0.0, 0.0, 1.5], [0.0, 0.0, -2.3], [1e-9, -1e-9, 1.2]] {
            real_spherical_harmonics_and_grad(test_vec, l_max, &mut ylm, &mut dylm);
            let h = 1e-6;
            for axis in 0..3 {
                let mut vp = test_vec;
                let mut vm = test_vec;
                vp[axis] += h;
                vm[axis] -= h;
                let mut yp = vec![0.0; total];
                let mut ym = vec![0.0; total];
                let mut dummy = vec![[0.0; 3]; total];
                real_spherical_harmonics_and_grad(vp, l_max, &mut yp, &mut dummy);
                real_spherical_harmonics_and_grad(vm, l_max, &mut ym, &mut dummy);
                for k in 0..total {
                    let fd = (yp[k] - ym[k]) / (2.0 * h);
                    let err = (dylm[k][axis] - fd).abs();
                    assert!(
                        err < 1e-7,
                        "Y_lm grad mismatch at vec={test_vec:?}, k={k}, axis={axis}: analytic={}, fd={fd}, err={err}",
                        dylm[k][axis]
                    );
                }
            }
        }
    }

    #[test]
    fn radial_basis_and_cutoff_fd() {
        for kind in [
            RadialBasisKind::Gto,
            RadialBasisKind::Chebyshev,
            RadialBasisKind::SphericalBessel,
        ] {
            let rb = RadialBasis::new(kind, 6, 4, 4.0, 0.35).unwrap();
            let nl = rb.max_angular + 1;
            let mut g = vec![0.0; rb.max_radial * nl];
            let mut dg = vec![0.0; rb.max_radial * nl];
            let r = 1.73;
            rb.eval_and_deriv(r, &mut g, &mut dg);

            let h = 1e-6;
            let mut gp = vec![0.0; rb.max_radial * nl];
            let mut gm = vec![0.0; rb.max_radial * nl];
            let mut dummy = vec![0.0; rb.max_radial * nl];
            rb.eval_and_deriv(r + h, &mut gp, &mut dummy);
            rb.eval_and_deriv(r - h, &mut gm, &mut dummy);
            for idx in 0..g.len() {
                let fd = (gp[idx] - gm[idx]) / (2.0 * h);
                let err = (dg[idx] - fd).abs();
                assert!(
                    err < 1e-6 * (1.0 + fd.abs()),
                    "radial deriv mismatch for {kind:?} at idx={idx}: analytic={}, fd={fd}",
                    dg[idx]
                );
            }
        }

        for smooth in [
            CutoffSmoothing::ShiftedCosine { width: 0.5 },
            CutoffSmoothing::PolynomialC2 { width: 0.5 },
        ] {
            let r = 3.72;
            let rc = 4.0;
            let (_, d) = smooth.eval_and_deriv(r, rc);
            let h = 1e-6;
            let (vp, _) = smooth.eval_and_deriv(r + h, rc);
            let (vm, _) = smooth.eval_and_deriv(r - h, rc);
            let fd = (vp - vm) / (2.0 * h);
            assert!((d - fd).abs() < 1e-8);
        }
    }
}
