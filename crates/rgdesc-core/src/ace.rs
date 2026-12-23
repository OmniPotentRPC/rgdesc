//! Atomic Cluster Expansion (ACE \(\nu=3\)) scalar bispectrum descriptor with exact
//! analytic Jacobians, matrix-free second-order derivatives (`D^2 B[u, v]` and
//! weighted Hessian-vector products `(D_v J)^T w`), and full periodic boundary condition support.
//!
//! Computes the rotationally invariant three-body contraction of the spherical expansion:
//! \[
//!   B_{n}^{l_1 l_2 l_3} = \sum_{m_1, m_2, m_3} \langle l_1 m_1, l_2 m_2 \mid l_3 m_3 \rangle
//!     \, C_{n l_1 m_1}\, C_{n l_2 m_2}\, C^*_{n l_3 m_3}
//! \]
//! using precomputed sparse Clebsch-Gordan / Wigner-3j coupling tables.

use crate::error::DescError;
use crate::neighbors::build_neighbor_list;
use crate::schema::{Aggregation, DescriptorSchema, Normalization};
use crate::soap::{aggregate_values, apply_norm_and_chain_jacobian, apply_norm_inplace};
use crate::spherical::{
    CutoffSmoothing, RadialBasis, RadialBasisKind, lm_index, n_lm,
    real_spherical_harmonics_and_grad, real_spherical_harmonics_and_grad_jet,
};
use crate::system::SystemView;
use crate::traits::Descriptor;
use ndarray::{Array2, ArrayViewMut2};
use rgsafemath_core::unit_roundoff;
use serde::{Deserialize, Serialize};
use std::f64::consts::SQRT_2;

/// Configuration for the ACE \(\nu=3\) bispectrum descriptor.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AceConfig {
    pub cutoff: f64,
    pub smoothing: CutoffSmoothing,
    pub gaussian_width: f64,
    pub max_radial: usize,
    pub max_angular: usize,
    pub radial_basis: RadialBasisKind,
    pub species_vocab: Vec<u32>,
    pub aggregation: Aggregation,
    pub normalization: Normalization,
}

impl Default for AceConfig {
    fn default() -> Self {
        Self {
            cutoff: 4.0,
            smoothing: CutoffSmoothing::ShiftedCosine { width: 0.5 },
            gaussian_width: 0.35,
            max_radial: 4,
            max_angular: 4,
            radial_basis: RadialBasisKind::Gto,
            species_vocab: Vec::new(),
            aggregation: Aggregation::SystemMean,
            normalization: Normalization::None,
        }
    }
}

/// Allowed even-parity `(l1, l2, l3)` with `l1 <= l2 <= l3` and `l3 <= l1 + l2`.
pub fn ace_triples(l_max: usize) -> Vec<(usize, usize, usize)> {
    let mut out = Vec::new();
    for l1 in 0..=l_max {
        for l2 in l1..=l_max {
            for l3 in l2..=l_max {
                if l3 <= l1 + l2 && (l1 + l2 + l3).is_multiple_of(2) {
                    out.push((l1, l2, l3));
                }
            }
        }
    }
    out
}

#[derive(Debug, Clone)]
struct CgEntry {
    m1: isize,
    m2: isize,
    m3: isize,
    coeff: f64,
}

/// Precomputed ACE \(\nu=3\) descriptor evaluator.
#[derive(Debug, Clone)]
pub struct AceDescriptor {
    config: AceConfig,
    basis: RadialBasis,
    schema: DescriptorSchema,
    n_species: usize,
    triples: Vec<(usize, usize, usize)>,
    cg_tables: Vec<Vec<CgEntry>>,
    d_atom: usize,
}

type PerAtomEvalWithGrad = (Array2<f64>, Option<Vec<Array2<f64>>>);

impl AceDescriptor {
    /// Return a reference to the underlying [`AceConfig`].
    pub fn config(&self) -> &AceConfig {
        &self.config
    }

    pub fn new(mut config: AceConfig) -> Result<Self, DescError> {
        if !config.cutoff.is_finite() || config.cutoff <= 0.0 {
            return Err(DescError::InvalidConfig(
                "ACE cutoff must be positive".into(),
            ));
        }
        if config.max_radial == 0 {
            return Err(DescError::InvalidConfig(
                "ACE max_radial must be >= 1".into(),
            ));
        }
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
        let triples = ace_triples(config.max_angular);
        let mut cg_tables = Vec::with_capacity(triples.len());
        for &(l1, l2, l3) in &triples {
            let mut entries = Vec::new();
            // Discard accidental zeros below the backward rounding bound of Racah's
            // alternating sum (at most l1 + l2 + l3 + 1 terms at unit roundoff u = 2^-53).
            let cg_zero_tol = (8 * (l1 + l2 + l3 + 1)) as f64 * unit_roundoff();
            for m1 in -(l1 as isize)..=(l1 as isize) {
                for m2 in -(l2 as isize)..=(l2 as isize) {
                    let m3 = m1 + m2;
                    if m3.abs() <= l3 as isize {
                        let c = cg(
                            l1 as i32, m1 as i32, l2 as i32, m2 as i32, l3 as i32, m3 as i32,
                        );
                        if c.abs() > cg_zero_tol {
                            entries.push(CgEntry {
                                m1,
                                m2,
                                m3,
                                coeff: c,
                            });
                        }
                    }
                }
            }
            cg_tables.push(entries);
        }

        let n_chan = n_species * config.max_radial;
        let d_atom = n_chan * triples.len();
        let params_json = serde_json::to_string(&config).unwrap_or_default();
        let schema = DescriptorSchema {
            family: "ace_nu3".into(),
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
            triples,
            cg_tables,
            d_atom,
        })
    }

    pub fn atom_dim(&self) -> usize {
        self.d_atom
    }

    fn species_slot(&self, z: u32) -> Result<usize, DescError> {
        if self.config.species_vocab.is_empty() {
            return Ok(0);
        }
        self.config
            .species_vocab
            .binary_search(&z)
            .map_err(|_| DescError::InvalidGeometry(format!("species Z={z} not in vocab")))
    }

    fn resolve_species_and_moving(
        &self,
        sys: &SystemView<'_>,
    ) -> Result<(Vec<usize>, Vec<Option<usize>>), DescError> {
        let n_atoms = sys.n_atoms();
        let mut atom_sp = vec![0usize; n_atoms];
        if !self.config.species_vocab.is_empty() {
            let sp = sys.species.ok_or_else(|| {
                DescError::InvalidGeometry("ACE with species_vocab requires species".into())
            })?;
            for i in 0..n_atoms {
                atom_sp[i] = self.species_slot(sp[i])?;
            }
        }
        let mut atom_to_mov: Vec<Option<usize>> = vec![None; n_atoms];
        let mut mc = 0usize;
        for i in 0..n_atoms {
            if sys.moving_mask.is_none_or(|m| m[i]) {
                atom_to_mov[i] = Some(mc);
                mc += 1;
            }
        }
        Ok((atom_sp, atom_to_mov))
    }

    fn eval_per_atom_and_grad(
        &self,
        sys: &SystemView<'_>,
        need_grad: bool,
    ) -> Result<PerAtomEvalWithGrad, DescError> {
        let n_atoms = sys.n_atoms();
        let n_mov = sys.n_moving();
        let n_dof = 3 * n_mov;
        let n_r = self.config.max_radial;
        let l_max = self.config.max_angular;
        let n_l = l_max + 1;
        let nlm = n_lm(l_max);
        let n_chan = self.n_species * n_r;

        let (atom_sp, atom_to_mov) = self.resolve_species_and_moving(sys)?;

        let nl = build_neighbor_list(sys, self.config.cutoff)?;
        let mut c_real = vec![vec![0.0f64; n_chan * nlm]; n_atoms];
        let mut pair_dc: Vec<Vec<[f64; 3]>> = if need_grad {
            vec![vec![[0.0; 3]; n_r * nlm]; nl.pairs.len()]
        } else {
            Vec::new()
        };

        let mut g = vec![0.0; n_r * n_l];
        let mut dg = vec![0.0; n_r * n_l];
        let mut ylm = vec![0.0; nlm];
        let mut dylm = vec![[0.0; 3]; nlm];

        for i in 0..n_atoms {
            let start = nl.offsets[i];
            let end = nl.offsets[i + 1];
            for p_idx in start..end {
                let p = nl.pairs[p_idx];
                let (fc, dfc) = self
                    .config
                    .smoothing
                    .eval_and_deriv(p.dist, self.config.cutoff);
                if fc == 0.0 && dfc == 0.0 {
                    continue;
                }
                self.basis.eval_and_deriv(p.dist, &mut g, &mut dg);
                real_spherical_harmonics_and_grad(p.vec, l_max, &mut ylm, &mut dylm);
                let sp_j = atom_sp[p.j];
                let inv_r = 1.0 / p.dist;
                let ur = [p.vec[0] * inv_r, p.vec[1] * inv_r, p.vec[2] * inv_r];
                for n in 0..n_r {
                    let chan = sp_j * n_r + n;
                    let c_base = chan * nlm;
                    let dc_base = n * nlm;
                    for l in 0..=l_max {
                        let rad = fc * g[n * n_l + l];
                        let drad = dfc * g[n * n_l + l] + fc * dg[n * n_l + l];
                        for m in -(l as isize)..=(l as isize) {
                            let lm = lm_index(l, m);
                            let y = ylm[lm];
                            c_real[i][c_base + lm] += rad * y;
                            if need_grad {
                                let dy = dylm[lm];
                                pair_dc[p_idx][dc_base + lm] = [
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

        // Convert real spherical expansion c_real[i] to complex C_{chan, l, m} and compute bispectrum + adjoint dB/dc_real!
        let mut features = Array2::<f64>::zeros((n_atoms, self.d_atom));
        let mut per_atom_jac = if need_grad {
            Some(vec![Array2::<f64>::zeros((self.d_atom, n_dof)); n_atoms])
        } else {
            None
        };

        let n_triples = self.triples.len();
        for i in 0..n_atoms {
            let ci = &c_real[i];
            for chan in 0..n_chan {
                let sp_c = chan / n_r;
                let n_c = chan % n_r;
                let base = chan * nlm;
                // Build complex C[l][m+l] for this channel
                let mut c_cmplx: Vec<Vec<(f64, f64)>> = Vec::with_capacity(n_l);
                for l in 0..=l_max {
                    c_cmplx.push(real_to_complex_l(&ci[base..base + nlm], l));
                }

                for (t_idx, &(l1, l2, l3)) in self.triples.iter().enumerate() {
                    let feat_idx = chan * n_triples + t_idx;
                    let mut val = 0.0;
                    // Also accumulate complex adjoint dB/dC_{l, m} (real part of chain rule) when need_grad
                    let mut adj_real = if need_grad {
                        vec![0.0; nlm]
                    } else {
                        Vec::new()
                    };

                    for entry in &self.cg_tables[t_idx] {
                        let c1 = c_cmplx[l1][(entry.m1 + l1 as isize) as usize];
                        let c2 = c_cmplx[l2][(entry.m2 + l2 as isize) as usize];
                        let c3 = c_cmplx[l3][(entry.m3 + l3 as isize) as usize];
                        // Real part of c1 * c2 * conj(c3):
                        let p12 = cmul(c1, c2);
                        let p123_re = p12.0 * c3.0 + p12.1 * c3.1;
                        val += entry.coeff * p123_re;

                        if need_grad {
                            // d(Re(c1 c2 conj(c3))) / d(c1_re, c1_im) = (Re(c2 conj(c3)), -Im(c2 conj(c3)))
                            let c3_conj = (c3.0, -c3.1);
                            let g1 = cmul(c2, c3_conj);
                            let g2 = cmul(c1, c3_conj);
                            // For conj(c3): Re(p12 * conj(c3)) = p12.0 * c3.0 + p12.1 * c3.1
                            let g3 = p12;
                            accum_complex_adjoint_to_real(
                                l1,
                                entry.m1,
                                entry.coeff * g1.0,
                                -entry.coeff * g1.1,
                                &mut adj_real,
                            );
                            accum_complex_adjoint_to_real(
                                l2,
                                entry.m2,
                                entry.coeff * g2.0,
                                -entry.coeff * g2.1,
                                &mut adj_real,
                            );
                            accum_complex_adjoint_to_real(
                                l3,
                                entry.m3,
                                entry.coeff * g3.0,
                                entry.coeff * g3.1,
                                &mut adj_real,
                            );
                        }
                    }
                    features[[i, feat_idx]] = val;

                    if let Some(ref mut jacs) = per_atom_jac {
                        let start = nl.offsets[i];
                        let end = nl.offsets[i + 1];
                        let mi = atom_to_mov[i];
                        for p_idx in start..end {
                            let p = nl.pairs[p_idx];
                            if atom_sp[p.j] != sp_c {
                                continue;
                            }
                            let mj = atom_to_mov[p.j];
                            if mi.is_none() && mj.is_none() {
                                continue;
                            }
                            let dcp = &pair_dc[p_idx];
                            let dc_base = n_c * nlm;
                            let mut gv = [0.0f64; 3];
                            for lm in 0..nlm {
                                let w = adj_real[lm];
                                if w != 0.0 {
                                    let dv = dcp[dc_base + lm];
                                    gv[0] += w * dv[0];
                                    gv[1] += w * dv[1];
                                    gv[2] += w * dv[2];
                                }
                            }
                            for ax in 0..3 {
                                if let Some(sj) = mj {
                                    jacs[i][[feat_idx, 3 * sj + ax]] += gv[ax];
                                }
                                if let Some(si) = mi {
                                    jacs[i][[feat_idx, 3 * si + ax]] -= gv[ax];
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

#[inline]
fn cmul(a: (f64, f64), b: (f64, f64)) -> (f64, f64) {
    (a.0 * b.0 - a.1 * b.1, a.0 * b.1 + a.1 * b.0)
}

#[inline]
fn cadd(a: (f64, f64), b: (f64, f64)) -> (f64, f64) {
    (a.0 + b.0, a.1 + b.1)
}

/// Real part of `a * b * conj(c)`.
#[inline]
fn re_triple(a: (f64, f64), b: (f64, f64), c: (f64, f64)) -> f64 {
    let ab = cmul(a, b);
    ab.0 * c.0 + ab.1 * c.1
}

#[inline]
fn atom_disp(atom_to_mov: &[Option<usize>], atom: usize, vec: &[f64]) -> [f64; 3] {
    match atom_to_mov[atom] {
        Some(m) => [vec[3 * m], vec[3 * m + 1], vec[3 * m + 2]],
        None => [0.0, 0.0, 0.0],
    }
}

/// Apply constant linear aggregation from per-atom rows `[n_atoms, d_atom]` into `out`.
fn aggregate_linear(
    per_atom: &Array2<f64>,
    atom_sp: &[usize],
    counts: &[usize],
    n_species: usize,
    aggregation: Aggregation,
    out: &mut [f64],
) {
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
        }
        Aggregation::SpeciesMean => {
            for i in 0..n {
                let s = atom_sp[i];
                let w = 1.0 / (counts[s].max(1) as f64);
                let row_off = s * d_atom;
                for f in 0..d_atom {
                    out[row_off + f] += w * per_atom[[i, f]];
                }
            }
        }
        Aggregation::SpeciesLeftover => {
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
                let row_off = i * d_atom;
                for f in 0..d_atom {
                    out[row_off + f] = per_atom[[i, f]] - sp_mean[s][f];
                }
            }
        }
    }
}

/// Apply the exact transpose `A^T` of `aggregate_linear` back into `[n_atoms, d_atom]`.
fn aggregate_linear_adjoint(
    adj_in: &[f64],
    n_atoms: usize,
    d_atom: usize,
    atom_sp: &[usize],
    counts: &[usize],
    n_species: usize,
    aggregation: Aggregation,
) -> Array2<f64> {
    let mut out = Array2::<f64>::zeros((n_atoms, d_atom));
    match aggregation {
        Aggregation::PerAtom => {
            for i in 0..n_atoms {
                for f in 0..d_atom {
                    out[[i, f]] = adj_in[i * d_atom + f];
                }
            }
        }
        Aggregation::SystemMean | Aggregation::SystemSum => {
            let w = if matches!(aggregation, Aggregation::SystemMean) {
                1.0 / (n_atoms as f64)
            } else {
                1.0
            };
            for i in 0..n_atoms {
                for f in 0..d_atom {
                    out[[i, f]] = w * adj_in[f];
                }
            }
        }
        Aggregation::SpeciesMean => {
            for i in 0..n_atoms {
                let s = atom_sp[i];
                let w = 1.0 / (counts[s].max(1) as f64);
                let row_off = s * d_atom;
                for f in 0..d_atom {
                    out[[i, f]] = w * adj_in[row_off + f];
                }
            }
        }
        Aggregation::SpeciesLeftover => {
            // Self-adjoint orthogonal projection per species.
            let mut sp_mean = vec![vec![0.0; d_atom]; n_species];
            for i in 0..n_atoms {
                let s = atom_sp[i];
                let w = 1.0 / (counts[s].max(1) as f64);
                let row_off = i * d_atom;
                for f in 0..d_atom {
                    sp_mean[s][f] += w * adj_in[row_off + f];
                }
            }
            for i in 0..n_atoms {
                let s = atom_sp[i];
                let row_off = i * d_atom;
                for f in 0..d_atom {
                    out[[i, f]] = adj_in[row_off + f] - sp_mean[s][f];
                }
            }
        }
    }
    out
}

/// Exact second directional derivative `D^2(norm(x))[u, v]` for `f(x) = (shift + ||x||^2)^{-1/2} x`.
fn apply_norm_second_deriv(
    x: &[f64],
    dx_u: &[f64],
    dx_v: &[f64],
    d2x_uv: &[f64],
    normalization: Normalization,
    out: &mut [f64],
) {
    let m = x.len();
    debug_assert_eq!(dx_u.len(), m);
    debug_assert_eq!(dx_v.len(), m);
    debug_assert_eq!(d2x_uv.len(), m);
    debug_assert_eq!(out.len(), m);

    let shift = match normalization {
        Normalization::None => {
            out.copy_from_slice(d2x_uv);
            return;
        }
        Normalization::L2Unit => 0.0,
        Normalization::ContractiveL2 => 1.0,
    };

    let mut n2 = 0.0;
    let mut alpha_u = 0.0;
    let mut alpha_v = 0.0;
    let mut beta_uv = 0.0;
    for k in 0..m {
        n2 += x[k] * x[k];
        alpha_u += x[k] * dx_u[k];
        alpha_v += x[k] * dx_v[k];
        beta_uv += dx_u[k] * dx_v[k] + x[k] * d2x_uv[k];
    }

    let eps = 2.0 * unit_roundoff();
    let norm2_floor = eps * eps;
    if matches!(normalization, Normalization::L2Unit) && n2 <= norm2_floor {
        out.fill(0.0);
        return;
    }

    let s = shift + n2;
    let a = 1.0 / s.sqrt();
    let b = a / s;
    let q = b / s;
    let x_coeff = 3.0 * q * alpha_u * alpha_v - b * beta_uv;

    for k in 0..m {
        out[k] = a * d2x_uv[k] - b * alpha_u * dx_v[k] - b * alpha_v * dx_u[k] + x_coeff * x[k];
    }
}

/// Exact reverse-mode adjoint `x_bar = (D norm(x))^T w` and its tangent `dx_bar_v = D_v[x_bar]`
/// for constant output weight `w`.
fn apply_norm_adjoint_and_tangent(
    x: &[f64],
    dx_v: &[f64],
    w: &[f64],
    normalization: Normalization,
    x_bar: &mut [f64],
    dx_bar_v: &mut [f64],
) {
    let m = x.len();
    debug_assert_eq!(dx_v.len(), m);
    debug_assert_eq!(w.len(), m);
    debug_assert_eq!(x_bar.len(), m);
    debug_assert_eq!(dx_bar_v.len(), m);

    let shift = match normalization {
        Normalization::None => {
            x_bar.copy_from_slice(w);
            dx_bar_v.fill(0.0);
            return;
        }
        Normalization::L2Unit => 0.0,
        Normalization::ContractiveL2 => 1.0,
    };

    let mut n2 = 0.0;
    let mut alpha_v = 0.0;
    let mut gamma = 0.0;
    let mut dgamma_v = 0.0;
    for k in 0..m {
        n2 += x[k] * x[k];
        alpha_v += x[k] * dx_v[k];
        gamma += x[k] * w[k];
        dgamma_v += dx_v[k] * w[k];
    }

    let eps = 2.0 * unit_roundoff();
    let norm2_floor = eps * eps;
    if matches!(normalization, Normalization::L2Unit) && n2 <= norm2_floor {
        x_bar.fill(0.0);
        dx_bar_v.fill(0.0);
        return;
    }

    let s = shift + n2;
    let a = 1.0 / s.sqrt();
    let b = a / s;
    let q = b / s;
    let x_dot_coeff = 3.0 * q * alpha_v * gamma - b * dgamma_v;

    for k in 0..m {
        x_bar[k] = a * w[k] - b * gamma * x[k];
        dx_bar_v[k] = -b * alpha_v * w[k] - b * gamma * dx_v[k] + x_dot_coeff * x[k];
    }
}

/// Convert real orthonormal tesseral spherical harmonics (without Condon-Shortley phase)
/// to standard complex spherical harmonics `C_{l,m}` (with Condon-Shortley phase `(-1)^m` for `m > 0`).
fn real_to_complex_l(c_real: &[f64], l: usize) -> Vec<(f64, f64)> {
    let mut out = vec![(0.0, 0.0); 2 * l + 1];
    out[l] = (c_real[lm_index(l, 0)], 0.0);
    for m in 1..=(l as isize) {
        let rp = c_real[lm_index(l, m)];
        let rm = c_real[lm_index(l, -m)];
        let sign = if m % 2 == 0 { 1.0 } else { -1.0 };
        // Y_{l,m}^C = (-1)^m / sqrt(2) * (Y_{l,m}^R + i Y_{l,-m}^R)
        // Y_{l,-m}^C = 1 / sqrt(2) * (Y_{l,m}^R - i Y_{l,-m}^R)
        out[(m + l as isize) as usize] = (sign * rp / SQRT_2, sign * rm / SQRT_2);
        out[(-m + l as isize) as usize] = (rp / SQRT_2, -rm / SQRT_2);
    }
    out
}

/// Accumulate partial derivatives `(d/d(C_re), d/d(C_im))` of `C_{l, m}` into `adj_real`.
#[inline]
fn accum_complex_adjoint_to_real(l: usize, m: isize, d_re: f64, d_im: f64, adj_real: &mut [f64]) {
    if m == 0 {
        adj_real[lm_index(l, 0)] += d_re;
    } else if m > 0 {
        let sign = if m % 2 == 0 { 1.0 } else { -1.0 };
        adj_real[lm_index(l, m)] += sign * d_re / SQRT_2;
        adj_real[lm_index(l, -m)] += sign * d_im / SQRT_2;
    } else {
        let ma = -m;
        adj_real[lm_index(l, ma)] += d_re / SQRT_2;
        adj_real[lm_index(l, -ma)] -= d_im / SQRT_2;
    }
}

fn fact(n: i32) -> f64 {
    if n < 0 {
        return 0.0;
    }
    let mut acc = 1.0;
    for k in 2..=n {
        acc *= k as f64;
    }
    acc
}

fn wigner_3j(l1: i32, l2: i32, l3: i32, m1: i32, m2: i32, m3: i32) -> f64 {
    if m1 + m2 + m3 != 0 || l3 < (l1 - l2).abs() || l3 > l1 + l2 {
        return 0.0;
    }
    if m1.abs() > l1 || m2.abs() > l2 || m3.abs() > l3 {
        return 0.0;
    }
    if (l1 + l2 + l3) % 2 != 0 && m1 == 0 && m2 == 0 && m3 == 0 {
        return 0.0;
    }
    let tmin = 0.max(l2 - l3 - m1).max(l1 - l3 + m2);
    let tmax = (l1 + l2 - l3).min(l1 - m1).min(l2 + m2);
    if tmin > tmax {
        return 0.0;
    }
    let mut sum = 0.0;
    for t in tmin..=tmax {
        let denom = fact(t)
            * fact(l1 + l2 - l3 - t)
            * fact(l1 - m1 - t)
            * fact(l2 + m2 - t)
            * fact(l3 - l2 + m1 + t)
            * fact(l3 - l1 - m2 + t);
        if denom != 0.0 {
            let sgn = if t % 2 == 0 { 1.0 } else { -1.0 };
            sum += sgn / denom;
        }
    }
    let pref = (fact(l1 + l2 - l3) * fact(l1 - l2 + l3) * fact(-l1 + l2 + l3)
        / fact(l1 + l2 + l3 + 1)
        * fact(l1 - m1)
        * fact(l1 + m1)
        * fact(l2 - m2)
        * fact(l2 + m2)
        * fact(l3 - m3)
        * fact(l3 + m3))
    .sqrt();
    let phase = if (l1 - l2 - m3) % 2 == 0 { 1.0 } else { -1.0 };
    phase * pref * sum
}

fn cg(l1: i32, m1: i32, l2: i32, m2: i32, l3: i32, m3: i32) -> f64 {
    if m1 + m2 != m3 {
        return 0.0;
    }
    let phase = if (l1 - l2 + m3) % 2 == 0 { 1.0 } else { -1.0 };
    phase * ((2 * l3 + 1) as f64).sqrt() * wigner_3j(l1, l2, l3, m1, m2, -m3)
}

impl Descriptor for AceDescriptor {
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
        let (per_atom, per_atom_jac) = self.eval_per_atom_and_grad(sys, true)?;
        let jacs = per_atom_jac.unwrap();

        match self.config.aggregation {
            Aggregation::PerAtom => {
                for i in 0..n {
                    let row_off = i * self.d_atom;
                    let raw: Vec<f64> = per_atom.row(i).to_vec();
                    let mut sub_jac =
                        jac_out.slice_mut(ndarray::s![row_off..row_off + self.d_atom, ..]);
                    sub_jac.assign(&jacs[i]);
                    apply_norm_and_chain_jacobian(
                        &raw,
                        self.config.normalization,
                        &mut val_out[row_off..row_off + self.d_atom],
                        &mut sub_jac,
                    );
                }
            }
            Aggregation::SystemMean | Aggregation::SystemSum => {
                let w = if matches!(self.config.aggregation, Aggregation::SystemMean) {
                    1.0 / (n as f64)
                } else {
                    1.0
                };
                let mut raw = vec![0.0; self.d_atom];
                for i in 0..n {
                    for f in 0..self.d_atom {
                        raw[f] += w * per_atom[[i, f]];
                    }
                    for r in 0..self.d_atom {
                        for c in 0..n_dof {
                            jac_out[[r, c]] += w * jacs[i][[r, c]];
                        }
                    }
                }
                apply_norm_and_chain_jacobian(&raw, self.config.normalization, val_out, jac_out);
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
                let mut raw = vec![0.0; d];
                for i in 0..n {
                    let s = atom_sp[i];
                    let w = 1.0 / (counts[s].max(1) as f64);
                    let row_off = s * self.d_atom;
                    for f in 0..self.d_atom {
                        raw[row_off + f] += w * per_atom[[i, f]];
                    }
                    for r in 0..self.d_atom {
                        for c in 0..n_dof {
                            jac_out[[row_off + r, c]] += w * jacs[i][[r, c]];
                        }
                    }
                }
                apply_norm_and_chain_jacobian(&raw, self.config.normalization, val_out, jac_out);
            }
            Aggregation::SpeciesLeftover => {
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
                let mut sp_jac = vec![Array2::<f64>::zeros((self.d_atom, n_dof)); self.n_species];
                for i in 0..n {
                    let s = atom_sp[i];
                    let w = 1.0 / (counts[s].max(1) as f64);
                    for f in 0..self.d_atom {
                        sp_mean[s][f] += w * per_atom[[i, f]];
                    }
                    for r in 0..self.d_atom {
                        for c in 0..n_dof {
                            sp_jac[s][[r, c]] += w * jacs[i][[r, c]];
                        }
                    }
                }
                let mut raw = vec![0.0; d];
                for i in 0..n {
                    let s = atom_sp[i];
                    let row_off = i * self.d_atom;
                    for f in 0..self.d_atom {
                        raw[row_off + f] = per_atom[[i, f]] - sp_mean[s][f];
                    }
                    for r in 0..self.d_atom {
                        for c in 0..n_dof {
                            jac_out[[row_off + r, c]] = jacs[i][[r, c]] - sp_jac[s][[r, c]];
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
        let n_atoms = sys.n_atoms();
        if n_atoms == 0 {
            return Ok(());
        }
        let (atom_sp, atom_to_mov) = self.resolve_species_and_moving(sys)?;
        if n_dof == 0 {
            return Ok(());
        }

        let n_r = self.config.max_radial;
        let l_max = self.config.max_angular;
        let n_l = l_max + 1;
        let nlm = n_lm(l_max);
        let n_chan = self.n_species * n_r;
        let n_triples = self.triples.len();

        let nl = build_neighbor_list(sys, self.config.cutoff)?;
        let mut c_real = vec![vec![0.0_f64; n_chan * nlm]; n_atoms];
        let mut dc_u_real = vec![vec![0.0_f64; n_chan * nlm]; n_atoms];
        let mut dc_v_real = vec![vec![0.0_f64; n_chan * nlm]; n_atoms];
        let mut d2c_uv_real = vec![vec![0.0_f64; n_chan * nlm]; n_atoms];

        let mut g = vec![0.0; n_r * n_l];
        let mut dg = vec![0.0; n_r * n_l];
        let mut d2g = vec![0.0; n_r * n_l];
        let mut ylm = vec![0.0; nlm];
        let mut dylm = vec![[0.0; 3]; nlm];
        let mut dy_v = vec![0.0; nlm];
        let mut ddy_v = vec![[0.0; 3]; nlm];

        for i in 0..n_atoms {
            let ui = atom_disp(&atom_to_mov, i, u);
            let vi = atom_disp(&atom_to_mov, i, v);
            let start = nl.offsets[i];
            let end = nl.offsets[i + 1];
            for p_idx in start..end {
                let p = nl.pairs[p_idx];
                let (fc, dfc, d2fc) = self
                    .config
                    .smoothing
                    .eval_deriv_and_second(p.dist, self.config.cutoff);
                if fc == 0.0 && dfc == 0.0 && d2fc == 0.0 {
                    continue;
                }
                let uj = atom_disp(&atom_to_mov, p.j, u);
                let vj = atom_disp(&atom_to_mov, p.j, v);
                let du = [uj[0] - ui[0], uj[1] - ui[1], uj[2] - ui[2]];
                let dv_v = [vj[0] - vi[0], vj[1] - vi[1], vj[2] - vi[2]];

                self.basis
                    .eval_deriv_and_second(p.dist, &mut g, &mut dg, &mut d2g);
                real_spherical_harmonics_and_grad_jet(
                    p.vec, dv_v, l_max, &mut ylm, &mut dylm, &mut dy_v, &mut ddy_v,
                );

                let sp_j = atom_sp[p.j];
                let inv_r = 1.0 / p.dist;
                let ur = [p.vec[0] * inv_r, p.vec[1] * inv_r, p.vec[2] * inv_r];
                let dr_u = ur[0] * du[0] + ur[1] * du[1] + ur[2] * du[2];
                let dr_v = ur[0] * dv_v[0] + ur[1] * dv_v[1] + ur[2] * dv_v[2];
                let dur_v = [
                    (dv_v[0] - dr_v * ur[0]) * inv_r,
                    (dv_v[1] - dr_v * ur[1]) * inv_r,
                    (dv_v[2] - dr_v * ur[2]) * inv_r,
                ];
                let du_dot_dur_v = du[0] * dur_v[0] + du[1] * dur_v[1] + du[2] * dur_v[2];

                for n in 0..n_r {
                    let chan = sp_j * n_r + n;
                    let c_base = chan * nlm;
                    for l in 0..=l_max {
                        let g_nl = g[n * n_l + l];
                        let dg_nl = dg[n * n_l + l];
                        let d2g_nl = d2g[n * n_l + l];
                        let rad = fc * g_nl;
                        let drad = dfc * g_nl + fc * dg_nl;
                        let d2rad = d2fc * g_nl + 2.0 * dfc * dg_nl + fc * d2g_nl;
                        for m in -(l as isize)..=(l as isize) {
                            let lm = lm_index(l, m);
                            let y = ylm[lm];
                            let dy = dylm[lm];
                            let dyu = dy[0] * du[0] + dy[1] * du[1] + dy[2] * du[2];
                            let dyv = dy_v[lm];
                            let ddyv = ddy_v[lm];
                            let d2y_uv = ddyv[0] * du[0] + ddyv[1] * du[1] + ddyv[2] * du[2];

                            let idx = c_base + lm;
                            c_real[i][idx] += rad * y;
                            dc_u_real[i][idx] += drad * dr_u * y + rad * dyu;
                            dc_v_real[i][idx] += drad * dr_v * y + rad * dyv;
                            d2c_uv_real[i][idx] += d2rad * dr_u * dr_v * y
                                + drad * (dr_u * dyv + dr_v * dyu + y * du_dot_dur_v)
                                + rad * d2y_uv;
                        }
                    }
                }
            }
        }

        let mut per_b = Array2::<f64>::zeros((n_atoms, self.d_atom));
        let mut per_db_u = Array2::<f64>::zeros((n_atoms, self.d_atom));
        let mut per_db_v = Array2::<f64>::zeros((n_atoms, self.d_atom));
        let mut per_d2b_uv = Array2::<f64>::zeros((n_atoms, self.d_atom));

        for i in 0..n_atoms {
            for chan in 0..n_chan {
                let base = chan * nlm;
                let mut c_cmplx = Vec::with_capacity(n_l);
                let mut cu_cmplx = Vec::with_capacity(n_l);
                let mut cv_cmplx = Vec::with_capacity(n_l);
                let mut cuv_cmplx = Vec::with_capacity(n_l);
                for l in 0..=l_max {
                    c_cmplx.push(real_to_complex_l(&c_real[i][base..base + nlm], l));
                    cu_cmplx.push(real_to_complex_l(&dc_u_real[i][base..base + nlm], l));
                    cv_cmplx.push(real_to_complex_l(&dc_v_real[i][base..base + nlm], l));
                    cuv_cmplx.push(real_to_complex_l(&d2c_uv_real[i][base..base + nlm], l));
                }

                for (t_idx, &(l1, l2, l3)) in self.triples.iter().enumerate() {
                    let feat_idx = chan * n_triples + t_idx;
                    let mut val = 0.0;
                    let mut du_val = 0.0;
                    let mut dv_val = 0.0;
                    let mut d2_val = 0.0;

                    for entry in &self.cg_tables[t_idx] {
                        let k1 = (entry.m1 + l1 as isize) as usize;
                        let k2 = (entry.m2 + l2 as isize) as usize;
                        let k3 = (entry.m3 + l3 as isize) as usize;
                        let c1 = c_cmplx[l1][k1];
                        let c2 = c_cmplx[l2][k2];
                        let c3 = c_cmplx[l3][k3];
                        let u1 = cu_cmplx[l1][k1];
                        let u2 = cu_cmplx[l2][k2];
                        let u3 = cu_cmplx[l3][k3];
                        let v1 = cv_cmplx[l1][k1];
                        let v2 = cv_cmplx[l2][k2];
                        let v3 = cv_cmplx[l3][k3];
                        let w1 = cuv_cmplx[l1][k1];
                        let w2 = cuv_cmplx[l2][k2];
                        let w3 = cuv_cmplx[l3][k3];

                        let coeff = entry.coeff;
                        val += coeff * re_triple(c1, c2, c3);
                        du_val += coeff
                            * (re_triple(u1, c2, c3)
                                + re_triple(c1, u2, c3)
                                + re_triple(c1, c2, u3));
                        dv_val += coeff
                            * (re_triple(v1, c2, c3)
                                + re_triple(c1, v2, c3)
                                + re_triple(c1, c2, v3));
                        d2_val += coeff
                            * (re_triple(w1, c2, c3)
                                + re_triple(c1, w2, c3)
                                + re_triple(c1, c2, w3)
                                + re_triple(u1, v2, c3)
                                + re_triple(v1, u2, c3)
                                + re_triple(u1, c2, v3)
                                + re_triple(v1, c2, u3)
                                + re_triple(c1, u2, v3)
                                + re_triple(c1, v2, u3));
                    }

                    per_b[[i, feat_idx]] = val;
                    per_db_u[[i, feat_idx]] = du_val;
                    per_db_v[[i, feat_idx]] = dv_val;
                    per_d2b_uv[[i, feat_idx]] = d2_val;
                }
            }
        }

        match self.config.aggregation {
            Aggregation::PerAtom => {
                for i in 0..n_atoms {
                    let off = i * self.d_atom;
                    apply_norm_second_deriv(
                        per_b.row(i).as_slice().unwrap(),
                        per_db_u.row(i).as_slice().unwrap(),
                        per_db_v.row(i).as_slice().unwrap(),
                        per_d2b_uv.row(i).as_slice().unwrap(),
                        self.config.normalization,
                        &mut out[off..off + self.d_atom],
                    );
                }
            }
            agg => {
                let mut counts = vec![0usize; self.n_species];
                for &s in &atom_sp {
                    counts[s] += 1;
                }
                let mut raw = vec![0.0; d];
                let mut raw_u = vec![0.0; d];
                let mut raw_v = vec![0.0; d];
                let mut raw_uv = vec![0.0; d];
                aggregate_linear(&per_b, &atom_sp, &counts, self.n_species, agg, &mut raw);
                aggregate_linear(
                    &per_db_u,
                    &atom_sp,
                    &counts,
                    self.n_species,
                    agg,
                    &mut raw_u,
                );
                aggregate_linear(
                    &per_db_v,
                    &atom_sp,
                    &counts,
                    self.n_species,
                    agg,
                    &mut raw_v,
                );
                aggregate_linear(
                    &per_d2b_uv,
                    &atom_sp,
                    &counts,
                    self.n_species,
                    agg,
                    &mut raw_uv,
                );
                apply_norm_second_deriv(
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
        let n_atoms = sys.n_atoms();
        if n_atoms == 0 {
            return Ok(());
        }
        let (atom_sp, atom_to_mov) = self.resolve_species_and_moving(sys)?;
        if n_dof == 0 {
            return Ok(());
        }

        let n_r = self.config.max_radial;
        let l_max = self.config.max_angular;
        let n_l = l_max + 1;
        let nlm = n_lm(l_max);
        let n_chan = self.n_species * n_r;
        let n_triples = self.triples.len();

        let nl = build_neighbor_list(sys, self.config.cutoff)?;
        let mut c_real = vec![vec![0.0_f64; n_chan * nlm]; n_atoms];
        let mut dc_v_real = vec![vec![0.0_f64; n_chan * nlm]; n_atoms];
        let mut pair_grad = vec![vec![[0.0_f64; 3]; n_r * nlm]; nl.pairs.len()];
        let mut pair_hess_v = vec![vec![[0.0_f64; 3]; n_r * nlm]; nl.pairs.len()];

        let mut g = vec![0.0; n_r * n_l];
        let mut dg = vec![0.0; n_r * n_l];
        let mut d2g = vec![0.0; n_r * n_l];
        let mut ylm = vec![0.0; nlm];
        let mut dylm = vec![[0.0; 3]; nlm];
        let mut dy_v = vec![0.0; nlm];
        let mut ddy_v = vec![[0.0; 3]; nlm];

        // Stage 1: Forward pair pass along v, storing pair grad_h and hess_h_v.
        for i in 0..n_atoms {
            let vi = atom_disp(&atom_to_mov, i, v);
            let mi = atom_to_mov[i];
            let start = nl.offsets[i];
            let end = nl.offsets[i + 1];
            for p_idx in start..end {
                let p = nl.pairs[p_idx];
                let (fc, dfc, d2fc) = self
                    .config
                    .smoothing
                    .eval_deriv_and_second(p.dist, self.config.cutoff);
                if fc == 0.0 && dfc == 0.0 && d2fc == 0.0 {
                    continue;
                }
                let vj = atom_disp(&atom_to_mov, p.j, v);
                let dv_v = [vj[0] - vi[0], vj[1] - vi[1], vj[2] - vi[2]];

                self.basis
                    .eval_deriv_and_second(p.dist, &mut g, &mut dg, &mut d2g);
                real_spherical_harmonics_and_grad_jet(
                    p.vec, dv_v, l_max, &mut ylm, &mut dylm, &mut dy_v, &mut ddy_v,
                );

                let sp_j = atom_sp[p.j];
                let inv_r = 1.0 / p.dist;
                let ur = [p.vec[0] * inv_r, p.vec[1] * inv_r, p.vec[2] * inv_r];
                let dr_v = ur[0] * dv_v[0] + ur[1] * dv_v[1] + ur[2] * dv_v[2];
                let dur_v = [
                    (dv_v[0] - dr_v * ur[0]) * inv_r,
                    (dv_v[1] - dr_v * ur[1]) * inv_r,
                    (dv_v[2] - dr_v * ur[2]) * inv_r,
                ];
                let need_pair = mi.is_some() || atom_to_mov[p.j].is_some();

                for n in 0..n_r {
                    let chan = sp_j * n_r + n;
                    let c_base = chan * nlm;
                    let dc_base = n * nlm;
                    for l in 0..=l_max {
                        let g_nl = g[n * n_l + l];
                        let dg_nl = dg[n * n_l + l];
                        let d2g_nl = d2g[n * n_l + l];
                        let rad = fc * g_nl;
                        let drad = dfc * g_nl + fc * dg_nl;
                        let d2rad = d2fc * g_nl + 2.0 * dfc * dg_nl + fc * d2g_nl;
                        for m in -(l as isize)..=(l as isize) {
                            let lm = lm_index(l, m);
                            let y = ylm[lm];
                            let dyv = dy_v[lm];
                            c_real[i][c_base + lm] += rad * y;
                            dc_v_real[i][c_base + lm] += drad * dr_v * y + rad * dyv;

                            if need_pair {
                                let dy = dylm[lm];
                                let ddyv = ddy_v[lm];
                                let ur_coeff = d2rad * dr_v * y + drad * dyv;
                                let dur_coeff = drad * y;
                                let dy_coeff = drad * dr_v;
                                pair_grad[p_idx][dc_base + lm] = [
                                    drad * ur[0] * y + rad * dy[0],
                                    drad * ur[1] * y + rad * dy[1],
                                    drad * ur[2] * y + rad * dy[2],
                                ];
                                pair_hess_v[p_idx][dc_base + lm] = [
                                    ur_coeff * ur[0]
                                        + dur_coeff * dur_v[0]
                                        + dy_coeff * dy[0]
                                        + rad * ddyv[0],
                                    ur_coeff * ur[1]
                                        + dur_coeff * dur_v[1]
                                        + dy_coeff * dy[1]
                                        + rad * ddyv[1],
                                    ur_coeff * ur[2]
                                        + dur_coeff * dur_v[2]
                                        + dy_coeff * dy[2]
                                        + rad * ddyv[2],
                                ];
                            }
                        }
                    }
                }
            }
        }

        // Stage 2: Forward bispectrum (B, dB_v).
        let mut per_b = Array2::<f64>::zeros((n_atoms, self.d_atom));
        let mut per_db_v = Array2::<f64>::zeros((n_atoms, self.d_atom));

        for i in 0..n_atoms {
            for chan in 0..n_chan {
                let base = chan * nlm;
                let mut c_cmplx = Vec::with_capacity(n_l);
                let mut cv_cmplx = Vec::with_capacity(n_l);
                for l in 0..=l_max {
                    c_cmplx.push(real_to_complex_l(&c_real[i][base..base + nlm], l));
                    cv_cmplx.push(real_to_complex_l(&dc_v_real[i][base..base + nlm], l));
                }
                for (t_idx, &(l1, l2, l3)) in self.triples.iter().enumerate() {
                    let feat_idx = chan * n_triples + t_idx;
                    let mut val = 0.0;
                    let mut dv_val = 0.0;
                    for entry in &self.cg_tables[t_idx] {
                        let k1 = (entry.m1 + l1 as isize) as usize;
                        let k2 = (entry.m2 + l2 as isize) as usize;
                        let k3 = (entry.m3 + l3 as isize) as usize;
                        let c1 = c_cmplx[l1][k1];
                        let c2 = c_cmplx[l2][k2];
                        let c3 = c_cmplx[l3][k3];
                        let v1 = cv_cmplx[l1][k1];
                        let v2 = cv_cmplx[l2][k2];
                        let v3 = cv_cmplx[l3][k3];
                        val += entry.coeff * re_triple(c1, c2, c3);
                        dv_val += entry.coeff
                            * (re_triple(v1, c2, c3)
                                + re_triple(c1, v2, c3)
                                + re_triple(c1, c2, v3));
                    }
                    per_b[[i, feat_idx]] = val;
                    per_db_v[[i, feat_idx]] = dv_val;
                }
            }
        }

        // Stage 3: Reverse + tangent-reverse through Aggregation & Normalization -> (b_bar, db_bar_v).
        let (b_bar, db_bar_v) = match self.config.aggregation {
            Aggregation::PerAtom => {
                let mut bb = Array2::<f64>::zeros((n_atoms, self.d_atom));
                let mut dbb = Array2::<f64>::zeros((n_atoms, self.d_atom));
                for i in 0..n_atoms {
                    let off = i * self.d_atom;
                    apply_norm_adjoint_and_tangent(
                        per_b.row(i).as_slice().unwrap(),
                        per_db_v.row(i).as_slice().unwrap(),
                        &w[off..off + self.d_atom],
                        self.config.normalization,
                        bb.row_mut(i).as_slice_mut().unwrap(),
                        dbb.row_mut(i).as_slice_mut().unwrap(),
                    );
                }
                (bb, dbb)
            }
            agg => {
                let mut counts = vec![0usize; self.n_species];
                for &s in &atom_sp {
                    counts[s] += 1;
                }
                let mut raw = vec![0.0; d];
                let mut raw_v = vec![0.0; d];
                aggregate_linear(&per_b, &atom_sp, &counts, self.n_species, agg, &mut raw);
                aggregate_linear(
                    &per_db_v,
                    &atom_sp,
                    &counts,
                    self.n_species,
                    agg,
                    &mut raw_v,
                );

                let mut raw_bar = vec![0.0; d];
                let mut raw_bar_v = vec![0.0; d];
                apply_norm_adjoint_and_tangent(
                    &raw,
                    &raw_v,
                    w,
                    self.config.normalization,
                    &mut raw_bar,
                    &mut raw_bar_v,
                );

                let bb = aggregate_linear_adjoint(
                    &raw_bar,
                    n_atoms,
                    self.d_atom,
                    &atom_sp,
                    &counts,
                    self.n_species,
                    agg,
                );
                let dbb = aggregate_linear_adjoint(
                    &raw_bar_v,
                    n_atoms,
                    self.d_atom,
                    &atom_sp,
                    &counts,
                    self.n_species,
                    agg,
                );
                (bb, dbb)
            }
        };

        // Stage 4: Reverse + tangent-reverse through bispectrum and scatter over neighbor pairs.
        let mut c_bar_real = vec![0.0_f64; nlm];
        let mut dc_bar_v_real = vec![0.0_f64; nlm];

        for i in 0..n_atoms {
            let mi = atom_to_mov[i];
            let start = nl.offsets[i];
            let end = nl.offsets[i + 1];
            for chan in 0..n_chan {
                let sp_c = chan / n_r;
                let n_c = chan % n_r;
                let base = chan * nlm;

                let mut c_cmplx = Vec::with_capacity(n_l);
                let mut cv_cmplx = Vec::with_capacity(n_l);
                for l in 0..=l_max {
                    c_cmplx.push(real_to_complex_l(&c_real[i][base..base + nlm], l));
                    cv_cmplx.push(real_to_complex_l(&dc_v_real[i][base..base + nlm], l));
                }

                c_bar_real.fill(0.0);
                dc_bar_v_real.fill(0.0);

                for (t_idx, &(l1, l2, l3)) in self.triples.iter().enumerate() {
                    let feat_idx = chan * n_triples + t_idx;
                    let w_val = b_bar[[i, feat_idx]];
                    let w_dot = db_bar_v[[i, feat_idx]];
                    if w_val == 0.0 && w_dot == 0.0 {
                        continue;
                    }

                    for entry in &self.cg_tables[t_idx] {
                        let k1 = (entry.m1 + l1 as isize) as usize;
                        let k2 = (entry.m2 + l2 as isize) as usize;
                        let k3 = (entry.m3 + l3 as isize) as usize;
                        let c1 = c_cmplx[l1][k1];
                        let c2 = c_cmplx[l2][k2];
                        let c3 = c_cmplx[l3][k3];
                        let v1 = cv_cmplx[l1][k1];
                        let v2 = cv_cmplx[l2][k2];
                        let v3 = cv_cmplx[l3][k3];

                        let c3_conj = (c3.0, -c3.1);
                        let v3_conj = (v3.0, -v3.1);

                        let g1 = cmul(c2, c3_conj);
                        let g2 = cmul(c1, c3_conj);
                        let g3 = cmul(c1, c2);

                        let dg1 = cadd(cmul(v2, c3_conj), cmul(c2, v3_conj));
                        let dg2 = cadd(cmul(v1, c3_conj), cmul(c1, v3_conj));
                        let dg3 = cadd(cmul(v1, c2), cmul(c1, v2));

                        let kv = entry.coeff * w_val;
                        let kd = entry.coeff * w_dot;

                        accum_complex_adjoint_to_real(
                            l1,
                            entry.m1,
                            kv * g1.0,
                            -kv * g1.1,
                            &mut c_bar_real,
                        );
                        accum_complex_adjoint_to_real(
                            l1,
                            entry.m1,
                            kd * g1.0 + kv * dg1.0,
                            -(kd * g1.1 + kv * dg1.1),
                            &mut dc_bar_v_real,
                        );

                        accum_complex_adjoint_to_real(
                            l2,
                            entry.m2,
                            kv * g2.0,
                            -kv * g2.1,
                            &mut c_bar_real,
                        );
                        accum_complex_adjoint_to_real(
                            l2,
                            entry.m2,
                            kd * g2.0 + kv * dg2.0,
                            -(kd * g2.1 + kv * dg2.1),
                            &mut dc_bar_v_real,
                        );

                        accum_complex_adjoint_to_real(
                            l3,
                            entry.m3,
                            kv * g3.0,
                            kv * g3.1,
                            &mut c_bar_real,
                        );
                        accum_complex_adjoint_to_real(
                            l3,
                            entry.m3,
                            kd * g3.0 + kv * dg3.0,
                            kd * g3.1 + kv * dg3.1,
                            &mut dc_bar_v_real,
                        );
                    }
                }

                let dc_base = n_c * nlm;
                for p_idx in start..end {
                    let p = nl.pairs[p_idx];
                    if atom_sp[p.j] != sp_c {
                        continue;
                    }
                    let mj = atom_to_mov[p.j];
                    if mi.is_none() && mj.is_none() {
                        continue;
                    }
                    let pg = &pair_grad[p_idx];
                    let ph = &pair_hess_v[p_idx];
                    let mut f_ij = [0.0_f64; 3];
                    for lm in 0..nlm {
                        let cb = c_bar_real[lm];
                        let dcb = dc_bar_v_real[lm];
                        if cb != 0.0 || dcb != 0.0 {
                            let gh = pg[dc_base + lm];
                            let hhv = ph[dc_base + lm];
                            f_ij[0] += dcb * gh[0] + cb * hhv[0];
                            f_ij[1] += dcb * gh[1] + cb * hhv[1];
                            f_ij[2] += dcb * gh[2] + cb * hhv[2];
                        }
                    }
                    for ax in 0..3 {
                        if let Some(sj) = mj {
                            out[3 * sj + ax] += f_ij[ax];
                        }
                        if let Some(si) = mi {
                            out[3 * si + ax] -= f_ij[ax];
                        }
                    }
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
    fn ace_so3_invariance_and_fd_jacobian() {
        let pos = [
            [0.0, 0.0, 0.0],
            [1.3, 0.2, -0.1],
            [-0.4, 1.4, 0.5],
            [0.2, -0.6, 1.5],
        ];
        let sys = SystemView::new(&pos, None, CellSpec::Free, None).unwrap();
        let ace = AceDescriptor::new(AceConfig {
            cutoff: 3.5,
            smoothing: CutoffSmoothing::ShiftedCosine { width: 0.5 },
            gaussian_width: 0.4,
            max_radial: 3,
            max_angular: 3,
            radial_basis: RadialBasisKind::Chebyshev,
            aggregation: Aggregation::SystemMean,
            ..Default::default()
        })
        .unwrap();

        let (v0, jac) = ace.compute_with_jacobian(&sys).unwrap();

        // Arbitrary SO(3) rotation invariance
        let th = 1.11f64;
        let ph = -0.63f64;
        let pos_r: Vec<[f64; 3]> = pos
            .iter()
            .map(|p| {
                let x1 = p[0] * th.cos() - p[1] * th.sin();
                let y1 = p[0] * th.sin() + p[1] * th.cos();
                let z1 = p[2];
                [
                    x1,
                    y1 * ph.cos() - z1 * ph.sin(),
                    y1 * ph.sin() + z1 * ph.cos(),
                ]
            })
            .collect();
        let vr = ace
            .compute(&SystemView::new(&pos_r, None, CellSpec::Free, None).unwrap())
            .unwrap();
        for (a, b) in v0.iter().zip(vr.iter()) {
            assert!(
                (a - b).abs() < 1e-10 * (1.0 + a.abs()),
                "ACE SO(3) invariance failed: {a} vs {b}"
            );
        }

        // Central finite-difference Jacobian verification
        let h = 1e-6;
        for a in 0..pos.len() {
            for ax in 0..3 {
                let mut pp = pos;
                let mut pm = pos;
                pp[a][ax] += h;
                pm[a][ax] -= h;
                let vp = ace
                    .compute(&SystemView::new(&pp, None, CellSpec::Free, None).unwrap())
                    .unwrap();
                let vm = ace
                    .compute(&SystemView::new(&pm, None, CellSpec::Free, None).unwrap())
                    .unwrap();
                for r in 0..v0.len() {
                    let fd = (vp[r] - vm[r]) / (2.0 * h);
                    let err = (jac[[r, 3 * a + ax]] - fd).abs();
                    assert!(
                        err < 1e-6 * (1.0 + fd.abs()),
                        "ACE Jacobian mismatch at [{r},{}]: analytic={}, fd={fd}",
                        3 * a + ax,
                        jac[[r, 3 * a + ax]]
                    );
                }
            }
        }
    }

    fn axis_angle_rotation(axis: [f64; 3], angle_rad: f64) -> [[f64; 3]; 3] {
        let norm = (axis[0] * axis[0] + axis[1] * axis[1] + axis[2] * axis[2]).sqrt();
        let (ux, uy, uz) = (axis[0] / norm, axis[1] / norm, axis[2] / norm);
        let (s, c) = angle_rad.sin_cos();
        let omc = 1.0 - c;
        [
            [
                c + ux * ux * omc,
                ux * uy * omc - uz * s,
                ux * uz * omc + uy * s,
            ],
            [
                uy * ux * omc + uz * s,
                c + uy * uy * omc,
                uy * uz * omc - ux * s,
            ],
            [
                uz * ux * omc - uy * s,
                uz * uy * omc + ux * s,
                c + uz * uz * omc,
            ],
        ]
    }

    fn rotate_positions(pos: &[[f64; 3]], rot: &[[f64; 3]; 3]) -> Vec<[f64; 3]> {
        pos.iter()
            .map(|p| {
                [
                    rot[0][0] * p[0] + rot[0][1] * p[1] + rot[0][2] * p[2],
                    rot[1][0] * p[0] + rot[1][1] * p[1] + rot[1][2] * p[2],
                    rot[2][0] * p[0] + rot[2][1] * p[1] + rot[2][2] * p[2],
                ]
            })
            .collect()
    }

    fn assert_so3_equivariant(
        ace: &AceDescriptor,
        pos: &[[f64; 3]],
        species: Option<&[u32]>,
        label: &str,
    ) {
        let sys0 = SystemView::new(pos, species, CellSpec::Free, None).unwrap();
        let (v0, j0) = ace.compute_with_jacobian(&sys0).unwrap();
        let rotations = [
            (
                "15deg_z",
                axis_angle_rotation([0.0, 0.0, 1.0], 15.0_f64.to_radians()),
            ),
            (
                "45deg_z",
                axis_angle_rotation([0.0, 0.0, 1.0], 45.0_f64.to_radians()),
            ),
            (
                "90deg_y",
                axis_angle_rotation([0.0, 1.0, 0.0], 90.0_f64.to_radians()),
            ),
            ("arb_3d", axis_angle_rotation([0.37, -0.81, 0.45], 1.234)),
        ];
        for (rname, rot) in rotations {
            let pos_r = rotate_positions(pos, &rot);
            let sys_r = SystemView::new(&pos_r, species, CellSpec::Free, None).unwrap();
            let (vr, jr) = ace.compute_with_jacobian(&sys_r).unwrap();

            for (mu, (&a, &b)) in v0.iter().zip(vr.iter()).enumerate() {
                assert!(
                    (a - b).abs() < 1e-11 * (1.0 + a.abs()),
                    "{label} ({rname}) SO(3) value mismatch at [{mu}]: {a} vs {b}"
                );
            }

            // Exact chain-rule equivariance: J(R x) * R_block == J(x).
            for row in 0..j0.nrows() {
                for a in 0..pos.len() {
                    for c in 0..3 {
                        let pulled = jr[[row, 3 * a]] * rot[0][c]
                            + jr[[row, 3 * a + 1]] * rot[1][c]
                            + jr[[row, 3 * a + 2]] * rot[2][c];
                        let orig = j0[[row, 3 * a + c]];
                        assert!(
                            (pulled - orig).abs() < 1e-11 * (1.0 + orig.abs()),
                            "{label} ({rname}) SO(3) Jacobian equivariance mismatch at [{row}, atom={a}, ax={c}]: pulled={pulled}, orig={orig}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn ace_so3_value_and_jacobian_equivariance_multi_species_and_lj7() {
        // 1. Asymmetric multi-species cluster (PerAtom + ContractiveL2, SystemMean + L2Unit)
        let asym_pos = [
            [0.0, 0.0, 0.0],
            [1.18, 0.14, -0.09],
            [-0.87, 0.92, 0.36],
            [0.41, -1.03, 0.88],
        ];
        let asym_sp = [6u32, 7, 1, 8];
        for (agg, norm) in [
            (Aggregation::PerAtom, Normalization::ContractiveL2),
            (Aggregation::SystemMean, Normalization::L2Unit),
        ] {
            let ace = AceDescriptor::new(AceConfig {
                cutoff: 3.2,
                smoothing: CutoffSmoothing::ShiftedCosine { width: 0.6 },
                gaussian_width: 0.35,
                max_radial: 3,
                max_angular: 4,
                radial_basis: RadialBasisKind::Gto,
                species_vocab: vec![1, 6, 7, 8],
                aggregation: agg,
                normalization: norm,
            })
            .unwrap();
            assert_so3_equivariant(&ace, &asym_pos, Some(&asym_sp), "multi_species");
        }

        // 2. Wales LJ7 D5h pentagonal bipyramid & C3v capped octahedron (exact NEB config)
        let r_ring = 0.955_f64;
        let mut lj7_d5h = Vec::with_capacity(7);
        for k in 0..5 {
            let th = 2.0 * std::f64::consts::PI * (k as f64) / 5.0;
            lj7_d5h.push([r_ring * th.cos(), r_ring * th.sin(), 0.0]);
        }
        lj7_d5h.push([0.0, 0.0, 0.565]);
        lj7_d5h.push([0.0, 0.0, -0.565]);

        let d_oct = 1.122462 / SQRT_2;
        let c_cap = d_oct / 3.0 + (2.0 / 3.0_f64).sqrt() * 1.122462 / 3.0_f64.sqrt();
        let lj7_c3v = [
            [d_oct, 0.0, 0.0],
            [0.0, d_oct, 0.0],
            [0.0, 0.0, d_oct],
            [-d_oct, 0.0, 0.0],
            [0.0, -d_oct, 0.0],
            [0.0, 0.0, -d_oct],
            [c_cap, c_cap, c_cap],
        ];
        let lj7_sp = [18u32; 7];
        let lj7_ace = AceDescriptor::new(AceConfig {
            cutoff: 3.5,
            smoothing: CutoffSmoothing::ShiftedCosine { width: 0.5 },
            gaussian_width: 0.30,
            max_radial: 3,
            max_angular: 3,
            radial_basis: RadialBasisKind::Gto,
            species_vocab: vec![18],
            aggregation: Aggregation::PerAtom,
            normalization: Normalization::None,
        })
        .unwrap();
        assert_so3_equivariant(&lj7_ace, &lj7_d5h, Some(&lj7_sp), "lj7_d5h");
        assert_so3_equivariant(&lj7_ace, &lj7_c3v, Some(&lj7_sp), "lj7_c3v");
    }

    #[allow(clippy::too_many_arguments)]
    fn verify_second_order_contract(
        ace: &AceDescriptor,
        pos: &[[f64; 3]],
        species: Option<&[u32]>,
        cell: CellSpec,
        moving_mask: Option<&[bool]>,
        u: &[f64],
        v: &[f64],
        label: &str,
    ) {
        assert!(ace.supports_second_order());
        let sys = SystemView::new(pos, species, cell, moving_mask).unwrap();
        let d = ace.dim_for_system(&sys).unwrap();
        let n_dof = 3 * sys.n_moving();
        assert_eq!(u.len(), n_dof);
        assert_eq!(v.len(), n_dof);

        let w: Vec<f64> = (0..d).map(|k| ((k as f64) * 0.43 + 0.17).sin()).collect();

        let d2_uv = ace
            .compute_directional_second_derivative(&sys, u, v)
            .unwrap();
        let d2_vu = ace
            .compute_directional_second_derivative(&sys, v, u)
            .unwrap();
        let hwv = ace.compute_weighted_hessian_vec(&sys, &w, v).unwrap();

        // 1. Exact bilinear symmetry: D^2 B[u, v] == D^2 B[v, u].
        for r in 0..d {
            let err = (d2_uv[r] - d2_vu[r]).abs();
            assert!(
                err < 1e-13 * (1.0 + d2_uv[r].abs()),
                "{label}: bilinear symmetry mismatch at [{r}]: uv={}, vu={}, err={err}",
                d2_uv[r],
                d2_vu[r]
            );
        }

        // 2. Exact adjoint duality: <u, weighted_hessian_vec(w, v)> == <w, D^2 B[u, v]>.
        let lhs: f64 = u.iter().zip(hwv.iter()).map(|(a, b)| a * b).sum();
        let rhs: f64 = w.iter().zip(d2_uv.iter()).map(|(a, b)| a * b).sum();
        assert!(
            (lhs - rhs).abs() < 1e-13 * (1.0 + lhs.abs()),
            "{label}: adjoint duality mismatch: <u, H_w v>={lhs}, <w, D^2 B[u,v]>={rhs}"
        );

        // 3. Central FD of analytic JVP and VJP along v.
        let h = 1e-6;
        let mov = sys.moving_indices();
        let mut pos_p = pos.to_vec();
        let mut pos_m = pos.to_vec();
        for (slot, &atom) in mov.iter().enumerate() {
            for ax in 0..3 {
                pos_p[atom][ax] += h * v[3 * slot + ax];
                pos_m[atom][ax] -= h * v[3 * slot + ax];
            }
        }
        let sys_p = SystemView::new(&pos_p, species, cell, moving_mask).unwrap();
        let sys_m = SystemView::new(&pos_m, species, cell, moving_mask).unwrap();

        let mut jvp_p = vec![0.0; d];
        let mut jvp_m = vec![0.0; d];
        ace.jvp(&sys_p, u, &mut jvp_p).unwrap();
        ace.jvp(&sys_m, u, &mut jvp_m).unwrap();
        for r in 0..d {
            let fd = (jvp_p[r] - jvp_m[r]) / (2.0 * h);
            let err = (d2_uv[r] - fd).abs();
            assert!(
                err < 1e-7 * (1.0 + fd.abs()),
                "{label}: D^2 B[u,v] FD mismatch at [{r}]: analytic={}, fd={fd}, err={err}",
                d2_uv[r]
            );
        }

        let mut vjp_p = vec![0.0; n_dof];
        let mut vjp_m = vec![0.0; n_dof];
        ace.vjp(&sys_p, &w, &mut vjp_p).unwrap();
        ace.vjp(&sys_m, &w, &mut vjp_m).unwrap();
        for c in 0..n_dof {
            let fd = (vjp_p[c] - vjp_m[c]) / (2.0 * h);
            let err = (hwv[c] - fd).abs();
            assert!(
                err < 1e-7 * (1.0 + fd.abs()),
                "{label}: weighted_hessian_vec FD mismatch at [{c}]: analytic={}, fd={fd}, err={err}",
                hwv[c]
            );
        }
    }

    #[test]
    fn ace_second_order_fd_symmetry_and_duality_all_modes() {
        // Distances span [1.19, 2.39]; with cutoff=2.8, width=0.6, pairs (1,2)=2.24 and (2,3)=2.39
        // sit strictly inside the smooth cutoff switching window [2.2, 2.8].
        let pos = [
            [0.0, 0.0, 0.0],
            [1.18, 0.14, -0.09],
            [-0.87, 0.92, 0.36],
            [0.41, -1.03, 0.88],
        ];
        let species = [6u32, 7, 1, 1];
        let u = [
            0.13, -0.27, 0.31, -0.19, 0.22, -0.14, 0.09, 0.25, -0.17, -0.21, 0.11, 0.18,
        ];
        let v = [
            -0.16, 0.24, -0.11, 0.28, -0.15, 0.21, -0.12, 0.19, 0.26, 0.14, -0.29, 0.08,
        ];

        let cases = [
            (
                "per_atom_none_gto_cos",
                Aggregation::PerAtom,
                Normalization::None,
                RadialBasisKind::Gto,
                CutoffSmoothing::ShiftedCosine { width: 0.6 },
            ),
            (
                "per_atom_l2unit_cheb_poly",
                Aggregation::PerAtom,
                Normalization::L2Unit,
                RadialBasisKind::Chebyshev,
                CutoffSmoothing::PolynomialC2 { width: 0.6 },
            ),
            (
                "per_atom_contractive_bessel_cos",
                Aggregation::PerAtom,
                Normalization::ContractiveL2,
                RadialBasisKind::SphericalBessel,
                CutoffSmoothing::ShiftedCosine { width: 0.6 },
            ),
            (
                "sys_mean_l2unit_gto_cos",
                Aggregation::SystemMean,
                Normalization::L2Unit,
                RadialBasisKind::Gto,
                CutoffSmoothing::ShiftedCosine { width: 0.6 },
            ),
            (
                "sys_sum_contractive_cheb_poly",
                Aggregation::SystemSum,
                Normalization::ContractiveL2,
                RadialBasisKind::Chebyshev,
                CutoffSmoothing::PolynomialC2 { width: 0.6 },
            ),
            (
                "species_mean_l2unit_bessel_poly",
                Aggregation::SpeciesMean,
                Normalization::L2Unit,
                RadialBasisKind::SphericalBessel,
                CutoffSmoothing::PolynomialC2 { width: 0.6 },
            ),
            (
                "species_leftover_contractive_gto_cos",
                Aggregation::SpeciesLeftover,
                Normalization::ContractiveL2,
                RadialBasisKind::Gto,
                CutoffSmoothing::ShiftedCosine { width: 0.6 },
            ),
            (
                "species_leftover_l2unit_cheb_cos",
                Aggregation::SpeciesLeftover,
                Normalization::L2Unit,
                RadialBasisKind::Chebyshev,
                CutoffSmoothing::ShiftedCosine { width: 0.6 },
            ),
        ];

        for (label, aggregation, normalization, radial_basis, smoothing) in cases {
            let ace = AceDescriptor::new(AceConfig {
                cutoff: 2.8,
                smoothing,
                gaussian_width: 0.35,
                max_radial: 3,
                max_angular: 3,
                radial_basis,
                species_vocab: vec![1, 6, 7],
                aggregation,
                normalization,
            })
            .unwrap();
            verify_second_order_contract(
                &ace,
                &pos,
                Some(&species),
                CellSpec::Free,
                None,
                &u,
                &v,
                label,
            );
        }
    }

    #[test]
    fn ace_second_order_pbc_frozen_polar_and_edge_cases() {
        // 1. Triclinic PBC with frozen atom 2 (moving_mask) + L2Unit + PerAtom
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
        let u_pbc = [0.15, -0.22, 0.19, -0.18, 0.27, -0.11, 0.12, 0.14, -0.25];
        let v_pbc = [-0.21, 0.13, 0.24, 0.16, -0.19, 0.22, -0.14, 0.26, 0.09];
        let ace_pbc = AceDescriptor::new(AceConfig {
            cutoff: 3.5,
            smoothing: CutoffSmoothing::PolynomialC2 { width: 0.6 },
            gaussian_width: 0.4,
            max_radial: 3,
            max_angular: 3,
            radial_basis: RadialBasisKind::Gto,
            species_vocab: Vec::new(),
            aggregation: Aggregation::PerAtom,
            normalization: Normalization::L2Unit,
        })
        .unwrap();
        verify_second_order_contract(
            &ace_pbc,
            &pbc_pos,
            None,
            cell,
            Some(&mask),
            &u_pbc,
            &v_pbc,
            "triclinic_pbc_frozen",
        );

        // 2. Exact polar-aligned geometry (pairs strictly on +z and -z axes, plus cutoff-window pair)
        let polar_pos = [
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 1.35],
            [0.0, 0.0, -1.55],
            [1.15, 0.0, 0.25],
        ];
        let u_pol = [
            0.21, -0.17, 0.13, -0.14, 0.25, -0.19, 0.18, 0.12, -0.23, -0.16, 0.22, 0.11,
        ];
        let v_pol = [
            -0.19, 0.16, -0.24, 0.22, -0.11, 0.17, -0.15, 0.21, 0.14, 0.13, -0.18, 0.26,
        ];
        let ace_pol = AceDescriptor::new(AceConfig {
            cutoff: 3.2,
            smoothing: CutoffSmoothing::ShiftedCosine { width: 0.6 },
            gaussian_width: 0.35,
            max_radial: 3,
            max_angular: 4,
            radial_basis: RadialBasisKind::Gto,
            species_vocab: Vec::new(),
            aggregation: Aggregation::SystemMean,
            normalization: Normalization::ContractiveL2,
        })
        .unwrap();
        verify_second_order_contract(
            &ace_pol,
            &polar_pos,
            None,
            CellSpec::Free,
            None,
            &u_pol,
            &v_pol,
            "polar_aligned",
        );

        // 3. Edge cases: empty system, all-frozen system, and dimension mismatches
        let empty_sys = SystemView::new(&[], None, CellSpec::Free, None).unwrap();
        let d_empty = ace_pol.dim_for_system(&empty_sys).unwrap();
        let d2_empty = ace_pol
            .compute_directional_second_derivative(&empty_sys, &[], &[])
            .unwrap();
        assert_eq!(d2_empty, vec![0.0; d_empty]);
        let h_empty = ace_pol
            .compute_weighted_hessian_vec(&empty_sys, &vec![1.0; d_empty], &[])
            .unwrap();
        assert!(h_empty.is_empty());

        let all_frozen = [false; 4];
        let frozen_sys =
            SystemView::new(&polar_pos, None, CellSpec::Free, Some(&all_frozen)).unwrap();
        let d_froz = ace_pol.dim_for_system(&frozen_sys).unwrap();
        let d2_froz = ace_pol
            .compute_directional_second_derivative(&frozen_sys, &[], &[])
            .unwrap();
        assert_eq!(d2_froz, vec![0.0; d_froz]);
        let h_froz = ace_pol
            .compute_weighted_hessian_vec(&frozen_sys, &vec![1.0; d_froz], &[])
            .unwrap();
        assert!(h_froz.is_empty());

        let pol_sys = SystemView::new(&polar_pos, None, CellSpec::Free, None).unwrap();
        assert!(
            ace_pol
                .compute_directional_second_derivative(&pol_sys, &[0.0; 3], &v_pol)
                .is_err()
        );
        assert!(
            ace_pol
                .compute_weighted_hessian_vec(&pol_sys, &[0.0; 1], &v_pol)
                .is_err()
        );
    }
}
