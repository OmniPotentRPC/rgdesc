//! Atomic Cluster Expansion (ACE \(\nu=3\)) scalar bispectrum descriptor with exact
//! analytic Jacobians and full periodic boundary condition support.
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
    lm_index, n_lm, real_spherical_harmonics_and_grad, CutoffSmoothing, RadialBasis,
    RadialBasisKind,
};
use crate::system::SystemView;
use crate::traits::Descriptor;
use ndarray::{Array2, ArrayViewMut2};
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
                if l3 <= l1 + l2 && (l1 + l2 + l3) % 2 == 0 {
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
            return Err(DescError::InvalidConfig("ACE cutoff must be positive".into()));
        }
        if config.max_radial == 0 {
            return Err(DescError::InvalidConfig("ACE max_radial must be >= 1".into()));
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
            for m1 in -(l1 as isize)..=(l1 as isize) {
                for m2 in -(l2 as isize)..=(l2 as isize) {
                    let m3 = m1 + m2;
                    if m3.abs() <= l3 as isize {
                        let c = cg(l1 as i32, m1 as i32, l2 as i32, m2 as i32, l3 as i32, m3 as i32);
                        if c.abs() > 1e-15 {
                            entries.push(CgEntry { m1, m2, m3, coeff: c });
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
                let (fc, dfc) = self.config.smoothing.eval_and_deriv(p.dist, self.config.cutoff);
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
fn accum_complex_adjoint_to_real(
    l: usize,
    m: isize,
    d_re: f64,
    d_im: f64,
    adj_real: &mut [f64],
) {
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
    let pref = (fact(l1 + l2 - l3)
        * fact(l1 - l2 + l3)
        * fact(-l1 + l2 + l3)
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
                    let mut sub_jac = jac_out.slice_mut(ndarray::s![row_off..row_off + self.d_atom, ..]);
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
                let vp = ace.compute(&SystemView::new(&pp, None, CellSpec::Free, None).unwrap()).unwrap();
                let vm = ace.compute(&SystemView::new(&pm, None, CellSpec::Free, None).unwrap()).unwrap();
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
}
