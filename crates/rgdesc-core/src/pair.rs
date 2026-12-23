//! Pairwise, inverse-distance, Morse, 3-body angular, and chiral descriptors with analytic Jacobians.
//!
//! Unifies `ChemGP/invdist.rs`, `gpr_optim/SexpatCF`, `rgsaddle/geodesic::MorseChart`,
//! and `anneal`'s pair/angular/chiral universal blocks.

use crate::error::DescError;
use crate::neighbors::{build_neighbor_list, mic_displacement};
use crate::schema::{Aggregation, DescriptorSchema, Normalization};
use crate::spherical::CutoffSmoothing;
use crate::system::SystemView;
use crate::traits::Descriptor;
use ndarray::ArrayViewMut2;
use rgsafemath_core::{blue_norm2, unit_roundoff};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};

/// Default regularization `u^2` (with `u = rgsafemath_core::unit_roundoff()`) for `InverseDistanceConfig`.
const INV_DIST_DEFAULT_EPS: f64 = unit_roundoff() * unit_roundoff();

/// First-order dual number `(v, d)` for exact forward-over-reverse 2nd derivatives.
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
    fn scale(self, s: f64) -> Self {
        Self {
            v: self.v * s,
            d: self.d * s,
        }
    }
    #[inline]
    fn exp(self) -> Self {
        let e = self.v.exp();
        Self {
            v: e,
            d: e * self.d,
        }
    }
}

#[inline]
fn dot3(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

#[inline]
fn dual_dot(a: [Dual; 3], b: [Dual; 3]) -> Dual {
    a[0].mul(b[0]).add(a[1].mul(b[1])).add(a[2].mul(b[2]))
}

#[inline]
fn dual_cross(a: [Dual; 3], b: [Dual; 3]) -> [Dual; 3] {
    [
        a[1].mul(b[2]).sub(a[2].mul(b[1])),
        a[2].mul(b[0]).sub(a[0].mul(b[2])),
        a[0].mul(b[1]).sub(a[1].mul(b[0])),
    ]
}

/// Exact Hessian-vector product `(nabla^2 q(r)) dv_v` for a radial function `q(r)` of `dv`.
#[inline]
fn radial_hessian_vec(dv: [f64; 3], r: f64, d1: f64, d2: f64, dv_v: [f64; 3]) -> [f64; 3] {
    let inv_r = 1.0 / r;
    let c1 = d1 * inv_r;
    let c2 = (d2 - c1) * (inv_r * inv_r) * dot3(dv, dv_v);
    [
        c1 * dv_v[0] + c2 * dv[0],
        c1 * dv_v[1] + c2 * dv[1],
        c1 * dv_v[2] + c2 * dv[2],
    ]
}

/// Exact Hessian-vector product `(nabla^2 (r^2 + eps)^{-1/2}) dv_v`.
#[inline]
fn invdist_hessian_vec(dv: [f64; 3], eps: f64, dv_v: [f64; 3]) -> [f64; 3] {
    let r2 = dot3(dv, dv) + eps;
    let inv_r = 1.0 / r2.sqrt();
    let inv_r3 = inv_r / r2;
    let scale_dv = 3.0 * dot3(dv, dv_v) / r2;
    [
        (-dv_v[0] + scale_dv * dv[0]) * inv_r3,
        (-dv_v[1] + scale_dv * dv[1]) * inv_r3,
        (-dv_v[2] + scale_dv * dv[2]) * inv_r3,
    ]
}

fn atom_to_moving_map(sys: &SystemView<'_>) -> Vec<Option<usize>> {
    let n = sys.n_atoms();
    let mut atom_to_mov: Vec<Option<usize>> = vec![None; n];
    let mut mc = 0usize;
    for i in 0..n {
        if sys.moving_mask.is_none_or(|m| m[i]) {
            atom_to_mov[i] = Some(mc);
            mc += 1;
        }
    }
    atom_to_mov
}

fn unpack_atom_disp(atom_to_mov: &[Option<usize>], vec: &[f64]) -> Vec<[f64; 3]> {
    atom_to_mov
        .iter()
        .map(|slot| match *slot {
            Some(m) => [vec[3 * m], vec[3 * m + 1], vec[3 * m + 2]],
            None => [0.0; 3],
        })
        .collect()
}

/// Dual 1-jet of a directed pair displacement `(vec, dist)` and smooth cutoff envelope.
#[derive(Debug, Clone, Copy)]
struct PairJet {
    r: Dual,
    inv_r: Dual,
    u: [Dual; 3],
    f: Dual,
    df: Dual,
}

impl PairJet {
    #[inline]
    fn new(
        vec: [f64; 3],
        dist: f64,
        dvec: [f64; 3],
        smoothing: CutoffSmoothing,
        cutoff: f64,
    ) -> Self {
        let inv_r_v = 1.0 / dist;
        let ux = vec[0] * inv_r_v;
        let uy = vec[1] * inv_r_v;
        let uz = vec[2] * inv_r_v;
        let dr = ux * dvec[0] + uy * dvec[1] + uz * dvec[2];
        let (fv, dfv, d2fv) = smoothing.eval_deriv_and_second(dist, cutoff);
        Self {
            r: Dual::new(dist, dr),
            inv_r: Dual::new(inv_r_v, -dr * inv_r_v * inv_r_v),
            u: [
                Dual::new(ux, (dvec[0] - dr * ux) * inv_r_v),
                Dual::new(uy, (dvec[1] - dr * uy) * inv_r_v),
                Dual::new(uz, (dvec[2] - dr * uz) * inv_r_v),
            ],
            f: Dual::new(fv, dfv * dr),
            df: Dual::new(dfv, d2fv * dr),
        }
    }
}

/// Exact Dual 1-jet of the gradient `(nabla_{va} T, nabla_{vb} T, nabla_{vc} T)` of the
/// permutation-invariant chiral triple moment
/// `T = inv_n * fa * fb * fc * det(ua, ub, uc) * (ra - rb) * (rb - rc) * (rc - ra)`.
fn chiral_triple_grad_jet(
    pa: &PairJet,
    pb: &PairJet,
    pc: &PairJet,
    inv_n: f64,
) -> ([Dual; 3], [Dual; 3], [Dual; 3]) {
    let rab = pa.r.sub(pb.r);
    let rbc = pb.r.sub(pc.r);
    let rca = pc.r.sub(pa.r);
    let r_asym = rab.mul(rbc).mul(rca);

    let da_dra = rbc.mul(pb.r.add(pc.r).sub(pa.r.scale(2.0)));
    let da_drb = rca.mul(pc.r.add(pa.r).sub(pb.r.scale(2.0)));
    let da_drc = rab.mul(pa.r.add(pb.r).sub(pc.r.scale(2.0)));

    let f_ab = pa.f.mul(pb.f);
    let f_bc = pb.f.mul(pc.f);
    let f_ca = pc.f.mul(pa.f);
    let f_abc = f_ab.mul(pc.f);

    let r_fac = f_abc.mul(r_asym).scale(inv_n);
    let dr_dra = pa
        .df
        .mul(f_bc)
        .mul(r_asym)
        .add(f_abc.mul(da_dra))
        .scale(inv_n);
    let dr_drb = pb
        .df
        .mul(f_ca)
        .mul(r_asym)
        .add(f_abc.mul(da_drb))
        .scale(inv_n);
    let dr_drc = pc
        .df
        .mul(f_ab)
        .mul(r_asym)
        .add(f_abc.mul(da_drc))
        .scale(inv_n);

    let u_bc = dual_cross(pb.u, pc.u);
    let u_ca = dual_cross(pc.u, pa.u);
    let u_ab = dual_cross(pa.u, pb.u);
    let det = dual_dot(u_ab, pc.u);

    let c_a = dr_dra.mul(det);
    let c_b = dr_drb.mul(det);
    let c_c = dr_drc.mul(det);
    let r_inv_a = r_fac.mul(pa.inv_r);
    let r_inv_b = r_fac.mul(pb.inv_r);
    let r_inv_c = r_fac.mul(pc.inv_r);

    let mut ga = [Dual::default(); 3];
    let mut gb = [Dual::default(); 3];
    let mut gc = [Dual::default(); 3];
    for ax in 0..3 {
        ga[ax] = c_a
            .mul(pa.u[ax])
            .add(r_inv_a.mul(u_bc[ax].sub(det.mul(pa.u[ax]))));
        gb[ax] = c_b
            .mul(pb.u[ax])
            .add(r_inv_b.mul(u_ca[ax].sub(det.mul(pb.u[ax]))));
        gc[ax] = c_c
            .mul(pc.u[ax])
            .add(r_inv_c.mul(u_ab[ax].sub(det.mul(pc.u[ax]))));
    }
    (ga, gb, gc)
}

/// Pair-type parameter map matching `ChemGP` and `gpr_optim` conventions.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PairScheme {
    pub mov_types: Vec<usize>,
    pub fro_types: Vec<usize>,
    pub pair_map: Vec<Vec<usize>>,
    pub n_params: usize,
    pub species: Vec<u32>,
}

/// Build the pair-type mapping from atomic numbers (matching `gpr_optim`/`ChemGP`).
pub fn build_pair_scheme(mov_species: &[u32], fro_species: &[u32]) -> PairScheme {
    let mut all_species: Vec<u32> = mov_species
        .iter()
        .chain(fro_species.iter())
        .copied()
        .collect();
    all_species.sort_unstable();
    all_species.dedup();

    let sp_to_type: BTreeMap<u32, usize> = all_species
        .iter()
        .enumerate()
        .map(|(i, &z)| (z, i))
        .collect();
    let mov_types: Vec<usize> = mov_species.iter().map(|z| sp_to_type[z]).collect();
    let fro_types: Vec<usize> = fro_species.iter().map(|z| sp_to_type[z]).collect();

    let n_types = all_species.len();
    let n_mov = mov_types.len();

    let mut used = BTreeSet::new();
    for j in 0..n_mov.saturating_sub(1) {
        for i in (j + 1)..n_mov {
            let (a, b) = if mov_types[j] <= mov_types[i] {
                (mov_types[j], mov_types[i])
            } else {
                (mov_types[i], mov_types[j])
            };
            used.insert((a, b));
        }
    }
    for &mt in &mov_types {
        for &ft in &fro_types {
            let (a, b) = if mt <= ft { (mt, ft) } else { (ft, mt) };
            used.insert((a, b));
        }
    }

    let sorted: Vec<(usize, usize)> = used.into_iter().collect();
    let n_params = sorted.len();
    let mut pair_map = vec![vec![0usize; n_types]; n_types];
    for (idx, &(a, b)) in sorted.iter().enumerate() {
        pair_map[a][b] = idx;
        pair_map[b][a] = idx;
    }

    PairScheme {
        mov_types,
        fro_types,
        pair_map,
        n_params,
        species: all_species,
    }
}

/// Inverse interatomic distance descriptor \(1 / \sqrt{r^2 + \epsilon}\) ordered as
/// Moving-Moving upper triangle `(j < i)` followed by Moving-Frozen pairs.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct InverseDistanceConfig {
    /// Small regularization \(\epsilon\) added to \(r^2\) to prevent singularity
    /// (defaults to `unit_roundoff().powi(2)`).
    pub eps: f64,
    /// Whether to include moving-frozen pairs (default `true`).
    pub include_moving_frozen: bool,
}

impl Default for InverseDistanceConfig {
    fn default() -> Self {
        Self {
            eps: INV_DIST_DEFAULT_EPS,
            include_moving_frozen: true,
        }
    }
}

#[derive(Debug, Clone)]
pub struct InverseDistanceDescriptor {
    config: InverseDistanceConfig,
    schema: DescriptorSchema,
}

impl InverseDistanceDescriptor {
    /// Return a reference to the underlying [`InverseDistanceConfig`].
    pub fn config(&self) -> &InverseDistanceConfig {
        &self.config
    }

    pub fn new(config: InverseDistanceConfig) -> Self {
        let params_json = serde_json::to_string(&config).unwrap_or_default();
        let schema = DescriptorSchema {
            family: "inverse_distance".into(),
            version: 1,
            dim: 0, // system-size dependent
            aggregation: Aggregation::PerAtom,
            normalization: Normalization::None,
            species_vocab: Vec::new(),
            params_json,
        };
        Self { config, schema }
    }
}

impl Descriptor for InverseDistanceDescriptor {
    fn schema(&self) -> &DescriptorSchema {
        &self.schema
    }

    fn dim_for_system(&self, sys: &SystemView<'_>) -> Result<usize, DescError> {
        let n_mov = sys.n_moving();
        let n_fro = if self.config.include_moving_frozen {
            sys.n_atoms() - n_mov
        } else {
            0
        };
        Ok(n_mov * n_mov.saturating_sub(1) / 2 + n_mov * n_fro)
    }

    fn eval(&self, sys: &SystemView<'_>, out: &mut [f64]) -> Result<(), DescError> {
        let d = self.dim_for_system(sys)?;
        if out.len() != d {
            return Err(DescError::DimensionMismatch {
                expected: d,
                got: out.len(),
            });
        }
        let mov = sys.moving_indices();
        let fro: Vec<usize> = match sys.moving_mask {
            None => Vec::new(),
            Some(m) => m
                .iter()
                .enumerate()
                .filter_map(|(i, &b)| (!b).then_some(i))
                .collect(),
        };

        let mut idx = 0usize;
        for mj in 0..mov.len() {
            let pj = sys.positions[mov[mj]];
            for mi in (mj + 1)..mov.len() {
                let dv = mic_displacement(&sys.cell, pj, sys.positions[mov[mi]])?;
                let r2 = dv[0] * dv[0] + dv[1] * dv[1] + dv[2] * dv[2] + self.config.eps;
                out[idx] = 1.0 / r2.sqrt();
                idx += 1;
            }
        }
        if self.config.include_moving_frozen {
            for &m_atom in &mov {
                let pm = sys.positions[m_atom];
                for &f_atom in &fro {
                    let dv = mic_displacement(&sys.cell, sys.positions[f_atom], pm)?;
                    let r2 = dv[0] * dv[0] + dv[1] * dv[1] + dv[2] * dv[2] + self.config.eps;
                    out[idx] = 1.0 / r2.sqrt();
                    idx += 1;
                }
            }
        }
        Ok(())
    }

    fn eval_with_jacobian(
        &self,
        sys: &SystemView<'_>,
        val_out: &mut [f64],
        jac_out: &mut ArrayViewMut2<'_, f64>,
    ) -> Result<(), DescError> {
        let d = self.dim_for_system(sys)?;
        let n_mov = sys.n_moving();
        let n_dof = 3 * n_mov;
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
        let mov = sys.moving_indices();
        let fro: Vec<usize> = match sys.moving_mask {
            None => Vec::new(),
            Some(m) => m
                .iter()
                .enumerate()
                .filter_map(|(i, &b)| (!b).then_some(i))
                .collect(),
        };

        let mut idx = 0usize;
        for mj in 0..mov.len() {
            let pj = sys.positions[mov[mj]];
            for mi in (mj + 1)..mov.len() {
                // dv = r_i - r_j
                let dv = mic_displacement(&sys.cell, pj, sys.positions[mov[mi]])?;
                let r2 = dv[0] * dv[0] + dv[1] * dv[1] + dv[2] * dv[2] + self.config.eps;
                let inv_r = 1.0 / r2.sqrt();
                let inv_r3 = inv_r / r2;
                val_out[idx] = inv_r;
                for ax in 0..3 {
                    let g = -dv[ax] * inv_r3;
                    jac_out[[idx, 3 * mi + ax]] = g;
                    jac_out[[idx, 3 * mj + ax]] = -g;
                }
                idx += 1;
            }
        }
        if self.config.include_moving_frozen {
            for (mj, &m_atom) in mov.iter().enumerate() {
                let pm = sys.positions[m_atom];
                for &f_atom in &fro {
                    // dv = r_m - r_f
                    let dv = mic_displacement(&sys.cell, sys.positions[f_atom], pm)?;
                    let r2 = dv[0] * dv[0] + dv[1] * dv[1] + dv[2] * dv[2] + self.config.eps;
                    let inv_r = 1.0 / r2.sqrt();
                    let inv_r3 = inv_r / r2;
                    val_out[idx] = inv_r;
                    for ax in 0..3 {
                        jac_out[[idx, 3 * mj + ax]] = -dv[ax] * inv_r3;
                    }
                    idx += 1;
                }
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
        let mov = sys.moving_indices();
        let fro: Vec<usize> = match sys.moving_mask {
            None => Vec::new(),
            Some(m) => m
                .iter()
                .enumerate()
                .filter_map(|(i, &b)| (!b).then_some(i))
                .collect(),
        };

        let mut idx = 0usize;
        for mj in 0..mov.len() {
            let pj = sys.positions[mov[mj]];
            for mi in (mj + 1)..mov.len() {
                let dv = mic_displacement(&sys.cell, pj, sys.positions[mov[mi]])?;
                let dv_u = [
                    u[3 * mi] - u[3 * mj],
                    u[3 * mi + 1] - u[3 * mj + 1],
                    u[3 * mi + 2] - u[3 * mj + 2],
                ];
                let dv_v = [
                    v[3 * mi] - v[3 * mj],
                    v[3 * mi + 1] - v[3 * mj + 1],
                    v[3 * mi + 2] - v[3 * mj + 2],
                ];
                let hv = invdist_hessian_vec(dv, self.config.eps, dv_v);
                out[idx] = dot3(dv_u, hv);
                idx += 1;
            }
        }
        if self.config.include_moving_frozen {
            for (mj, &m_atom) in mov.iter().enumerate() {
                let pm = sys.positions[m_atom];
                let dv_u = [u[3 * mj], u[3 * mj + 1], u[3 * mj + 2]];
                let dv_v = [v[3 * mj], v[3 * mj + 1], v[3 * mj + 2]];
                for &f_atom in &fro {
                    let dv = mic_displacement(&sys.cell, sys.positions[f_atom], pm)?;
                    let hv = invdist_hessian_vec(dv, self.config.eps, dv_v);
                    out[idx] = dot3(dv_u, hv);
                    idx += 1;
                }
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
        let mov = sys.moving_indices();
        let fro: Vec<usize> = match sys.moving_mask {
            None => Vec::new(),
            Some(m) => m
                .iter()
                .enumerate()
                .filter_map(|(i, &b)| (!b).then_some(i))
                .collect(),
        };

        let mut idx = 0usize;
        for mj in 0..mov.len() {
            let pj = sys.positions[mov[mj]];
            for mi in (mj + 1)..mov.len() {
                let wi = w[idx];
                if wi != 0.0 {
                    let dv = mic_displacement(&sys.cell, pj, sys.positions[mov[mi]])?;
                    let dv_v = [
                        v[3 * mi] - v[3 * mj],
                        v[3 * mi + 1] - v[3 * mj + 1],
                        v[3 * mi + 2] - v[3 * mj + 2],
                    ];
                    let hv = invdist_hessian_vec(dv, self.config.eps, dv_v);
                    for ax in 0..3 {
                        let g = wi * hv[ax];
                        out[3 * mi + ax] += g;
                        out[3 * mj + ax] -= g;
                    }
                }
                idx += 1;
            }
        }
        if self.config.include_moving_frozen {
            for (mj, &m_atom) in mov.iter().enumerate() {
                let pm = sys.positions[m_atom];
                let dv_v = [v[3 * mj], v[3 * mj + 1], v[3 * mj + 2]];
                for &f_atom in &fro {
                    let wi = w[idx];
                    if wi != 0.0 {
                        let dv = mic_displacement(&sys.cell, sys.positions[f_atom], pm)?;
                        let hv = invdist_hessian_vec(dv, self.config.eps, dv_v);
                        for ax in 0..3 {
                            out[3 * mj + ax] += wi * hv[ax];
                        }
                    }
                    idx += 1;
                }
            }
        }
        Ok(())
    }
}

/// Zhu-Thompson-Martinez Morse pair coordinate chart:
/// \(q_{ij}(r) = \exp(-\alpha (r - r_e)/r_e) + \beta\, r_e / r\) (matching `rgsaddle::geodesic`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MorsePairConfig {
    pub alpha: f64,
    pub beta: f64,
    pub r_eq: f64,
}

impl Default for MorsePairConfig {
    fn default() -> Self {
        Self {
            alpha: 1.7,
            beta: 0.01,
            r_eq: 1.5,
        }
    }
}

#[derive(Debug, Clone)]
pub struct MorsePairDescriptor {
    config: MorsePairConfig,
    schema: DescriptorSchema,
}

impl MorsePairDescriptor {
    /// Return a reference to the underlying [`MorsePairConfig`].
    pub fn config(&self) -> &MorsePairConfig {
        &self.config
    }

    pub fn new(config: MorsePairConfig) -> Result<Self, DescError> {
        if !config.r_eq.is_finite() || config.r_eq <= 0.0 {
            return Err(DescError::InvalidConfig("r_eq must be positive".into()));
        }
        let params_json = serde_json::to_string(&config).unwrap_or_default();
        let schema = DescriptorSchema {
            family: "morse_pair".into(),
            version: 1,
            dim: 0,
            aggregation: Aggregation::PerAtom,
            normalization: Normalization::None,
            species_vocab: Vec::new(),
            params_json,
        };
        Ok(Self { config, schema })
    }
}

impl Descriptor for MorsePairDescriptor {
    fn schema(&self) -> &DescriptorSchema {
        &self.schema
    }

    fn dim_for_system(&self, sys: &SystemView<'_>) -> Result<usize, DescError> {
        let n = sys.n_atoms();
        Ok(n * n.saturating_sub(1) / 2)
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
        let r_min = (2.0 * unit_roundoff()).sqrt() * self.config.r_eq;
        let mut idx = 0usize;
        for i in 0..n {
            for j in (i + 1)..n {
                let dv = mic_displacement(&sys.cell, sys.positions[i], sys.positions[j])?;
                let r = blue_norm2(&dv).max(r_min);
                let ex = (-self.config.alpha * (r - self.config.r_eq) / self.config.r_eq).exp();
                out[idx] = ex + self.config.beta * self.config.r_eq / r;
                idx += 1;
            }
        }
        Ok(())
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
        let atom_to_mov = atom_to_moving_map(sys);
        let r_min = (2.0 * unit_roundoff()).sqrt() * self.config.r_eq;

        let mut idx = 0usize;
        for i in 0..n {
            for j in (i + 1)..n {
                // dv = r_j - r_i
                let dv = mic_displacement(&sys.cell, sys.positions[i], sys.positions[j])?;
                let r = blue_norm2(&dv).max(r_min);
                let ex = (-self.config.alpha * (r - self.config.r_eq) / self.config.r_eq).exp();
                val_out[idx] = ex + self.config.beta * self.config.r_eq / r;
                let dq_dr = -(self.config.alpha / self.config.r_eq) * ex
                    - self.config.beta * self.config.r_eq / (r * r);
                let coeff = dq_dr / r;
                for ax in 0..3 {
                    let g = coeff * dv[ax];
                    if let Some(mj) = atom_to_mov[j] {
                        jac_out[[idx, 3 * mj + ax]] = g;
                    }
                    if let Some(mi) = atom_to_mov[i] {
                        jac_out[[idx, 3 * mi + ax]] = -g;
                    }
                }
                idx += 1;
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
        let n = sys.n_atoms();
        let atom_to_mov = atom_to_moving_map(sys);
        let u_atom = unpack_atom_disp(&atom_to_mov, u);
        let v_atom = unpack_atom_disp(&atom_to_mov, v);
        let r_min = (2.0 * unit_roundoff()).sqrt() * self.config.r_eq;
        let a_over_re = self.config.alpha / self.config.r_eq;
        let a2_over_re2 = a_over_re * a_over_re;

        let mut idx = 0usize;
        for i in 0..n {
            for j in (i + 1)..n {
                if atom_to_mov[i].is_none() && atom_to_mov[j].is_none() {
                    out[idx] = 0.0;
                    idx += 1;
                    continue;
                }
                let dv = mic_displacement(&sys.cell, sys.positions[i], sys.positions[j])?;
                let r = blue_norm2(&dv).max(r_min);
                let ex = (-self.config.alpha * (r - self.config.r_eq) / self.config.r_eq).exp();
                let r2 = r * r;
                let dq_dr = -a_over_re * ex - self.config.beta * self.config.r_eq / r2;
                let d2q_dr2 =
                    a2_over_re2 * ex + 2.0 * self.config.beta * self.config.r_eq / (r2 * r);
                let dv_u = [
                    u_atom[j][0] - u_atom[i][0],
                    u_atom[j][1] - u_atom[i][1],
                    u_atom[j][2] - u_atom[i][2],
                ];
                let dv_v = [
                    v_atom[j][0] - v_atom[i][0],
                    v_atom[j][1] - v_atom[i][1],
                    v_atom[j][2] - v_atom[i][2],
                ];
                let hv = radial_hessian_vec(dv, r, dq_dr, d2q_dr2, dv_v);
                out[idx] = dot3(dv_u, hv);
                idx += 1;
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
        let atom_to_mov = atom_to_moving_map(sys);
        let v_atom = unpack_atom_disp(&atom_to_mov, v);
        let r_min = (2.0 * unit_roundoff()).sqrt() * self.config.r_eq;
        let a_over_re = self.config.alpha / self.config.r_eq;
        let a2_over_re2 = a_over_re * a_over_re;

        let mut idx = 0usize;
        for i in 0..n {
            for j in (i + 1)..n {
                let wi = w[idx];
                if wi != 0.0 && (atom_to_mov[i].is_some() || atom_to_mov[j].is_some()) {
                    let dv = mic_displacement(&sys.cell, sys.positions[i], sys.positions[j])?;
                    let r = blue_norm2(&dv).max(r_min);
                    let ex = (-self.config.alpha * (r - self.config.r_eq) / self.config.r_eq).exp();
                    let r2 = r * r;
                    let dq_dr = -a_over_re * ex - self.config.beta * self.config.r_eq / r2;
                    let d2q_dr2 =
                        a2_over_re2 * ex + 2.0 * self.config.beta * self.config.r_eq / (r2 * r);
                    let dv_v = [
                        v_atom[j][0] - v_atom[i][0],
                        v_atom[j][1] - v_atom[i][1],
                        v_atom[j][2] - v_atom[i][2],
                    ];
                    let hv = radial_hessian_vec(dv, r, dq_dr, d2q_dr2, dv_v);
                    for ax in 0..3 {
                        let g = wi * hv[ax];
                        if let Some(mj) = atom_to_mov[j] {
                            out[3 * mj + ax] += g;
                        }
                        if let Some(mi) = atom_to_mov[i] {
                            out[3 * mi + ax] -= g;
                        }
                    }
                }
                idx += 1;
            }
        }
        Ok(())
    }
}

/// Smooth permutation-invariant radial pair spectrum + 3-body angular spectrum + chiral moment
/// (unified differentiable replacement for `anneal/src/descriptor_space/universal.rs` geometric blocks).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PairAngularChiralConfig {
    pub cutoff: f64,
    pub smoothing: CutoffSmoothing,
    pub n_radial_bins: usize,
    pub n_angular_bins: usize,
    pub include_chiral: bool,
}

impl Default for PairAngularChiralConfig {
    fn default() -> Self {
        Self {
            cutoff: 4.5,
            smoothing: CutoffSmoothing::ShiftedCosine { width: 0.5 },
            n_radial_bins: 12,
            n_angular_bins: 8,
            include_chiral: true,
        }
    }
}

#[derive(Debug, Clone)]
pub struct PairAngularChiralDescriptor {
    config: PairAngularChiralConfig,
    schema: DescriptorSchema,
    dim: usize,
}

impl PairAngularChiralDescriptor {
    pub fn new(config: PairAngularChiralConfig) -> Result<Self, DescError> {
        if !config.cutoff.is_finite() || config.cutoff <= 0.0 {
            return Err(DescError::InvalidConfig("cutoff must be positive".into()));
        }
        if config.n_radial_bins == 0 {
            return Err(DescError::InvalidConfig(
                "n_radial_bins must be >= 1".into(),
            ));
        }
        let dim = config.n_radial_bins + config.n_angular_bins + usize::from(config.include_chiral);
        let params_json = serde_json::to_string(&config).unwrap_or_default();
        let schema = DescriptorSchema {
            family: "pair_angular_chiral".into(),
            version: 1,
            dim,
            aggregation: Aggregation::SystemMean,
            normalization: Normalization::None,
            species_vocab: Vec::new(),
            params_json,
        };
        Ok(Self {
            config,
            schema,
            dim,
        })
    }
}

impl Descriptor for PairAngularChiralDescriptor {
    fn schema(&self) -> &DescriptorSchema {
        &self.schema
    }

    fn dim_for_system(&self, _sys: &SystemView<'_>) -> Result<usize, DescError> {
        Ok(self.dim)
    }

    fn eval(&self, sys: &SystemView<'_>, out: &mut [f64]) -> Result<(), DescError> {
        if out.len() != self.dim {
            return Err(DescError::DimensionMismatch {
                expected: self.dim,
                got: out.len(),
            });
        }
        out.fill(0.0);
        let n = sys.n_atoms();
        if n == 0 {
            return Ok(());
        }
        let nl = build_neighbor_list(sys, self.config.cutoff)?;
        let inv_n = 1.0 / (n as f64);

        let nr = self.config.n_radial_bins;
        let dr = self.config.cutoff / (nr as f64);
        let inv_2sig2 = 0.5 / (dr * dr);

        // 1. Smooth Gaussian radial pair histogram
        for p in &nl.pairs {
            let (fc, _) = self
                .config
                .smoothing
                .eval_and_deriv(p.dist, self.config.cutoff);
            for b in 0..nr {
                let center = (b as f64 + 0.5) * dr;
                let diff = p.dist - center;
                out[b] += inv_n * fc * (-inv_2sig2 * diff * diff).exp();
            }
        }

        // 2. Smooth 3-body cos(theta) angular histogram
        let na = self.config.n_angular_bins;
        if na > 0 {
            let da = 2.0 / (na as f64);
            let inv_2siga2 = 0.5 / (da * da);
            for i in 0..n {
                let nbrs = nl.neighbors_of(i);
                for a in 0..nbrs.len() {
                    let pa = nbrs[a];
                    let (fa, _) = self
                        .config
                        .smoothing
                        .eval_and_deriv(pa.dist, self.config.cutoff);
                    for b in (a + 1)..nbrs.len() {
                        let pb = nbrs[b];
                        let (fb, _) = self
                            .config
                            .smoothing
                            .eval_and_deriv(pb.dist, self.config.cutoff);
                        let w = inv_n * fa * fb;
                        let cos_th =
                            (pa.vec[0] * pb.vec[0] + pa.vec[1] * pb.vec[1] + pa.vec[2] * pb.vec[2])
                                / (pa.dist * pb.dist);
                        for k in 0..na {
                            let c = -1.0 + (k as f64 + 0.5) * da;
                            let diff = cos_th - c;
                            out[nr + k] += w * (-inv_2siga2 * diff * diff).exp();
                        }
                    }
                }
            }
        }

        // 3. Smooth pseudoscalar chiral moment (odd under improper reflection, SO(3) invariant)
        if self.config.include_chiral {
            let mut chiral = 0.0;
            for i in 0..n {
                let nbrs = nl.neighbors_of(i);
                let m = nbrs.len().min(8);
                for a in 0..m {
                    let pa = nbrs[a];
                    let (fa, _) = self
                        .config
                        .smoothing
                        .eval_and_deriv(pa.dist, self.config.cutoff);
                    for b in (a + 1)..m {
                        let pb = nbrs[b];
                        let (fb, _) = self
                            .config
                            .smoothing
                            .eval_and_deriv(pb.dist, self.config.cutoff);
                        for c in (b + 1)..m {
                            let pc = nbrs[c];
                            let (fc, _) = self
                                .config
                                .smoothing
                                .eval_and_deriv(pc.dist, self.config.cutoff);
                            // Scalar triple product weighted by ordered distance difference
                            let cr = [
                                pa.vec[1] * pb.vec[2] - pa.vec[2] * pb.vec[1],
                                pa.vec[2] * pb.vec[0] - pa.vec[0] * pb.vec[2],
                                pa.vec[0] * pb.vec[1] - pa.vec[1] * pb.vec[0],
                            ];
                            let det = cr[0] * pc.vec[0] + cr[1] * pc.vec[1] + cr[2] * pc.vec[2];
                            let r_asym =
                                (pa.dist - pb.dist) * (pb.dist - pc.dist) * (pc.dist - pa.dist);
                            chiral +=
                                inv_n * fa * fb * fc * det * r_asym / (pa.dist * pb.dist * pc.dist);
                        }
                    }
                }
            }
            out[nr + na] = chiral;
        }
        Ok(())
    }

    fn eval_with_jacobian(
        &self,
        sys: &SystemView<'_>,
        val_out: &mut [f64],
        jac_out: &mut ArrayViewMut2<'_, f64>,
    ) -> Result<(), DescError> {
        let n_mov = sys.n_moving();
        let n_dof = 3 * n_mov;
        if val_out.len() != self.dim {
            return Err(DescError::DimensionMismatch {
                expected: self.dim,
                got: val_out.len(),
            });
        }
        if jac_out.nrows() != self.dim || jac_out.ncols() != n_dof {
            return Err(DescError::DimensionMismatch {
                expected: self.dim * n_dof,
                got: jac_out.len(),
            });
        }
        self.eval(sys, val_out)?;
        jac_out.fill(0.0);

        let n = sys.n_atoms();
        if n == 0 {
            return Ok(());
        }
        let nl = build_neighbor_list(sys, self.config.cutoff)?;
        let inv_n = 1.0 / (n as f64);
        let atom_to_mov = atom_to_moving_map(sys);

        // Exact analytic Jacobian for radial bins
        let nr = self.config.n_radial_bins;
        let dr = self.config.cutoff / (nr as f64);
        let inv_2sig2 = 0.5 / (dr * dr);
        for p in &nl.pairs {
            let (fc, dfc) = self
                .config
                .smoothing
                .eval_and_deriv(p.dist, self.config.cutoff);
            let mi = atom_to_mov[p.i];
            let mj = atom_to_mov[p.j];
            if mi.is_none() && mj.is_none() {
                continue;
            }
            let inv_r = 1.0 / p.dist;
            for b in 0..nr {
                let center = (b as f64 + 0.5) * dr;
                let diff = p.dist - center;
                let ex = (-inv_2sig2 * diff * diff).exp();
                let d_dr = inv_n * (dfc - fc * 2.0 * inv_2sig2 * diff) * ex;
                let coeff = d_dr * inv_r;
                for ax in 0..3 {
                    let g = coeff * p.vec[ax];
                    if let Some(sj) = mj {
                        jac_out[[b, 3 * sj + ax]] += g;
                    }
                    if let Some(si) = mi {
                        jac_out[[b, 3 * si + ax]] -= g;
                    }
                }
            }
        }

        // Exact analytic Jacobian for 3-body angular bins
        let na = self.config.n_angular_bins;
        if na > 0 {
            let da = 2.0 / (na as f64);
            let inv_2siga2 = 0.5 / (da * da);
            for i in 0..n {
                let mi = atom_to_mov[i];
                let nbrs = nl.neighbors_of(i);
                for a in 0..nbrs.len() {
                    let pa = nbrs[a];
                    let ma = atom_to_mov[pa.j];
                    let (fa, dfa) = self
                        .config
                        .smoothing
                        .eval_and_deriv(pa.dist, self.config.cutoff);
                    let inv_ra = 1.0 / pa.dist;
                    let ua = [pa.vec[0] * inv_ra, pa.vec[1] * inv_ra, pa.vec[2] * inv_ra];
                    for b in (a + 1)..nbrs.len() {
                        let pb = nbrs[b];
                        let mb = atom_to_mov[pb.j];
                        if mi.is_none() && ma.is_none() && mb.is_none() {
                            continue;
                        }
                        let (fb, dfb) = self
                            .config
                            .smoothing
                            .eval_and_deriv(pb.dist, self.config.cutoff);
                        let inv_rb = 1.0 / pb.dist;
                        let ub = [pb.vec[0] * inv_rb, pb.vec[1] * inv_rb, pb.vec[2] * inv_rb];
                        let cos_th = ua[0] * ub[0] + ua[1] * ub[1] + ua[2] * ub[2];
                        let dcos_dva = [
                            (ub[0] - cos_th * ua[0]) * inv_ra,
                            (ub[1] - cos_th * ua[1]) * inv_ra,
                            (ub[2] - cos_th * ua[2]) * inv_ra,
                        ];
                        let dcos_dvb = [
                            (ua[0] - cos_th * ub[0]) * inv_rb,
                            (ua[1] - cos_th * ub[1]) * inv_rb,
                            (ua[2] - cos_th * ub[2]) * inv_rb,
                        ];
                        for k in 0..na {
                            let c = -1.0 + (k as f64 + 0.5) * da;
                            let diff = cos_th - c;
                            let ex = (-inv_2siga2 * diff * diff).exp();
                            let dex_dcos = -2.0 * inv_2siga2 * diff * ex;
                            for ax in 0..3 {
                                let ga = inv_n
                                    * (dfa * ua[ax] * fb * ex + fa * fb * dex_dcos * dcos_dva[ax]);
                                let gb = inv_n
                                    * (fa * dfb * ub[ax] * ex + fa * fb * dex_dcos * dcos_dvb[ax]);
                                if let Some(sa) = ma {
                                    jac_out[[nr + k, 3 * sa + ax]] += ga;
                                }
                                if let Some(sb) = mb {
                                    jac_out[[nr + k, 3 * sb + ax]] += gb;
                                }
                                if let Some(si) = mi {
                                    jac_out[[nr + k, 3 * si + ax]] -= ga + gb;
                                }
                            }
                        }
                    }
                }
            }
        }

        // Exact analytic Jacobian for the chiral scalar moment
        if self.config.include_chiral {
            for i in 0..n {
                let mi = atom_to_mov[i];
                let nbrs = nl.neighbors_of(i);
                let m = nbrs.len().min(8);
                if m < 3 {
                    continue;
                }
                let jets: Vec<PairJet> = nbrs[..m]
                    .iter()
                    .map(|p| {
                        PairJet::new(
                            p.vec,
                            p.dist,
                            [0.0; 3],
                            self.config.smoothing,
                            self.config.cutoff,
                        )
                    })
                    .collect();
                for a in 0..m {
                    let ma = atom_to_mov[nbrs[a].j];
                    for b in (a + 1)..m {
                        let mb = atom_to_mov[nbrs[b].j];
                        for c in (b + 1)..m {
                            let mc = atom_to_mov[nbrs[c].j];
                            if mi.is_none() && ma.is_none() && mb.is_none() && mc.is_none() {
                                continue;
                            }
                            let (ga, gb, gc) =
                                chiral_triple_grad_jet(&jets[a], &jets[b], &jets[c], inv_n);
                            for ax in 0..3 {
                                if let Some(sa) = ma {
                                    jac_out[[nr + na, 3 * sa + ax]] += ga[ax].v;
                                }
                                if let Some(sb) = mb {
                                    jac_out[[nr + na, 3 * sb + ax]] += gb[ax].v;
                                }
                                if let Some(sc) = mc {
                                    jac_out[[nr + na, 3 * sc + ax]] += gc[ax].v;
                                }
                                if let Some(si) = mi {
                                    jac_out[[nr + na, 3 * si + ax]] -=
                                        ga[ax].v + gb[ax].v + gc[ax].v;
                                }
                            }
                        }
                    }
                }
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
        if out.len() != self.dim {
            return Err(DescError::DimensionMismatch {
                expected: self.dim,
                got: out.len(),
            });
        }
        out.fill(0.0);
        let n = sys.n_atoms();
        if n == 0 {
            return Ok(());
        }
        let nl = build_neighbor_list(sys, self.config.cutoff)?;
        let inv_n = 1.0 / (n as f64);
        let atom_to_mov = atom_to_moving_map(sys);
        let u_atom = unpack_atom_disp(&atom_to_mov, u);
        let v_atom = unpack_atom_disp(&atom_to_mov, v);

        // 1. Radial Gaussian histogram 2nd directional derivative
        let nr = self.config.n_radial_bins;
        let dr = self.config.cutoff / (nr as f64);
        let inv_2sig2 = 0.5 / (dr * dr);
        for p in &nl.pairs {
            if p.i == p.j || (atom_to_mov[p.i].is_none() && atom_to_mov[p.j].is_none()) {
                continue;
            }
            let (fc, dfc, d2fc) = self
                .config
                .smoothing
                .eval_deriv_and_second(p.dist, self.config.cutoff);
            let dv_u = [
                u_atom[p.j][0] - u_atom[p.i][0],
                u_atom[p.j][1] - u_atom[p.i][1],
                u_atom[p.j][2] - u_atom[p.i][2],
            ];
            let dv_v = [
                v_atom[p.j][0] - v_atom[p.i][0],
                v_atom[p.j][1] - v_atom[p.i][1],
                v_atom[p.j][2] - v_atom[p.i][2],
            ];
            for b in 0..nr {
                let center = (b as f64 + 0.5) * dr;
                let diff = p.dist - center;
                let ex = (-inv_2sig2 * diff * diff).exp();
                let a = -2.0 * inv_2sig2 * diff;
                let dg = a * ex;
                let d2g = (a * a - 2.0 * inv_2sig2) * ex;
                let dphi = inv_n * (dfc * ex + fc * dg);
                let d2phi = inv_n * (d2fc * ex + 2.0 * dfc * dg + fc * d2g);
                let hv = radial_hessian_vec(p.vec, p.dist, dphi, d2phi, dv_v);
                out[b] += dot3(dv_u, hv);
            }
        }

        // 2 & 3. 3-body angular histogram & chiral moment via Dual 1-jets of exact gradients
        let na = self.config.n_angular_bins;
        if na > 0 || self.config.include_chiral {
            let da = if na > 0 { 2.0 / (na as f64) } else { 0.0 };
            let inv_2siga2 = if na > 0 { 0.5 / (da * da) } else { 0.0 };
            for i in 0..n {
                let mi = atom_to_mov[i];
                let nbrs = nl.neighbors_of(i);
                let n_jets = if na > 0 {
                    nbrs.len()
                } else {
                    nbrs.len().min(8)
                };
                if n_jets < 2 {
                    continue;
                }
                let jets: Vec<PairJet> = nbrs[..n_jets]
                    .iter()
                    .map(|p| {
                        let dv_v = [
                            v_atom[p.j][0] - v_atom[i][0],
                            v_atom[p.j][1] - v_atom[i][1],
                            v_atom[p.j][2] - v_atom[i][2],
                        ];
                        PairJet::new(
                            p.vec,
                            p.dist,
                            dv_v,
                            self.config.smoothing,
                            self.config.cutoff,
                        )
                    })
                    .collect();

                if na > 0 {
                    for a in 0..nbrs.len() {
                        let pa_j = nbrs[a].j;
                        let ma = atom_to_mov[pa_j];
                        let dva_u = [
                            u_atom[pa_j][0] - u_atom[i][0],
                            u_atom[pa_j][1] - u_atom[i][1],
                            u_atom[pa_j][2] - u_atom[i][2],
                        ];
                        let ja = &jets[a];
                        for b in (a + 1)..nbrs.len() {
                            let pb_j = nbrs[b].j;
                            let mb = atom_to_mov[pb_j];
                            if mi.is_none() && ma.is_none() && mb.is_none() {
                                continue;
                            }
                            let dvb_u = [
                                u_atom[pb_j][0] - u_atom[i][0],
                                u_atom[pb_j][1] - u_atom[i][1],
                                u_atom[pb_j][2] - u_atom[i][2],
                            ];
                            let jb = &jets[b];
                            let cos_th = dual_dot(ja.u, jb.u);
                            let mut dcos_dva = [Dual::default(); 3];
                            let mut dcos_dvb = [Dual::default(); 3];
                            for ax in 0..3 {
                                dcos_dva[ax] = jb.u[ax].sub(cos_th.mul(ja.u[ax])).mul(ja.inv_r);
                                dcos_dvb[ax] = ja.u[ax].sub(cos_th.mul(jb.u[ax])).mul(jb.inv_r);
                            }
                            let fa_fb = ja.f.mul(jb.f);
                            let dfa_fb = ja.df.mul(jb.f);
                            let fa_dfb = ja.f.mul(jb.df);
                            for k in 0..na {
                                let c = -1.0 + (k as f64 + 0.5) * da;
                                let diff = cos_th.sub(Dual::constant(c));
                                let ex = diff.mul(diff).scale(-inv_2siga2).exp();
                                let dex_dcos = diff.mul(ex).scale(-2.0 * inv_2siga2);
                                let c_a_rad = dfa_fb.mul(ex).scale(inv_n);
                                let c_b_rad = fa_dfb.mul(ex).scale(inv_n);
                                let c_ang = fa_fb.mul(dex_dcos).scale(inv_n);
                                let mut acc = 0.0;
                                for ax in 0..3 {
                                    let ga = c_a_rad.mul(ja.u[ax]).add(c_ang.mul(dcos_dva[ax]));
                                    let gb = c_b_rad.mul(jb.u[ax]).add(c_ang.mul(dcos_dvb[ax]));
                                    acc += dva_u[ax] * ga.d + dvb_u[ax] * gb.d;
                                }
                                out[nr + k] += acc;
                            }
                        }
                    }
                }

                if self.config.include_chiral {
                    let m = nbrs.len().min(8);
                    if m >= 3 {
                        for a in 0..m {
                            let pa_j = nbrs[a].j;
                            let ma = atom_to_mov[pa_j];
                            let dva_u = [
                                u_atom[pa_j][0] - u_atom[i][0],
                                u_atom[pa_j][1] - u_atom[i][1],
                                u_atom[pa_j][2] - u_atom[i][2],
                            ];
                            for b in (a + 1)..m {
                                let pb_j = nbrs[b].j;
                                let mb = atom_to_mov[pb_j];
                                let dvb_u = [
                                    u_atom[pb_j][0] - u_atom[i][0],
                                    u_atom[pb_j][1] - u_atom[i][1],
                                    u_atom[pb_j][2] - u_atom[i][2],
                                ];
                                for c in (b + 1)..m {
                                    let pc_j = nbrs[c].j;
                                    let mc = atom_to_mov[pc_j];
                                    if mi.is_none() && ma.is_none() && mb.is_none() && mc.is_none()
                                    {
                                        continue;
                                    }
                                    let dvc_u = [
                                        u_atom[pc_j][0] - u_atom[i][0],
                                        u_atom[pc_j][1] - u_atom[i][1],
                                        u_atom[pc_j][2] - u_atom[i][2],
                                    ];
                                    let (ga, gb, gc) =
                                        chiral_triple_grad_jet(&jets[a], &jets[b], &jets[c], inv_n);
                                    for ax in 0..3 {
                                        out[nr + na] += dva_u[ax] * ga[ax].d
                                            + dvb_u[ax] * gb[ax].d
                                            + dvc_u[ax] * gc[ax].d;
                                    }
                                }
                            }
                        }
                    }
                }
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
        let n_dof = 3 * sys.n_moving();
        if w.len() != self.dim {
            return Err(DescError::DimensionMismatch {
                expected: self.dim,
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
        if n == 0 {
            return Ok(());
        }
        let nl = build_neighbor_list(sys, self.config.cutoff)?;
        let inv_n = 1.0 / (n as f64);
        let atom_to_mov = atom_to_moving_map(sys);
        let v_atom = unpack_atom_disp(&atom_to_mov, v);

        // 1. Radial Gaussian histogram weighted HVP
        let nr = self.config.n_radial_bins;
        let dr = self.config.cutoff / (nr as f64);
        let inv_2sig2 = 0.5 / (dr * dr);
        for p in &nl.pairs {
            let mi = atom_to_mov[p.i];
            let mj = atom_to_mov[p.j];
            if p.i == p.j || (mi.is_none() && mj.is_none()) {
                continue;
            }
            let (fc, dfc, d2fc) = self
                .config
                .smoothing
                .eval_deriv_and_second(p.dist, self.config.cutoff);
            let dv_v = [
                v_atom[p.j][0] - v_atom[p.i][0],
                v_atom[p.j][1] - v_atom[p.i][1],
                v_atom[p.j][2] - v_atom[p.i][2],
            ];
            let mut f_ij = [0.0f64; 3];
            for b in 0..nr {
                let wb = w[b];
                if wb == 0.0 {
                    continue;
                }
                let center = (b as f64 + 0.5) * dr;
                let diff = p.dist - center;
                let ex = (-inv_2sig2 * diff * diff).exp();
                let a = -2.0 * inv_2sig2 * diff;
                let dg = a * ex;
                let d2g = (a * a - 2.0 * inv_2sig2) * ex;
                let dphi = inv_n * (dfc * ex + fc * dg);
                let d2phi = inv_n * (d2fc * ex + 2.0 * dfc * dg + fc * d2g);
                let hv = radial_hessian_vec(p.vec, p.dist, dphi, d2phi, dv_v);
                f_ij[0] += wb * hv[0];
                f_ij[1] += wb * hv[1];
                f_ij[2] += wb * hv[2];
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

        // 2 & 3. 3-body angular histogram & chiral moment weighted HVP
        let na = self.config.n_angular_bins;
        let w_chiral = if self.config.include_chiral {
            w[nr + na]
        } else {
            0.0
        };
        let need_chiral = self.config.include_chiral && w_chiral != 0.0;
        if na > 0 || need_chiral {
            let da = if na > 0 { 2.0 / (na as f64) } else { 0.0 };
            let inv_2siga2 = if na > 0 { 0.5 / (da * da) } else { 0.0 };
            for i in 0..n {
                let mi = atom_to_mov[i];
                let nbrs = nl.neighbors_of(i);
                let n_jets = if na > 0 {
                    nbrs.len()
                } else {
                    nbrs.len().min(8)
                };
                if n_jets < 2 {
                    continue;
                }
                let jets: Vec<PairJet> = nbrs[..n_jets]
                    .iter()
                    .map(|p| {
                        let dv_v = [
                            v_atom[p.j][0] - v_atom[i][0],
                            v_atom[p.j][1] - v_atom[i][1],
                            v_atom[p.j][2] - v_atom[i][2],
                        ];
                        PairJet::new(
                            p.vec,
                            p.dist,
                            dv_v,
                            self.config.smoothing,
                            self.config.cutoff,
                        )
                    })
                    .collect();

                if na > 0 {
                    for a in 0..nbrs.len() {
                        let ma = atom_to_mov[nbrs[a].j];
                        let ja = &jets[a];
                        for b in (a + 1)..nbrs.len() {
                            let mb = atom_to_mov[nbrs[b].j];
                            if mi.is_none() && ma.is_none() && mb.is_none() {
                                continue;
                            }
                            let jb = &jets[b];
                            let cos_th = dual_dot(ja.u, jb.u);
                            let mut dcos_dva = [Dual::default(); 3];
                            let mut dcos_dvb = [Dual::default(); 3];
                            for ax in 0..3 {
                                dcos_dva[ax] = jb.u[ax].sub(cos_th.mul(ja.u[ax])).mul(ja.inv_r);
                                dcos_dvb[ax] = ja.u[ax].sub(cos_th.mul(jb.u[ax])).mul(jb.inv_r);
                            }
                            let fa_fb = ja.f.mul(jb.f);
                            let dfa_fb = ja.df.mul(jb.f);
                            let fa_dfb = ja.f.mul(jb.df);
                            let mut ha = [0.0f64; 3];
                            let mut hb = [0.0f64; 3];
                            for k in 0..na {
                                let wk = w[nr + k];
                                if wk == 0.0 {
                                    continue;
                                }
                                let c = -1.0 + (k as f64 + 0.5) * da;
                                let diff = cos_th.sub(Dual::constant(c));
                                let ex = diff.mul(diff).scale(-inv_2siga2).exp();
                                let dex_dcos = diff.mul(ex).scale(-2.0 * inv_2siga2);
                                let c_a_rad = dfa_fb.mul(ex).scale(inv_n);
                                let c_b_rad = fa_dfb.mul(ex).scale(inv_n);
                                let c_ang = fa_fb.mul(dex_dcos).scale(inv_n);
                                for ax in 0..3 {
                                    let ga = c_a_rad.mul(ja.u[ax]).add(c_ang.mul(dcos_dva[ax]));
                                    let gb = c_b_rad.mul(jb.u[ax]).add(c_ang.mul(dcos_dvb[ax]));
                                    ha[ax] += wk * ga.d;
                                    hb[ax] += wk * gb.d;
                                }
                            }
                            for ax in 0..3 {
                                if let Some(sa) = ma {
                                    out[3 * sa + ax] += ha[ax];
                                }
                                if let Some(sb) = mb {
                                    out[3 * sb + ax] += hb[ax];
                                }
                                if let Some(si) = mi {
                                    out[3 * si + ax] -= ha[ax] + hb[ax];
                                }
                            }
                        }
                    }
                }

                if need_chiral {
                    let m = nbrs.len().min(8);
                    if m >= 3 {
                        for a in 0..m {
                            let ma = atom_to_mov[nbrs[a].j];
                            for b in (a + 1)..m {
                                let mb = atom_to_mov[nbrs[b].j];
                                for c in (b + 1)..m {
                                    let mc = atom_to_mov[nbrs[c].j];
                                    if mi.is_none() && ma.is_none() && mb.is_none() && mc.is_none()
                                    {
                                        continue;
                                    }
                                    let (ga, gb, gc) =
                                        chiral_triple_grad_jet(&jets[a], &jets[b], &jets[c], inv_n);
                                    for ax in 0..3 {
                                        let fa = w_chiral * ga[ax].d;
                                        let fb = w_chiral * gb[ax].d;
                                        let fc = w_chiral * gc[ax].d;
                                        if let Some(sa) = ma {
                                            out[3 * sa + ax] += fa;
                                        }
                                        if let Some(sb) = mb {
                                            out[3 * sb + ax] += fb;
                                        }
                                        if let Some(sc) = mc {
                                            out[3 * sc + ax] += fc;
                                        }
                                        if let Some(si) = mi {
                                            out[3 * si + ax] -= fa + fb + fc;
                                        }
                                    }
                                }
                            }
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
    fn invdist_and_morse_fd_jacobians() {
        let pos = [
            [0.0, 0.0, 0.0],
            [1.4, 0.2, -0.1],
            [0.5, 1.6, 0.7],
            [-1.1, 0.8, 0.9],
        ];
        let mask = [true, true, true, false];
        let sys = SystemView::new(&pos, None, CellSpec::Free, Some(&mask)).unwrap();

        let invd = InverseDistanceDescriptor::new(InverseDistanceConfig::default());
        let (v, j) = invd.compute_with_jacobian(&sys).unwrap();
        assert_eq!(v.len(), 3 + 3); // 3 MM + 3 MF
        let h = 1e-6;
        for m in 0..3 {
            for ax in 0..3 {
                let mut pp = pos;
                let mut pm = pos;
                pp[m][ax] += h;
                pm[m][ax] -= h;
                let vp = invd
                    .compute(&SystemView::new(&pp, None, CellSpec::Free, Some(&mask)).unwrap())
                    .unwrap();
                let vm = invd
                    .compute(&SystemView::new(&pm, None, CellSpec::Free, Some(&mask)).unwrap())
                    .unwrap();
                for r in 0..v.len() {
                    let fd = (vp[r] - vm[r]) / (2.0 * h);
                    assert!((j[[r, 3 * m + ax]] - fd).abs() < 1e-7);
                }
            }
        }

        let morse = MorsePairDescriptor::new(MorsePairConfig::default()).unwrap();
        let (vm0, jm) = morse.compute_with_jacobian(&sys).unwrap();
        for m in 0..3 {
            for ax in 0..3 {
                let mut pp = pos;
                let mut pm = pos;
                pp[m][ax] += h;
                pm[m][ax] -= h;
                let vp = morse
                    .compute(&SystemView::new(&pp, None, CellSpec::Free, Some(&mask)).unwrap())
                    .unwrap();
                let vm = morse
                    .compute(&SystemView::new(&pm, None, CellSpec::Free, Some(&mask)).unwrap())
                    .unwrap();
                for r in 0..vm0.len() {
                    let fd = (vp[r] - vm[r]) / (2.0 * h);
                    assert!((jm[[r, 3 * m + ax]] - fd).abs() < 1e-7);
                }
            }
        }
    }

    #[test]
    fn pair_angular_chiral_fd_jacobian() {
        let pos = [
            [0.0, 0.0, 0.0],
            [1.4, 0.2, -0.1],
            [0.5, 1.6, 0.7],
            [-1.1, 0.8, 0.9],
        ];
        let sys = SystemView::new(&pos, None, CellSpec::Free, None).unwrap();
        let desc = PairAngularChiralDescriptor::new(PairAngularChiralConfig {
            cutoff: 4.0,
            n_radial_bins: 6,
            n_angular_bins: 4,
            include_chiral: true,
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
                        "mismatch at [{r},{}]: analytic={}, fd={fd}",
                        3 * a + ax,
                        j[[r, 3 * a + ax]]
                    );
                }
            }
        }
    }

    fn verify_second_order(
        desc: &dyn Descriptor,
        pos: &[[f64; 3]],
        cell: CellSpec,
        mask: Option<&[bool]>,
        u: &[f64],
        v: &[f64],
        label: &str,
    ) {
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

        // 1. Exact bilinear symmetry D^2 p[u, v] == D^2 p[v, u]
        for r in 0..d {
            let err = (d2_uv[r] - d2_vu[r]).abs();
            assert!(
                err < 1e-13 * (1.0 + d2_uv[r].abs()),
                "{label}: bilinear symmetry violated at r={r}: uv={}, vu={}, err={err}",
                d2_uv[r],
                d2_vu[r]
            );
        }

        // 2. Central finite difference against analytic eval_with_jacobian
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
        let (_, jp) = desc
            .compute_with_jacobian(&SystemView::new(&pp, None, cell, mask).unwrap())
            .unwrap();
        let (_, jm) = desc
            .compute_with_jacobian(&SystemView::new(&pm, None, cell, mask).unwrap())
            .unwrap();
        for r in 0..d {
            let mut fd = 0.0;
            for c in 0..n_dof {
                fd += ((jp[[r, c]] - jm[[r, c]]) / (2.0 * h)) * u[c];
            }
            let err = (d2_uv[r] - fd).abs();
            assert!(
                err < 1e-7 * (1.0 + fd.abs()),
                "{label}: FD 2nd-deriv mismatch at r={r}: analytic={}, fd={fd}, err={err}",
                d2_uv[r]
            );
        }

        // 3. Exact adjoint duality <u, weighted_hessian_vec(w, v)> == <w, D^2 p[u, v]>
        let w: Vec<f64> = (0..d)
            .map(|i| ((i as f64 + 1.0) * 0.67).sin() + 0.3 * ((i as f64) * 1.13).cos())
            .collect();
        let h_wv = desc.compute_weighted_hessian_vec(&sys, &w, v).unwrap();
        assert_eq!(h_wv.len(), n_dof);
        let lhs: f64 = u.iter().zip(h_wv.iter()).map(|(a, b)| a * b).sum();
        let rhs: f64 = w.iter().zip(d2_uv.iter()).map(|(a, b)| a * b).sum();
        let dual_err = (lhs - rhs).abs();
        assert!(
            dual_err < 1e-13 * (1.0 + lhs.abs() + rhs.abs()),
            "{label}: adjoint duality violated: <u, H(w,v)>={lhs}, <w, D^2[u,v]>={rhs}, err={dual_err}"
        );
    }

    #[test]
    fn invdist_and_morse_second_order_fd_symmetry_and_duality() {
        let pos = [
            [0.0, 0.0, 0.0],
            [1.4, 0.2, -0.1],
            [0.5, 1.6, 0.7],
            [-1.1, 0.8, 0.9],
        ];
        let mask = [true, true, true, false];
        let u9 = [0.31, -0.47, 0.22, -0.19, 0.53, -0.28, 0.41, 0.13, -0.37];
        let v9 = [-0.25, 0.39, -0.14, 0.44, -0.18, 0.33, -0.29, 0.51, 0.17];

        let invd_all = InverseDistanceDescriptor::new(InverseDistanceConfig::default());
        verify_second_order(
            &invd_all,
            &pos,
            CellSpec::Free,
            Some(&mask),
            &u9,
            &v9,
            "invdist_free_masked",
        );

        let invd_mm = InverseDistanceDescriptor::new(InverseDistanceConfig {
            include_moving_frozen: false,
            ..Default::default()
        });
        verify_second_order(
            &invd_mm,
            &pos,
            CellSpec::Free,
            Some(&mask),
            &u9,
            &v9,
            "invdist_mm_only",
        );

        let ortho = CellSpec::Orthorhombic {
            lengths: [6.0, 6.0, 6.0],
            periodic: [true, true, true],
        };
        let u12 = [
            0.31, -0.47, 0.22, -0.19, 0.53, -0.28, 0.41, 0.13, -0.37, -0.12, 0.29, 0.18,
        ];
        let v12 = [
            -0.25, 0.39, -0.14, 0.44, -0.18, 0.33, -0.29, 0.51, 0.17, 0.21, -0.34, 0.09,
        ];
        verify_second_order(&invd_all, &pos, ortho, None, &u12, &v12, "invdist_pbc");

        let morse = MorsePairDescriptor::new(MorsePairConfig::default()).unwrap();
        verify_second_order(
            &morse,
            &pos,
            CellSpec::Free,
            Some(&mask),
            &u9,
            &v9,
            "morse_free_masked",
        );
        verify_second_order(&morse, &pos, ortho, None, &u12, &v12, "morse_pbc");

        // Dimension mismatch checks
        let sys = SystemView::new(&pos, None, CellSpec::Free, Some(&mask)).unwrap();
        let mut out_ok = vec![0.0; invd_all.dim_for_system(&sys).unwrap()];
        assert!(matches!(
            invd_all.directional_second_derivative(&sys, &u9[..6], &v9, &mut out_ok),
            Err(DescError::DimensionMismatch {
                expected: 9,
                got: 6
            })
        ));
        let mut out_hvp = vec![0.0; 9];
        assert!(matches!(
            morse.weighted_hessian_vec(&sys, &[0.0; 2], &v9, &mut out_hvp),
            Err(DescError::DimensionMismatch {
                expected: 6,
                got: 2
            })
        ));
    }

    #[test]
    fn pair_angular_chiral_second_order_fd_symmetry_and_duality() {
        let pos = [
            [0.0, 0.0, 0.0],
            [1.4, 0.2, -0.1],
            [0.5, 1.6, 0.7],
            [-1.1, 0.8, 0.9],
        ];
        let u12 = [
            0.31, -0.47, 0.22, -0.19, 0.53, -0.28, 0.41, 0.13, -0.37, -0.12, 0.29, 0.18,
        ];
        let v12 = [
            -0.25, 0.39, -0.14, 0.44, -0.18, 0.33, -0.29, 0.51, 0.17, 0.21, -0.34, 0.09,
        ];

        // cutoff = 3.2, width = 0.8 places pair (1,3) at r = 2.759 strictly inside switching window (2.4, 3.2)
        for smoothing in [
            CutoffSmoothing::ShiftedCosine { width: 0.8 },
            CutoffSmoothing::PolynomialC2 { width: 0.8 },
        ] {
            let desc = PairAngularChiralDescriptor::new(PairAngularChiralConfig {
                cutoff: 3.2,
                smoothing,
                n_radial_bins: 6,
                n_angular_bins: 5,
                include_chiral: true,
            })
            .unwrap();
            verify_second_order(
                &desc,
                &pos,
                CellSpec::Free,
                None,
                &u12,
                &v12,
                "pac_free_all_blocks",
            );
        }

        // Frozen atom mask + periodic cell
        let mask = [true, true, false, true];
        let u9 = [0.31, -0.47, 0.22, -0.19, 0.53, -0.28, -0.12, 0.29, 0.18];
        let v9 = [-0.25, 0.39, -0.14, 0.44, -0.18, 0.33, 0.21, -0.34, 0.09];
        let ortho = CellSpec::Orthorhombic {
            lengths: [5.5, 5.5, 5.5],
            periodic: [true, true, true],
        };
        let desc_pbc = PairAngularChiralDescriptor::new(PairAngularChiralConfig {
            cutoff: 3.2,
            smoothing: CutoffSmoothing::PolynomialC2 { width: 0.7 },
            n_radial_bins: 5,
            n_angular_bins: 4,
            include_chiral: true,
        })
        .unwrap();
        verify_second_order(
            &desc_pbc,
            &pos,
            ortho,
            Some(&mask),
            &u9,
            &v9,
            "pac_pbc_masked",
        );
    }
}
