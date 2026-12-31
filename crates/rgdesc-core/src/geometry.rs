//! Exact isometric-graph Levi-Civita Riemannian pullback geometry over any
//! second-order differentiable [`Descriptor`].
//!
//! # Exact Isometric Graph Immersion Theorem
//!
//! Let \(\mathcal{H} = \operatorname{im}(Z) \subset \mathbb{R}^{3N}\) be the
//! constrained horizontal subspace with orthonormal basis \(Z \in \mathbb{R}^{3N \times k}\)
//! (\(Z^T Z = I_k\)), \(\Phi: \mathbb{R}^{3N} \to \mathbb{R}^D\) a smooth descriptor map,
//! \(W = \operatorname{diag}(w_1, \dots, w_D) \succ 0\) positive weights, and
//! \(\lambda > 0\) a Tikhonov regularization parameter (selected parameter-free via
//! closed-form Oracle Approximating Shrinkage when `damping == 0.0`).
//! In a free cell the OAS sample count is
//! \(\min(n_{\mathrm{active}}, N(N-1)/2 - F(F-1)/2)\)
//! ([`crate::analysis::oas_sample_count`]): the rows of an invariant descriptor
//! are combinations of the interatomic distance gradients the moving
//! coordinates can change. Distances between \(F\) frozen atoms do not vary.
//! A free cell with fewer than two atoms has no distance list. A periodic
//! cell keeps the active-row count.
//!
//! Define the augmented isometric graph immersion
//! \[
//!   \tilde{\Phi}(x) = \begin{pmatrix} W^{1/2}\Phi(x) \\ \sqrt{\lambda}\, x \end{pmatrix}
//!   \in \mathbb{R}^{D + 3N},
//!   \qquad
//!   \tilde{J}_Z = \begin{pmatrix} W^{1/2} J_Z \\ \sqrt{\lambda}\, Z \end{pmatrix},
//! \]
//! where \(J_Z = J(x) Z\). Because \(\lambda > 0\), \(\tilde{\Phi}\) is a smooth
//! immersion everywhere whose induced Euclidean pullback metric on \(\mathcal{H}\) is
//! **identically**
//! \[
//!   G_\lambda = \tilde{J}_Z^T \tilde{J}_Z = J_Z^T W J_Z + \lambda I_k \succ 0.
//! \]
//! For fixed local \(\lambda\), every Riemannian object of \((\mathcal{H}, G_\lambda)\)
//! follows exactly -- with zero approximations and zero magic constants -- from the
//! tangential/normal splitting of Euclidean ambient derivatives:
//!
//! 1. **Exact Levi-Civita Christoffel contraction**:
//!    \(\Gamma(x)[u, v] = Z G_\lambda^{-1} J_Z^T W\, D^2\Phi(x)[u_H, v_H]\).
//! 2. **Exact second-order geodesic (exponential-map) retraction**:
//!    \(R_x^{(2)}(v) = x + v_H - \tfrac{1}{2}\Gamma(x)[v_H, v_H] = \operatorname{Exp}_x(v_H) + O(\|v_H\|^3)\).
//! 3. **Exact first-order Levi-Civita parallel transport**:
//!    \(P_{x \to R_x(v)}(w) = w_H - \Gamma(x)[v_H, w_H]\).
//! 4. **Exact matrix-free Riemannian Hessian-vector product** for a scalar PES \(E(x)\):
//!    \(\operatorname{Hess}_{G_\lambda} E(x)\lbrack v_H\rbrack = Z G_\lambda^{-1} Z^T\big(h_v - (D_{v_H} J)^T W J g_R\big)\),
//!    where \(g_R = Z G_\lambda^{-1} Z^T \nabla E(x)\).
//! 5. **Exact Gauss second fundamental form** and parameter-free normal / chart-fold curvature:
//!    \(\mathrm{II}_{\mathrm{desc}}(u, v) = W^{1/2}(D^2\Phi[u_H, v_H] - J \Gamma[u_H, v_H])\),
//!    \(\mathrm{II}_{\mathrm{reg}}(u, v) = -\sqrt{\lambda}\,\Gamma[u_H, v_H]\),
//!    satisfying \(\tilde{J}_Z^T \widetilde{\mathrm{II}}(u, v) \equiv 0\).
//! 6. **Exact intrinsic Riemannian sectional curvature** via the Gauss equation:
//!    \(R(u, v, v, u) = \langle \widetilde{\mathrm{II}}(u, u), \widetilde{\mathrm{II}}(v, v) \rangle - \|\widetilde{\mathrm{II}}(u, v)\|_2^2\),
//!    \(K(u, v) = R(u, v, v, u) / (\|u_H\|_G^2 \|v_H\|_G^2 - \langle u_H, v_H \rangle_G^2)\).
//! 7. **Parameter-free curvature-adaptive geodesic trust-region retraction**:
//!    bounds step scale \(t_{\mathrm{eff}} = \min(1, 1/(\kappa_N \|v_H\|_G), 2/\eta)\) in a single
//!    \(D^2\Phi\) evaluation.
//! 8. **Exact intrinsic Ricci, mean, and scalar curvature** via a \(G_\lambda\)-orthonormal horizontal
//!    basis \(\{e_a\}\) solving \(L^T y_a = \hat{e}_a\):
//!    \(\mathbf{H} = \sum_a \widetilde{\mathrm{II}}(e_a, e_a)\),
//!    \(\operatorname{Ric}(u, u) = \langle \widetilde{\mathrm{II}}(u, u), \mathbf{H} \rangle - \sum_a \|\widetilde{\mathrm{II}}(u, e_a)\|_2^2\),
//!    \(S(x) = \|\mathbf{H}\|_2^2 - \sum_{a,b} \|\widetilde{\mathrm{II}}(e_a, e_b)\|_2^2\).
//! 9. **Exact matrix-free Steihaug-Toint Riemannian truncated-Newton-CG**:
//!    solves \(\operatorname{Hess}_{G_\lambda} E(x)\lbrack s\rbrack = -g_R\) in \(\langle \cdot, \cdot \rangle_{G_\lambda}\)
//!    with Eisenstat-Walker forcing and negative-curvature detection.

use crate::analysis::{
    GramPrecision, PullbackConstraints, SpdFactor, assemble_raw_weighted_gram,
    assemble_weighted_gram_and_oas, build_nullspace_basis, count_active_weighted_rows,
    oas_sample_count, oas_shrinkage,
};
use crate::error::DescError;
use crate::system::SystemView;
use crate::traits::Descriptor;
use ndarray::{Array2, ArrayView1, ArrayView2};
use rgsafemath_core::{Sum2, angle_rad, blue_norm2, dot2, sin_certified, unit_roundoff};

/// Output of the exact second-order geodesic (exponential-map) retraction
/// \(R_x^{(2)}(v) = x + v_H - \tfrac{1}{2}\Gamma(x)[v_H, v_H]\).
#[derive(Debug, Clone, PartialEq)]
pub struct GeodesicRetractionResult {
    /// Horizontal projection of the input velocity \(v_H = Z Z^T v\) (length `n_dof`).
    pub horizontal_velocity: Vec<f64>,
    /// Exact Levi-Civita geodesic acceleration \(\Gamma(x)[v_H, v_H]\) (length `n_dof`).
    pub christoffel_term: Vec<f64>,
    /// Second-order horizontal displacement \(\Delta x = v_H - \tfrac{1}{2}\Gamma(x)[v_H, v_H]\).
    pub displacement: Vec<f64>,
    /// Atomic positions after applying `displacement` to moving atoms (frozen atoms unchanged).
    pub retracted_positions: Vec<[f64; 3]>,
    /// Metric norm of the horizontal velocity \(\|v_H\|_{G_\lambda}\).
    pub velocity_metric_norm: f64,
    /// Metric norm of the Christoffel acceleration \(\|\Gamma(x)[v_H, v_H]\|_{G_\lambda}\).
    pub acceleration_metric_norm: f64,
    /// Dimensionless geodesic acceleration ratio \(\|\Gamma(x)[v_H, v_H]\|_{G_\lambda} / \|v_H\|_{G_\lambda}\).
    pub acceleration_ratio: f64,
}

/// Exact Gauss second fundamental form \(\widetilde{\mathrm{II}}(u, v)\) of the isometric
/// graph immersion \(\tilde{\Phi}(x) = (W^{1/2}\Phi(x), \sqrt{\lambda}\, x)\).
#[derive(Debug, Clone, PartialEq)]
pub struct SecondFundamentalForm {
    /// Descriptor-space normal component
    /// \(\mathrm{II}_{\mathrm{desc}}(u, v) = W^{1/2}(D^2\Phi(x)[u_H, v_H] - J(x)\Gamma(x)[u_H, v_H]) \in \mathbb{R}^D\).
    pub desc: Vec<f64>,
    /// Regularization-graph normal component
    /// \(\mathrm{II}_{\mathrm{reg}}(u, v) = -\sqrt{\lambda}\,\Gamma(x)[u_H, v_H] \in \mathbb{R}^{n_{\mathrm{dof}}}\).
    pub reg: Vec<f64>,
    /// Exact Levi-Civita Christoffel contraction \(\Gamma(x)[u_H, v_H] \in \mathcal{H}\).
    pub christoffel: Vec<f64>,
    /// Overflow-safe Euclidean 2-norm \(\|\mathrm{II}_{\mathrm{desc}}(u, v)\|_2\).
    pub desc_norm: f64,
    /// Overflow-safe Euclidean 2-norm \(\|\mathrm{II}_{\mathrm{reg}}(u, v)\|_2\).
    pub reg_norm: f64,
    /// Overflow-safe combined 2-norm \(\|\widetilde{\mathrm{II}}(u, v)\|_2 = \sqrt{\|\mathrm{II}_{\mathrm{desc}}\|_2^2 + \|\mathrm{II}_{\mathrm{reg}}\|_2^2}\).
    pub norm: f64,
}

impl SecondFundamentalForm {
    /// Compensated 106-bit Euclidean inner product
    /// \(\langle \widetilde{\mathrm{II}}_1, \widetilde{\mathrm{II}}_2 \rangle\)
    /// across both descriptor and regularization ambient blocks.
    pub fn inner(&self, other: &Self) -> Result<f64, DescError> {
        if self.desc.len() != other.desc.len() {
            return Err(DescError::DimensionMismatch {
                expected: self.desc.len(),
                got: other.desc.len(),
            });
        }
        if self.reg.len() != other.reg.len() {
            return Err(DescError::DimensionMismatch {
                expected: self.reg.len(),
                got: other.reg.len(),
            });
        }
        let mut acc = Sum2::new();
        for (&a, &b) in self.desc.iter().zip(other.desc.iter()) {
            acc.add_prod(a, b);
        }
        for (&a, &b) in self.reg.iter().zip(other.reg.iter()) {
            acc.add_prod(a, b);
        }
        Ok(acc.value())
    }

    /// Squared Euclidean norm \(\|\widetilde{\mathrm{II}}(u, v)\|_2^2\).
    pub fn norm_sq(&self) -> f64 {
        let mut acc = Sum2::new();
        for &v in &self.desc {
            acc.add_prod(v, v);
        }
        for &v in &self.reg {
            acc.add_prod(v, v);
        }
        acc.value().max(0.0)
    }
}

/// Parameter-free directional normal / chart-fold curvature diagnostics along a tangent vector \(v\).
#[derive(Debug, Clone, PartialEq)]
pub struct NormalCurvatureReport {
    /// Second fundamental form \(\widetilde{\mathrm{II}}(v, v)\).
    pub second_fundamental_form: SecondFundamentalForm,
    /// Metric norm of the horizontal velocity \(\|v_H\|_{G_\lambda}\).
    pub velocity_metric_norm: f64,
    /// Normal curvature \(\kappa_{\mathrm{normal}}(x, v) = \|\widetilde{\mathrm{II}}(v, v)\|_2 / \|v_H\|_{G_\lambda}^2\).
    pub kappa_normal: f64,
    /// Radius of normal curvature \(1 / \kappa_{\mathrm{normal}}(x, v)\) (`f64::INFINITY` when flat).
    pub curvature_radius: f64,
    /// Dimensionless geodesic acceleration ratio \(\|\Gamma(x)[v_H, v_H]\|_{G_\lambda} / \|v_H\|_{G_\lambda}\).
    pub geodesic_acceleration_ratio: f64,
}

/// Exact intrinsic Riemannian sectional curvature report for a 2-plane \(\operatorname{span}(u_H, v_H)\)
/// computed via the Gauss equation of the isometric graph immersion \(\tilde{\Phi}\).
#[derive(Debug, Clone, PartialEq)]
pub struct SectionalCurvatureReport {
    /// Riemann curvature contraction
    /// \(R(u, v, v, u) = \langle \widetilde{\mathrm{II}}(u, u), \widetilde{\mathrm{II}}(v, v) \rangle - \|\widetilde{\mathrm{II}}(u, v)\|_2^2\).
    pub riemann_uvvu: f64,
    /// Squared parallelogram area \(\|u_H\|_G^2 \|v_H\|_G^2 - \langle u_H, v_H \rangle_G^2 > 0\)
    /// computed stably via Kahan's singularity-free angle formula.
    pub area_sq: f64,
    /// Intrinsic sectional curvature \(K(u, v) = R(u, v, v, u) / \mathrm{area\_sq}\).
    pub sectional_curvature: f64,
    /// Metric angle \(\theta_{G_\lambda}(u_H, v_H) \in (0, \pi)\) in radians.
    pub angle_rad: f64,
    /// Second fundamental form \(\widetilde{\mathrm{II}}(u, u)\).
    pub ii_uu: SecondFundamentalForm,
    /// Second fundamental form \(\widetilde{\mathrm{II}}(v, v)\).
    pub ii_vv: SecondFundamentalForm,
    /// Second fundamental form \(\widetilde{\mathrm{II}}(u, v)\).
    pub ii_uv: SecondFundamentalForm,
}

/// Output of parameter-free curvature-adaptive geodesic trust-region retraction.
///
/// Scales the horizontal step by
/// \(t_{\mathrm{eff}} = \min\big(1,\ 1/(\kappa_N \|v_H\|_{G_\lambda}),\ 2/\eta\big) \in (0, 1]\)
/// so the normal deflection stays within the curvature radius \(1/\kappa_N\)
/// (\(\kappa_N \|t_{\mathrm{eff}} v_H\|_G \le 1\)) and the quadratic Christoffel correction
/// never dominates the linear step (\(\|\tfrac{1}{2} t_{\mathrm{eff}}^2 \Gamma[v_H, v_H]\|_G \le \|t_{\mathrm{eff}} v_H\|_G\)).
#[derive(Debug, Clone, PartialEq)]
pub struct CurvatureAdaptiveRetraction {
    /// Parameter-free geometric step scale \(t_{\mathrm{eff}} \in (0, 1]\).
    pub step_scale: f64,
    /// Whether either the normal-curvature or geodesic-acceleration bound clipped the step (`step_scale < 1.0`).
    pub clipped_by_curvature: bool,
    /// Normal curvature \(\kappa_{\mathrm{normal}}(x, v) = \|\widetilde{\mathrm{II}}(v, v)\|_2 / \|v_H\|_{G_\lambda}^2\).
    pub kappa_normal: f64,
    /// Radius of normal curvature \(1 / \kappa_{\mathrm{normal}}(x, v)\) (`f64::INFINITY` when flat).
    pub curvature_radius: f64,
    /// Exact second-order geodesic retraction evaluated at the scaled velocity \(t_{\mathrm{eff}} v_H\).
    pub retraction: GeodesicRetractionResult,
}

/// Exact intrinsic Ricci curvature report along a horizontal tangent vector \(u_H\)
/// via the contracted Gauss equation of the isometric graph immersion \(\tilde{\Phi}\).
#[derive(Debug, Clone, PartialEq)]
pub struct RicciCurvatureReport {
    /// Unnormalized Ricci quadratic form
    /// \(\operatorname{Ric}(u_H, u_H) = \langle \widetilde{\mathrm{II}}(u_H, u_H), \mathbf{H} \rangle - \sum_{a=1}^k \|\widetilde{\mathrm{II}}(u_H, e_a)\|_2^2\).
    pub ricci_uu: f64,
    /// Metric norm of the horizontal tangent vector \(\|u_H\|_{G_\lambda}\).
    pub tangent_metric_norm: f64,
    /// Normalized directional Ricci curvature \(\operatorname{ric}(u_H) = \operatorname{Ric}(u_H, u_H) / \|u_H\|_{G_\lambda}^2\)
    /// (`0.0` when `k < 2` or `u_H == 0`).
    pub normalized_ricci: f64,
    /// Norm of the unnormalized mean curvature vector \(\|\mathbf{H}\|_2 = \|\sum_{a=1}^k \widetilde{\mathrm{II}}(e_a, e_a)\|_2\).
    pub mean_curvature_norm: f64,
    /// Second fundamental form \(\widetilde{\mathrm{II}}(u_H, u_H)\).
    pub ii_uu: SecondFundamentalForm,
}

/// Exact intrinsic scalar curvature and extrinsic mean/Frobenius curvature report
/// via the Gauss equation of the isometric graph immersion \(\tilde{\Phi}\).
#[derive(Debug, Clone, PartialEq)]
pub struct ScalarCurvatureReport {
    /// Intrinsic scalar curvature \(S(x) = \|\mathbf{H}\|_2^2 - \sum_{a,b=1}^k \|\widetilde{\mathrm{II}}(e_a, e_b)\|_2^2\)
    /// (`0.0` when `k < 2`).
    pub scalar_curvature: f64,
    /// Norm of the mean curvature vector \(\|\mathbf{H}\|_2 = \|\sum_{a=1}^k \widetilde{\mathrm{II}}(e_a, e_a)\|_2\).
    pub mean_curvature_norm: f64,
    /// Descriptor-space block of the mean curvature vector \(\mathbf{H}_{\mathrm{desc}} \in \mathbb{R}^D\).
    pub mean_curvature_desc: Vec<f64>,
    /// Regularization-space block of the mean curvature vector \(\mathbf{H}_{\mathrm{reg}} \in \mathbb{R}^{n_{\mathrm{dof}}}\).
    pub mean_curvature_reg: Vec<f64>,
    /// Squared Frobenius norm of the second fundamental form \(\|\widetilde{\mathrm{II}}\|_F^2 = \sum_{a,b=1}^k \|\widetilde{\mathrm{II}}(e_a, e_b)\|_2^2\).
    pub frobenius_ii_sq: f64,
    /// Average sectional curvature \(S(x) / (k (k - 1))\) across all orthonormal 2-planes
    /// (`0.0` when `k < 2`).
    pub mean_sectional_curvature: f64,
    /// Horizontal manifold dimension \(k = \dim(\mathcal{H})\).
    pub free_dim: usize,
}

/// Output of exact matrix-free Steihaug-Toint Riemannian truncated-Newton-CG
/// solving \(\operatorname{Hess}_{G_\lambda} E(x)\lbrack s\rbrack = -g_R\) in the pullback metric
/// inner product \(\langle \cdot, \cdot \rangle_{G_\lambda}\).
#[derive(Debug, Clone, PartialEq)]
pub struct RiemannianNewtonCgResult {
    /// Computed horizontal Newton-CG step direction \(s \in \mathcal{H}\) (length `n_dof`).
    pub direction: Vec<f64>,
    /// Exact Riemannian gradient \(g_R = Z G_\lambda^{-1} Z^T \nabla E(x)\) (length `n_dof`).
    pub riemannian_grad: Vec<f64>,
    /// Metric norm of the Riemannian gradient \(\|g_R\|_{G_\lambda}\).
    pub grad_metric_norm: f64,
    /// Final CG residual metric norm \(\|\operatorname{Hess}_{G_\lambda} E(x)\lbrack s\rbrack + g_R\|_{G_\lambda}\).
    pub residual_metric_norm: f64,
    /// Eisenstat-Walker forcing tolerance
    /// \(\tau = \|g_R\|_{G_\lambda} \max(\min(0.5, \|g_R\|_{G_\lambda}^{1/2}), 2\sqrt{u})\).
    pub forcing_tol: f64,
    /// Number of Riemannian HVP / CG iterations performed.
    pub iterations: usize,
    /// Whether the CG residual satisfied `residual_metric_norm <= forcing_tol`.
    pub converged: bool,
    /// Whether Steihaug-Toint truncation encountered non-positive Riemannian curvature
    /// \(\langle p, \operatorname{Hess}_{G_\lambda} E(x)\lbrack p\rbrack \rangle_{G_\lambda} \le 2 u \|p\|_{G_\lambda}^2\).
    pub hit_negative_curvature: bool,
    /// Horizontal descent direction \(p \in \mathcal{H}\) exhibiting non-positive Riemannian
    /// curvature when `hit_negative_curvature == true`.
    pub negative_curvature_direction: Option<Vec<f64>>,
    /// Predicted quadratic model decrease
    /// \(m(0) - m(s) = -\langle g_R, s \rangle_{G_\lambda} - \tfrac{1}{2}\langle s, \operatorname{Hess}_{G_\lambda} E(x)\lbrack s\rbrack \rangle_{G_\lambda}\).
    pub model_reduction: f64,
}

/// Frozen-atom count for [`crate::analysis::oas_sample_count`].
///
/// [`SystemView`] knows which atoms are moving. An atom omitted from the
/// Jacobian is frozen. A moving atom whose three coordinates are frozen is
/// frozen too: distances among those atoms do not vary.
fn oas_population(sys: &SystemView<'_>, frozen_coordinates: &[bool]) -> (usize, usize, bool) {
    let n_atoms = sys.n_atoms();
    let n_moving = sys.n_moving();
    let mut n_frozen = n_atoms.saturating_sub(n_moving);
    if frozen_coordinates.len() == n_moving.saturating_mul(3) {
        n_frozen += frozen_coordinates
            .as_chunks::<3>()
            .0
            .iter()
            .filter(|chunk| chunk.iter().all(|&frozen| frozen))
            .count();
    }
    (n_atoms, n_frozen.min(n_atoms), sys.cell.is_periodic())
}

/// Pre-factored constrained Riemannian pullback metric
/// \(G_\lambda = J_Z^T W J_Z + \lambda I_k\) at a single atomic configuration \(x\).
///
/// Pre-computes and factors `(values, jacobian, weights, z_basis, jz, gram_lambda,
/// eff_damping, oas_rho, trace_gram)` once so all subsequent geometric queries
/// (Christoffel symbols, geodesic retraction, parallel transport, Riemannian HVP,
/// second fundamental form, normal and sectional curvatures) execute with `O(k^2)` solves.
#[derive(Debug, Clone)]
pub struct PullbackMetric {
    values: Option<Vec<f64>>,
    jacobian: Array2<f64>,
    weights: Vec<f64>,
    sqrt_weights: Vec<f64>,
    frozen_coordinates: Vec<bool>,
    z_basis: Vec<Vec<f64>>,
    jz: Array2<f64>,
    gram_lambda: Vec<f64>,
    factor: SpdFactor,
    eff_damping: f64,
    sqrt_damping: f64,
    oas_rho: Option<f64>,
    trace_gram: f64,
    gram_abs_bound: Option<Vec<f64>>,
}

impl PullbackMetric {
    /// Evaluate `desc` with its dense Jacobian at `sys` and pre-factor the exact
    /// constrained pullback metric \(G_\lambda = J_Z^T W J_Z + \lambda I_k\).
    ///
    /// Setting `damping == 0.0` triggers parameter-free closed-form OAS regularization
    /// over the constrained horizontal subspace \(Z\).
    pub fn from_descriptor(
        desc: &dyn Descriptor,
        sys: &SystemView<'_>,
        weights: ArrayView1<'_, f64>,
        constraints: &PullbackConstraints,
        damping: f64,
    ) -> Result<Self, DescError> {
        Self::from_descriptor_with_precision(
            desc,
            sys,
            weights,
            constraints,
            damping,
            GramPrecision::AdaptiveCompensated,
        )
    }

    /// Like [`PullbackMetric::from_descriptor`], allowing explicit selection of
    /// [`GramPrecision::OzakiCertified`] for certified Ozaki Scheme II Gram assembly.
    pub fn from_descriptor_with_precision(
        desc: &dyn Descriptor,
        sys: &SystemView<'_>,
        weights: ArrayView1<'_, f64>,
        constraints: &PullbackConstraints,
        damping: f64,
        precision: GramPrecision,
    ) -> Result<Self, DescError> {
        let (values, jacobian) = desc.compute_with_jacobian(sys)?;
        let moving_indices = sys.moving_indices();
        let mut ref_coords = Vec::with_capacity(3 * moving_indices.len());
        for &idx in &moving_indices {
            ref_coords.extend_from_slice(&sys.positions[idx]);
        }
        let (n_atoms, n_frozen, periodic) = oas_population(sys, &constraints.frozen_coordinates);
        let mut metric = Self::from_jacobian_with_precision_for(
            jacobian.view(),
            weights,
            Some(ArrayView1::from(&ref_coords[..])),
            constraints,
            damping,
            precision,
            n_atoms,
            n_frozen,
            periodic,
        )?;
        metric.values = Some(values);
        Ok(metric)
    }

    /// Pre-factor the constrained pullback metric \(G_\lambda = J_Z^T W J_Z + \lambda I_k\)
    /// directly from a precomputed Jacobian `J` of shape `[D, n_dof]`.
    ///
    /// Setting `damping == 0.0` triggers parameter-free closed-form OAS regularization.
    /// This constructor has no atomic system, so the sample count stays the
    /// active-row count. [`PullbackMetric::from_descriptor`] applies
    /// [`crate::analysis::oas_sample_count`].
    pub fn from_jacobian(
        jacobian: ArrayView2<'_, f64>,
        weights: ArrayView1<'_, f64>,
        reference_coordinates: Option<ArrayView1<'_, f64>>,
        constraints: &PullbackConstraints,
        damping: f64,
    ) -> Result<Self, DescError> {
        Self::from_jacobian_with_precision(
            jacobian,
            weights,
            reference_coordinates,
            constraints,
            damping,
            GramPrecision::AdaptiveCompensated,
        )
    }

    /// Like [`PullbackMetric::from_jacobian`], with selectable [`GramPrecision`].
    ///
    /// No atomic system is available, so OAS keeps the active-row count.
    pub fn from_jacobian_with_precision(
        jacobian: ArrayView2<'_, f64>,
        weights: ArrayView1<'_, f64>,
        reference_coordinates: Option<ArrayView1<'_, f64>>,
        constraints: &PullbackConstraints,
        damping: f64,
        precision: GramPrecision,
    ) -> Result<Self, DescError> {
        Self::from_jacobian_with_precision_for(
            jacobian,
            weights,
            reference_coordinates,
            constraints,
            damping,
            precision,
            0,
            0,
            true,
        )
    }

    /// [`PullbackMetric::from_jacobian_with_precision`] with an explicit OAS population.
    #[allow(clippy::too_many_arguments)]
    fn from_jacobian_with_precision_for(
        jacobian: ArrayView2<'_, f64>,
        weights: ArrayView1<'_, f64>,
        reference_coordinates: Option<ArrayView1<'_, f64>>,
        constraints: &PullbackConstraints,
        damping: f64,
        precision: GramPrecision,
        n_atoms: usize,
        n_frozen: usize,
        periodic: bool,
    ) -> Result<Self, DescError> {
        let (d, n_dof) = jacobian.dim();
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
        if !damping.is_finite() || damping < 0.0 {
            return Err(DescError::InvalidConfig(
                "pullback metric damping must be finite and non-negative".into(),
            ));
        }
        if jacobian.iter().any(|x| !x.is_finite())
            || weights.iter().any(|&w| !w.is_finite() || w <= 0.0)
        {
            return Err(DescError::InvalidConfig(
                "non-finite Jacobian or non-positive weight in PullbackMetric".into(),
            ));
        }

        let z_basis = build_nullspace_basis(n_dof, reference_coordinates, constraints)?;
        Self::from_jacobian_with_basis(
            jacobian,
            weights,
            z_basis,
            constraints.frozen_coordinates.clone(),
            damping,
            false,
            precision,
            n_atoms,
            n_frozen,
            periodic,
        )
    }

    /// Pre-factor the pullback metric directly from a precomputed Jacobian `J`
    /// of shape `[D, n_dof]` and a caller-supplied orthonormal horizontal basis
    /// `z_basis` (`k` columns of length `n_dof`, satisfying \(Z^T Z = I_k\) and
    /// vanishing on `frozen_coordinates`).
    ///
    /// - When `unit_trace == false`, assembles
    ///   \(G_\lambda = J_Z^T W J_Z + \lambda_{\mathrm{eff}} I_k\) identically to
    ///   [`PullbackMetric::from_jacobian_with_precision`], using `z_basis` in place
    ///   of internally constructed constraint nullspaces.
    /// - When `unit_trace == true`, forms the exact unit-trace shrunk metric
    ///   \[
    ///   \hat{G} = \frac{1 - \rho}{\bar{\mu}} J_Z^T W J_Z + \rho I_k
    ///   = J_Z^T W_{\mathrm{eff}} J_Z + \lambda_{\mathrm{eff}} I_k,
    ///   \qquad \bar{\mu} = \frac{\operatorname{tr}(J_Z^T W J_Z)}{k},
    ///   \qquad \frac{\operatorname{tr}(\hat{G})}{k} = 1,
    ///   \]
    ///   with shrinkage \(\rho = \rho_{\mathrm{OAS}}\) when `damping == 0.0` and
    ///   \(\rho = \operatorname{clamp}(\lambda / (1 + \lambda), u, 1)\) when
    ///   `damping > 0.0` (falling back to \(\rho = 1\), \(W_{\mathrm{eff}} = 0\),
    ///   \(\hat{G} = I_k\) whenever `k == 0` or \(\bar{\mu} \le u\)).
    ///   Storing \(W_{\mathrm{eff}}\) and \(\lambda_{\mathrm{eff}} = \rho\) preserves
    ///   the exact isometric graph immersion
    ///   \(\tilde{\Phi}(x) = (W_{\mathrm{eff}}^{1/2}\Phi(x), \sqrt{\lambda_{\mathrm{eff}}}\, x)\)
    ///   across all Levi-Civita, curvature, and Riemannian Newton-CG queries.
    ///
    /// `n_atoms`, `n_frozen`, and `periodic` select the OAS sample count via
    /// [`crate::analysis::oas_sample_count`]. A free cell caps the count at
    /// \(N(N-1)/2 - F(F-1)/2\). This constructor has no [`SystemView`], so the
    /// frozen-atom count is an argument. Pass `periodic = true` to keep the
    /// active-row count when the cell is unknown.
    #[allow(clippy::too_many_arguments)]
    pub fn from_jacobian_with_basis(
        jacobian: ArrayView2<'_, f64>,
        weights: ArrayView1<'_, f64>,
        z_basis: Vec<Vec<f64>>,
        frozen_coordinates: Vec<bool>,
        damping: f64,
        unit_trace: bool,
        precision: GramPrecision,
        n_atoms: usize,
        n_frozen: usize,
        periodic: bool,
    ) -> Result<Self, DescError> {
        let (d, n_dof) = jacobian.dim();
        if weights.len() != d {
            return Err(DescError::DimensionMismatch {
                expected: d,
                got: weights.len(),
            });
        }
        if frozen_coordinates.len() != n_dof {
            return Err(DescError::DimensionMismatch {
                expected: n_dof,
                got: frozen_coordinates.len(),
            });
        }
        for col in &z_basis {
            if col.len() != n_dof {
                return Err(DescError::DimensionMismatch {
                    expected: n_dof,
                    got: col.len(),
                });
            }
            if col.iter().any(|x| !x.is_finite()) {
                return Err(DescError::InvalidConfig(
                    "non-finite entry in caller-supplied z_basis for PullbackMetric".into(),
                ));
            }
        }
        if !damping.is_finite() || damping < 0.0 {
            return Err(DescError::InvalidConfig(
                "pullback metric damping must be finite and non-negative".into(),
            ));
        }
        if jacobian.iter().any(|x| !x.is_finite())
            || weights.iter().any(|&w| !w.is_finite() || w < 0.0)
        {
            return Err(DescError::InvalidConfig(
                "non-finite Jacobian or negative weight in PullbackMetric".into(),
            ));
        }

        let k = z_basis.len();
        if !unit_trace {
            let assembled = assemble_weighted_gram_and_oas(
                jacobian, weights, &z_basis, None, damping, precision, n_atoms, n_frozen, periodic,
            )?;

            let mut gram_lambda = assembled.gram_lambda;
            let mut eff_damping = assembled.eff_damping;
            let (factor, added_bump) =
                SpdFactor::factor_with_fallback(k, &gram_lambda, assembled.mean_diag, eff_damping)?;
            if added_bump > 0.0 {
                eff_damping += added_bump;
                for i in 0..k {
                    gram_lambda[i * k + i] += added_bump;
                }
            }

            let one_m = assembled.oas_rho.map_or(1.0, |r| (1.0 - r).max(0.0));
            let weights_vec: Vec<f64> = weights.iter().map(|&w| one_m * w).collect();
            let sqrt_weights: Vec<f64> = weights_vec.iter().map(|&w| w.sqrt()).collect();

            return Ok(Self {
                values: None,
                jacobian: jacobian.to_owned(),
                weights: weights_vec,
                sqrt_weights,
                frozen_coordinates,
                z_basis,
                jz: assembled.jz,
                gram_lambda,
                factor,
                eff_damping,
                sqrt_damping: eff_damping.sqrt(),
                oas_rho: assembled.oas_rho,
                trace_gram: assembled.trace_gram,
                gram_abs_bound: assembled.gram_abs_bound,
            });
        }

        let u = unit_roundoff();
        let raw = assemble_raw_weighted_gram(jacobian, weights, &z_basis, None, precision)?;

        let (eff_weights, mut eff_damping, mut gram_lambda, oas_rho, trace_gram, gram_abs_bound) =
            if k == 0 || !(raw.mean_diag.is_finite() && raw.mean_diag > u) {
                let mut eye = vec![0.0_f64; k * k];
                for i in 0..k {
                    eye[i * k + i] = 1.0;
                }
                let bounds = raw.gram_abs_bound.map(|b| vec![0.0_f64; b.len()]);
                (
                    vec![0.0_f64; d],
                    1.0_f64,
                    eye,
                    (damping == 0.0).then_some(1.0),
                    0.0_f64,
                    bounds,
                )
            } else {
                let (rho, oas_rho) = if damping == 0.0 {
                    let active_rows =
                        count_active_weighted_rows(raw.jz.view(), weights, raw.mean_diag);
                    let n_samples = oas_sample_count(active_rows, n_atoms, n_frozen, periodic);
                    let r = oas_shrinkage(raw.trace_gram, raw.trace_gram_sq, k, n_samples)
                        .clamp(u, 1.0);
                    (r, Some(r))
                } else {
                    let r = (damping / (1.0 + damping)).clamp(u, 1.0);
                    (r, None)
                };
                let scale = (1.0 - rho) / raw.mean_diag;
                let eff_w: Vec<f64> = weights.iter().map(|&w| scale * w).collect();
                let mut g_hat = vec![0.0_f64; k * k];
                for i in 0..k {
                    g_hat[i * k + i] = scale * raw.gram_raw[i * k + i] + rho;
                    for j in (i + 1)..k {
                        let v = scale * raw.gram_raw[i * k + j];
                        g_hat[i * k + j] = v;
                        g_hat[j * k + i] = v;
                    }
                }
                let bounds = raw
                    .gram_abs_bound
                    .map(|b| b.into_iter().map(|v| scale * v).collect());
                (eff_w, rho, g_hat, oas_rho, scale * raw.trace_gram, bounds)
            };

        let mean_diag_eff = if k == 0 { 0.0 } else { 1.0 };
        let (factor, added_bump) =
            SpdFactor::factor_with_fallback(k, &gram_lambda, mean_diag_eff, eff_damping)?;
        if added_bump > 0.0 {
            eff_damping += added_bump;
            for i in 0..k {
                gram_lambda[i * k + i] += added_bump;
            }
        }
        let sqrt_weights: Vec<f64> = eff_weights.iter().map(|&w| w.sqrt()).collect();

        Ok(Self {
            values: None,
            jacobian: jacobian.to_owned(),
            weights: eff_weights,
            sqrt_weights,
            frozen_coordinates,
            z_basis,
            jz: raw.jz,
            gram_lambda,
            factor,
            eff_damping,
            sqrt_damping: eff_damping.sqrt(),
            oas_rho,
            trace_gram,
            gram_abs_bound,
        })
    }

    /// Evaluate `desc` with its dense Jacobian at `sys` and pre-factor the pullback
    /// metric using a caller-supplied orthonormal horizontal basis `z_basis` and
    /// optional unit-trace shrinkage normalization (`unit_trace`).
    ///
    /// See [`PullbackMetric::from_jacobian_with_basis`] for the exact mathematical
    /// contract of `z_basis`, `frozen_coordinates`, `damping`, and `unit_trace`.
    #[allow(clippy::too_many_arguments)]
    pub fn from_descriptor_with_basis(
        desc: &dyn Descriptor,
        sys: &SystemView<'_>,
        weights: ArrayView1<'_, f64>,
        z_basis: Vec<Vec<f64>>,
        frozen_coordinates: Vec<bool>,
        damping: f64,
        unit_trace: bool,
        precision: GramPrecision,
    ) -> Result<Self, DescError> {
        let (values, jacobian) = desc.compute_with_jacobian(sys)?;
        let (n_atoms, n_frozen, periodic) = oas_population(sys, &frozen_coordinates);
        let mut metric = Self::from_jacobian_with_basis(
            jacobian.view(),
            weights,
            z_basis,
            frozen_coordinates,
            damping,
            unit_trace,
            precision,
            n_atoms,
            n_frozen,
            periodic,
        )?;
        metric.values = Some(values);
        Ok(metric)
    }

    // =========================================================================
    // Accessors
    // =========================================================================

    /// Descriptor dimension \(D\).
    #[inline]
    pub fn dim(&self) -> usize {
        self.jacobian.nrows()
    }

    /// Ambient Cartesian moving DOF count \(n_{\mathrm{dof}} = 3 N_{\mathrm{moving}}\).
    #[inline]
    pub fn n_dof(&self) -> usize {
        self.jacobian.ncols()
    }

    /// Constrained horizontal subspace dimension \(k = \dim(\mathcal{H})\).
    #[inline]
    pub fn free_dim(&self) -> usize {
        self.z_basis.len()
    }

    /// Effective Tikhonov damping \(\lambda > 0\) in \(G_\lambda = J_Z^T W J_Z + \lambda I_k\).
    #[inline]
    pub fn eff_damping(&self) -> f64 {
        self.eff_damping
    }

    /// Closed-form OAS shrinkage coefficient \(\rho_{\mathrm{OAS}} \in [\varepsilon_{\mathrm{mach}}, 1]\)
    /// when `damping == 0.0` was requested, or `None` when explicit damping was supplied.
    #[inline]
    pub fn oas_rho(&self) -> Option<f64> {
        self.oas_rho
    }

    /// Unregularized weighted Gram trace \(\operatorname{tr}(J_Z^T W J_Z)\).
    #[inline]
    pub fn trace_gram(&self) -> f64 {
        self.trace_gram
    }

    /// Full descriptor Jacobian \(J(x)\) of shape `[D, n_dof]`.
    #[inline]
    pub fn jacobian(&self) -> ArrayView2<'_, f64> {
        self.jacobian.view()
    }

    /// Reduced horizontal Jacobian \(J_Z = J(x) Z\) of shape `[D, k]`.
    #[inline]
    pub fn reduced_jacobian(&self) -> ArrayView2<'_, f64> {
        self.jz.view()
    }

    /// Orthonormal columns of the constrained horizontal basis \(Z\) (`k` vectors of length `n_dof`).
    #[inline]
    pub fn z_basis(&self) -> &[Vec<f64>] {
        &self.z_basis
    }

    /// Descriptor values \(\Phi(x)\) when constructed via
    /// [`PullbackMetric::from_descriptor`] or [`PullbackMetric::from_descriptor_with_basis`].
    #[inline]
    pub fn values(&self) -> Option<&[f64]> {
        self.values.as_deref()
    }

    /// Effective descriptor weights \(w_1, \dots, w_D\) (scaled by \((1 - \rho)\) under
    /// OAS zero-damping, and additionally by \(1 / \bar{\mu}\) when `unit_trace == true`).
    #[inline]
    pub fn weights(&self) -> &[f64] {
        &self.weights
    }

    /// Pre-assembled symmetric row-major `k x k` metric matrix \(G_\lambda = J_Z^T W J_Z + \lambda I_k\).
    #[inline]
    pub fn gram_lambda(&self) -> &[f64] {
        &self.gram_lambda
    }

    /// Optional Ozaki Scheme II entrywise absolute forward-error bounds for the unregularized Gram.
    #[inline]
    pub fn gram_abs_bound(&self) -> Option<&[f64]> {
        self.gram_abs_bound.as_deref()
    }

    // =========================================================================
    // Horizontal Subspace & Metric Inner-Product Primitives
    // =========================================================================

    fn check_vec(&self, v: &[f64], label: &str) -> Result<(), DescError> {
        let n_dof = self.n_dof();
        if v.len() != n_dof {
            return Err(DescError::DimensionMismatch {
                expected: n_dof,
                got: v.len(),
            });
        }
        if v.iter().any(|x| !x.is_finite()) {
            return Err(DescError::InvalidConfig(format!(
                "non-finite vector '{label}' in PullbackMetric"
            )));
        }
        Ok(())
    }

    fn check_sys_and_desc(
        &self,
        desc: &dyn Descriptor,
        sys: &SystemView<'_>,
    ) -> Result<(), DescError> {
        let sys_dof = 3 * sys.n_moving();
        if sys_dof != self.n_dof() {
            return Err(DescError::DimensionMismatch {
                expected: self.n_dof(),
                got: sys_dof,
            });
        }
        let desc_dim = desc.dim_for_system(sys)?;
        if desc_dim != self.dim() {
            return Err(DescError::DimensionMismatch {
                expected: self.dim(),
                got: desc_dim,
            });
        }
        Ok(())
    }

    /// Project Cartesian vector `v` into reduced horizontal coordinates \(\hat{v} = Z^T v \in \mathbb{R}^k\).
    pub fn to_reduced(&self, v: &[f64]) -> Result<Vec<f64>, DescError> {
        self.check_vec(v, "v")?;
        Ok(self.z_basis.iter().map(|z| dot2(z, v)).collect())
    }

    /// Lift reduced horizontal coordinates \(\hat{v} \in \mathbb{R}^k\) back to Cartesian
    /// horizontal vector \(v_H = Z \hat{v} \in \mathcal{H} \subset \mathbb{R}^{n_{\mathrm{dof}}}\).
    pub fn lift_horizontal(&self, v_hat: &[f64]) -> Result<Vec<f64>, DescError> {
        let k = self.free_dim();
        if v_hat.len() != k {
            return Err(DescError::DimensionMismatch {
                expected: k,
                got: v_hat.len(),
            });
        }
        let n_dof = self.n_dof();
        let mut out = vec![0.0_f64; n_dof];
        for m in 0..n_dof {
            if self.frozen_coordinates[m] {
                out[m] = 0.0;
            } else {
                let mut acc = Sum2::new();
                for col in 0..k {
                    acc.add_prod(v_hat[col], self.z_basis[col][m]);
                }
                out[m] = acc.value();
            }
        }
        Ok(out)
    }

    /// Orthogonal projection onto the horizontal constraint subspace \(v_H = Z Z^T v\).
    pub fn project_horizontal(&self, v: &[f64]) -> Result<Vec<f64>, DescError> {
        let v_hat = self.to_reduced(v)?;
        self.lift_horizontal(&v_hat)
    }

    /// Solve \(G_\lambda y = \mathrm{rhs\_hat}\) in reduced \(Z\)-coordinates using the
    /// pre-computed Cholesky / Ruiz-equilibrated factor.
    pub fn solve_metric_reduced(&self, rhs_hat: &[f64]) -> Result<Vec<f64>, DescError> {
        if rhs_hat.iter().any(|x| !x.is_finite()) {
            return Err(DescError::InvalidConfig(
                "non-finite reduced RHS in solve_metric_reduced".into(),
            ));
        }
        self.factor.solve(rhs_hat)
    }

    /// Compute the augmented ambient tangent vector
    /// \(\tilde{v} = \tilde{J}_Z \hat{v} = (W^{1/2} J_Z \hat{v},\ \sqrt{\lambda}\, \hat{v}) \in \mathbb{R}^{D + k}\).
    ///
    /// Because \(\tilde{\Phi}\) is an isometric immersion, \(\|\tilde{v}\|_2 = \|v_H\|_{G_\lambda}\)
    /// and \(\langle \tilde{u}, \tilde{v} \rangle_2 = \langle u_H, v_H \rangle_{G_\lambda}\)
    /// with condition number \(\kappa(\tilde{J}_Z) = \sqrt{\kappa(G_\lambda)}\).
    fn augmented_tangent(&self, v_hat: &[f64]) -> Vec<f64> {
        let d = self.dim();
        let k = self.free_dim();
        let mut aug = vec![0.0_f64; d + k];
        for mu in 0..d {
            let jz_row = self.jz.row(mu);
            let jv = match jz_row.as_slice() {
                Some(s) => dot2(s, v_hat),
                None => {
                    let mut acc = Sum2::new();
                    for col in 0..k {
                        acc.add_prod(self.jz[[mu, col]], v_hat[col]);
                    }
                    acc.value()
                }
            };
            aug[mu] = self.sqrt_weights[mu] * jv;
        }
        for col in 0..k {
            aug[d + col] = self.sqrt_damping * v_hat[col];
        }
        aug
    }

    /// Exact pullback metric inner product
    /// \(\langle u_H, v_H \rangle_{G_\lambda} = (J u_H)^T W (J v_H) + \lambda\, u_H^T v_H\).
    pub fn metric_inner(&self, u: &[f64], v: &[f64]) -> Result<f64, DescError> {
        let u_hat = self.to_reduced(u)?;
        let v_hat = self.to_reduced(v)?;
        if self.free_dim() == 0 {
            return Ok(0.0);
        }
        let aug_u = self.augmented_tangent(&u_hat);
        let aug_v = self.augmented_tangent(&v_hat);
        Ok(dot2(&aug_u, &aug_v))
    }

    /// Overflow- and underflow-free pullback metric norm \(\|v_H\|_{G_\lambda}\) via `blue_norm2`.
    pub fn metric_norm(&self, v: &[f64]) -> Result<f64, DescError> {
        let v_hat = self.to_reduced(v)?;
        if self.free_dim() == 0 {
            return Ok(0.0);
        }
        let aug_v = self.augmented_tangent(&v_hat);
        Ok(blue_norm2(&aug_v))
    }

    /// Squared pullback metric norm \(\|v_H\|_{G_\lambda}^2\).
    pub fn metric_norm_sq(&self, v: &[f64]) -> Result<f64, DescError> {
        let n = self.metric_norm(v)?;
        Ok(n * n)
    }

    // =========================================================================
    // 1. Exact Levi-Civita Christoffel Symbol Contraction
    // =========================================================================

    /// Compute the reduced Christoffel contraction \(\hat{\Gamma} = G_\lambda^{-1} J_Z^T W d^2\Phi \in \mathbb{R}^k\)
    /// from a precomputed directional second derivative `d2_phi` (length `D`).
    fn christoffel_reduced_from_d2(&self, d2_phi: &[f64]) -> Result<Vec<f64>, DescError> {
        let d = self.dim();
        if d2_phi.len() != d {
            return Err(DescError::DimensionMismatch {
                expected: d,
                got: d2_phi.len(),
            });
        }
        if d2_phi.iter().any(|x| !x.is_finite()) {
            return Err(DescError::InvalidConfig(
                "non-finite d2_phi in christoffel_reduced_from_d2".into(),
            ));
        }
        let k = self.free_dim();
        if k == 0 {
            return Ok(Vec::new());
        }
        let mut rhs_hat = vec![0.0_f64; k];
        for col in 0..k {
            let mut acc = Sum2::new();
            for mu in 0..d {
                acc.add_prod(self.jz[[mu, col]], self.weights[mu] * d2_phi[mu]);
            }
            rhs_hat[col] = acc.value();
        }
        self.factor.solve(&rhs_hat)
    }

    /// Exact Levi-Civita Christoffel symbol contraction from a precomputed
    /// \(D^2\Phi(x)[u_H, v_H] \in \mathbb{R}^D\):
    /// \[
    ///   \Gamma(x)[u, v] = Z G_\lambda^{-1} J_Z^T W \, D^2\Phi(x)[u_H, v_H].
    /// \]
    pub fn christoffel_from_d2(&self, d2_phi: &[f64]) -> Result<Vec<f64>, DescError> {
        let gamma_hat = self.christoffel_reduced_from_d2(d2_phi)?;
        self.lift_horizontal(&gamma_hat)
    }

    /// Exact Levi-Civita Christoffel symbol contraction \(\Gamma(x)[u, v]\) on \((\mathcal{H}, G_\lambda)\):
    /// \[
    ///   \Gamma(x)[u, v] = Z G_\lambda^{-1} J_Z^T W\, D^2\Phi(x)[u_H, v_H].
    /// \]
    ///
    /// Bilinear and symmetric in `(u, v)`, and strictly orthogonal to the forbidden constraint subspace.
    pub fn levi_civita_christoffel(
        &self,
        desc: &dyn Descriptor,
        sys: &SystemView<'_>,
        u: &[f64],
        v: &[f64],
    ) -> Result<Vec<f64>, DescError> {
        self.check_sys_and_desc(desc, sys)?;
        let u_h = self.project_horizontal(u)?;
        let v_h = self.project_horizontal(v)?;
        if self.free_dim() == 0 {
            return Ok(vec![0.0_f64; self.n_dof()]);
        }
        let mut d2 = vec![0.0_f64; self.dim()];
        desc.directional_second_derivative(sys, &u_h, &v_h, &mut d2)?;
        self.christoffel_from_d2(&d2)
    }

    // =========================================================================
    // 2. Exact Second-Order Geodesic (Exponential-Map) Retraction
    // =========================================================================

    /// Exact second-order geodesic retraction matching \(\operatorname{Exp}_x(v_H)\) to \(O(\|v_H\|^3)\):
    /// \[
    ///   R_x^{(2)}(v) = x + v_H - \tfrac{1}{2}\Gamma(x)[v_H, v_H].
    /// \]
    pub fn geodesic_retraction(
        &self,
        desc: &dyn Descriptor,
        sys: &SystemView<'_>,
        v: &[f64],
    ) -> Result<GeodesicRetractionResult, DescError> {
        self.check_sys_and_desc(desc, sys)?;
        let v_hat = self.to_reduced(v)?;
        let v_h = self.lift_horizontal(&v_hat)?;
        let n_dof = self.n_dof();

        if self.free_dim() == 0 {
            return Ok(GeodesicRetractionResult {
                horizontal_velocity: vec![0.0_f64; n_dof],
                christoffel_term: vec![0.0_f64; n_dof],
                displacement: vec![0.0_f64; n_dof],
                retracted_positions: sys.positions.to_vec(),
                velocity_metric_norm: 0.0,
                acceleration_metric_norm: 0.0,
                acceleration_ratio: 0.0,
            });
        }

        let mut d2 = vec![0.0_f64; self.dim()];
        desc.directional_second_derivative(sys, &v_h, &v_h, &mut d2)?;
        let gamma_hat = self.christoffel_reduced_from_d2(&d2)?;
        let christoffel_term = self.lift_horizontal(&gamma_hat)?;

        let mut displacement = vec![0.0_f64; n_dof];
        for i in 0..n_dof {
            displacement[i] = if self.frozen_coordinates[i] {
                0.0
            } else {
                v_h[i] - 0.5 * christoffel_term[i]
            };
        }

        let mut retracted_positions = sys.positions.to_vec();
        for (slot, &atom_idx) in sys.moving_indices().iter().enumerate() {
            retracted_positions[atom_idx][0] += displacement[3 * slot];
            retracted_positions[atom_idx][1] += displacement[3 * slot + 1];
            retracted_positions[atom_idx][2] += displacement[3 * slot + 2];
        }

        let vel_norm = blue_norm2(&self.augmented_tangent(&v_hat));
        let acc_norm = blue_norm2(&self.augmented_tangent(&gamma_hat));
        let acceleration_ratio = if vel_norm > 0.0 {
            acc_norm / vel_norm
        } else {
            0.0
        };

        Ok(GeodesicRetractionResult {
            horizontal_velocity: v_h,
            christoffel_term,
            displacement,
            retracted_positions,
            velocity_metric_norm: vel_norm,
            acceleration_metric_norm: acc_norm,
            acceleration_ratio,
        })
    }

    // =========================================================================
    // 3. Exact First-Order Levi-Civita Parallel Transport
    // =========================================================================

    /// Exact first-order Levi-Civita parallel transport of tangent vector `w` along step `v`:
    /// \[
    ///   P_{x \to R_x(v)}(w) = w_H - \Gamma(x)[v_H, w_H].
    /// \]
    pub fn parallel_transport(
        &self,
        desc: &dyn Descriptor,
        sys: &SystemView<'_>,
        v: &[f64],
        w: &[f64],
    ) -> Result<Vec<f64>, DescError> {
        self.check_sys_and_desc(desc, sys)?;
        let v_h = self.project_horizontal(v)?;
        let w_h = self.project_horizontal(w)?;
        let n_dof = self.n_dof();
        if self.free_dim() == 0 {
            return Ok(vec![0.0_f64; n_dof]);
        }
        let mut d2 = vec![0.0_f64; self.dim()];
        desc.directional_second_derivative(sys, &v_h, &w_h, &mut d2)?;
        let gamma = self.christoffel_from_d2(&d2)?;
        let mut out = vec![0.0_f64; n_dof];
        for i in 0..n_dof {
            out[i] = if self.frozen_coordinates[i] {
                0.0
            } else {
                w_h[i] - gamma[i]
            };
        }
        Ok(out)
    }

    // =========================================================================
    // 4. Exact Matrix-Free Riemannian Gradient & Hessian-Vector Product
    // =========================================================================

    /// Exact constrained Riemannian gradient \(g_R = Z G_\lambda^{-1} Z^T \nabla E(x)\).
    pub fn riemannian_gradient(&self, euclid_grad: &[f64]) -> Result<Vec<f64>, DescError> {
        let g_hat = self.to_reduced(euclid_grad)?;
        if self.free_dim() == 0 {
            return Ok(vec![0.0_f64; self.n_dof()]);
        }
        let g_r_hat = self.factor.solve(&g_hat)?;
        self.lift_horizontal(&g_r_hat)
    }

    /// Exact matrix-free Riemannian Hessian-vector product \(\operatorname{Hess}_{G_\lambda} E(x)\lbrack v_H\rbrack\).
    ///
    /// Given a scalar potential \(E(x)\) with Euclidean gradient `euclid_grad` \(= \nabla E(x)\)
    /// and Euclidean Hessian-vector product `euclid_hvp` \(= (\nabla^2 E(x)) v_H\) evaluated
    /// along `v_H = self.project_horizontal(v)`:
    /// \[
    ///   g_R = Z G_\lambda^{-1} Z^T \nabla E(x), \qquad
    ///   w_{\mathrm{eff},\mu} = w_\mu (J g_R)_\mu,
    /// \]
    /// \[
    ///   \operatorname{Hess}_{G_\lambda} E(x)\lbrack v_H\rbrack
    ///     = Z G_\lambda^{-1} Z^T \Big( h_v - \sum_{\mu=1}^D w_{\mathrm{eff},\mu} (\nabla^2 \Phi_\mu(x)) v_H \Big).
    /// \]
    pub fn riemannian_hvp(
        &self,
        desc: &dyn Descriptor,
        sys: &SystemView<'_>,
        euclid_grad: &[f64],
        v: &[f64],
        euclid_hvp: &[f64],
    ) -> Result<Vec<f64>, DescError> {
        self.check_sys_and_desc(desc, sys)?;
        self.check_vec(euclid_grad, "euclid_grad")?;
        self.check_vec(euclid_hvp, "euclid_hvp")?;
        let v_h = self.project_horizontal(v)?;
        let n_dof = self.n_dof();
        let k = self.free_dim();
        if k == 0 {
            return Ok(vec![0.0_f64; n_dof]);
        }

        // g_R_hat = G_lambda^{-1} Z^T g
        let g_hat = self.to_reduced(euclid_grad)?;
        let g_r_hat = self.factor.solve(&g_hat)?;

        // w_eff[mu] = w[mu] * (J g_R)[mu] = w[mu] * (J_Z g_R_hat)[mu]
        let d = self.dim();
        let mut w_eff = vec![0.0_f64; d];
        for mu in 0..d {
            let jz_row = self.jz.row(mu);
            let jg = match jz_row.as_slice() {
                Some(s) => dot2(s, &g_r_hat),
                None => {
                    let mut acc = Sum2::new();
                    for col in 0..k {
                        acc.add_prod(self.jz[[mu, col]], g_r_hat[col]);
                    }
                    acc.value()
                }
            };
            w_eff[mu] = self.weights[mu] * jg;
        }

        // christoffel_corr = (D_{v_H} J)^T w_eff = sum_mu w_eff[mu] (nabla^2 Phi_mu) v_H
        let mut christoffel_corr = vec![0.0_f64; n_dof];
        desc.weighted_hessian_vec(sys, &w_eff, &v_h, &mut christoffel_corr)?;

        let mut net = vec![0.0_f64; n_dof];
        for i in 0..n_dof {
            net[i] = euclid_hvp[i] - christoffel_corr[i];
        }
        let net_hat = self.to_reduced(&net)?;
        let hess_hat = self.factor.solve(&net_hat)?;
        self.lift_horizontal(&hess_hat)
    }

    // =========================================================================
    // 5. Exact Gauss Second Fundamental Form & Normal / Chart-Fold Curvature
    // =========================================================================

    /// Compute the exact Gauss second fundamental form \(\widetilde{\mathrm{II}}(u, v)\)
    /// together with the reduced Christoffel coordinates \(\hat{\Gamma} = Z^T \Gamma[u_H, v_H]\)
    /// from a precomputed directional second derivative `d2_phi`.
    fn second_fundamental_form_with_reduced_gamma(
        &self,
        d2_phi: &[f64],
    ) -> Result<(SecondFundamentalForm, Vec<f64>), DescError> {
        let d = self.dim();
        let k = self.free_dim();
        let gamma_hat = self.christoffel_reduced_from_d2(d2_phi)?;
        let christoffel = self.lift_horizontal(&gamma_hat)?;

        let mut desc_part = vec![0.0_f64; d];
        for mu in 0..d {
            let mut acc = Sum2::from_value(d2_phi[mu]);
            for col in 0..k {
                acc.add_prod(-self.jz[[mu, col]], gamma_hat[col]);
            }
            desc_part[mu] = self.sqrt_weights[mu] * acc.value();
        }

        let neg_sqrt_lam = -self.sqrt_damping;
        let reg_part: Vec<f64> = christoffel.iter().map(|&g| neg_sqrt_lam * g).collect();
        debug_assert_eq!(reg_part.len(), self.n_dof());

        let desc_norm = blue_norm2(&desc_part);
        let reg_norm = blue_norm2(&reg_part);
        let norm = blue_norm2(&[desc_norm, reg_norm]);

        Ok((
            SecondFundamentalForm {
                desc: desc_part,
                reg: reg_part,
                christoffel,
                desc_norm,
                reg_norm,
                norm,
            },
            gamma_hat,
        ))
    }

    /// Compute the exact Gauss second fundamental form \(\widetilde{\mathrm{II}}(u, v)\)
    /// from a precomputed directional second derivative `d2_phi` \(= D^2\Phi(x)[u_H, v_H]\).
    pub fn second_fundamental_form_from_d2(
        &self,
        d2_phi: &[f64],
    ) -> Result<SecondFundamentalForm, DescError> {
        let (ii, _) = self.second_fundamental_form_with_reduced_gamma(d2_phi)?;
        Ok(ii)
    }

    /// Exact Gauss second fundamental form \(\widetilde{\mathrm{II}}(u, v)\) of the
    /// isometric graph immersion \(\tilde{\Phi}(x) = (W^{1/2}\Phi(x), \sqrt{\lambda}\, x)\).
    pub fn second_fundamental_form(
        &self,
        desc: &dyn Descriptor,
        sys: &SystemView<'_>,
        u: &[f64],
        v: &[f64],
    ) -> Result<SecondFundamentalForm, DescError> {
        self.check_sys_and_desc(desc, sys)?;
        let u_h = self.project_horizontal(u)?;
        let v_h = self.project_horizontal(v)?;
        if self.free_dim() == 0 {
            return Ok(SecondFundamentalForm {
                desc: vec![0.0_f64; self.dim()],
                reg: vec![0.0_f64; self.n_dof()],
                christoffel: vec![0.0_f64; self.n_dof()],
                desc_norm: 0.0,
                reg_norm: 0.0,
                norm: 0.0,
            });
        }
        let mut d2 = vec![0.0_f64; self.dim()];
        desc.directional_second_derivative(sys, &u_h, &v_h, &mut d2)?;
        self.second_fundamental_form_from_d2(&d2)
    }

    /// Compute the tangential projection residual \(\tilde{J}_Z^T \widetilde{\mathrm{II}} \in \mathbb{R}^k\).
    ///
    /// For any [`SecondFundamentalForm`] returned by this metric, every entry vanishes
    /// identically to machine precision (`O(u)`).
    pub fn tangent_projection_residual(
        &self,
        ii: &SecondFundamentalForm,
    ) -> Result<Vec<f64>, DescError> {
        if ii.desc.len() != self.dim() {
            return Err(DescError::DimensionMismatch {
                expected: self.dim(),
                got: ii.desc.len(),
            });
        }
        if ii.reg.len() != self.n_dof() {
            return Err(DescError::DimensionMismatch {
                expected: self.n_dof(),
                got: ii.reg.len(),
            });
        }
        let k = self.free_dim();
        let mut res = vec![0.0_f64; k];
        for col in 0..k {
            let mut acc = Sum2::new();
            for mu in 0..self.dim() {
                acc.add_prod(self.sqrt_weights[mu] * self.jz[[mu, col]], ii.desc[mu]);
            }
            let zb = &self.z_basis[col];
            for m in 0..self.n_dof() {
                acc.add_prod(self.sqrt_damping * zb[m], ii.reg[m]);
            }
            res[col] = acc.value();
        }
        Ok(res)
    }

    /// Parameter-free directional normal / chart-fold curvature along tangent vector `v`:
    /// - \(\kappa_{\mathrm{normal}}(x, v) = \|\widetilde{\mathrm{II}}(v, v)\|_2 / \|v_H\|_{G_\lambda}^2\)
    /// - \(\mathrm{curvature\_radius}(x, v) = 1 / \kappa_{\mathrm{normal}}(x, v)\) (`f64::INFINITY` if flat)
    /// - \(\mathrm{geodesic\_acceleration\_ratio}(x, v) = \|\Gamma(x)[v_H, v_H]\|_{G_\lambda} / \|v_H\|_{G_\lambda}\).
    pub fn normal_curvature(
        &self,
        desc: &dyn Descriptor,
        sys: &SystemView<'_>,
        v: &[f64],
    ) -> Result<NormalCurvatureReport, DescError> {
        self.check_sys_and_desc(desc, sys)?;
        let v_hat = self.to_reduced(v)?;
        let v_h = self.lift_horizontal(&v_hat)?;
        if self.free_dim() == 0 {
            return Ok(NormalCurvatureReport {
                second_fundamental_form: SecondFundamentalForm {
                    desc: vec![0.0_f64; self.dim()],
                    reg: vec![0.0_f64; self.n_dof()],
                    christoffel: vec![0.0_f64; self.n_dof()],
                    desc_norm: 0.0,
                    reg_norm: 0.0,
                    norm: 0.0,
                },
                velocity_metric_norm: 0.0,
                kappa_normal: 0.0,
                curvature_radius: f64::INFINITY,
                geodesic_acceleration_ratio: 0.0,
            });
        }

        let vel_norm = blue_norm2(&self.augmented_tangent(&v_hat));
        let mut d2 = vec![0.0_f64; self.dim()];
        desc.directional_second_derivative(sys, &v_h, &v_h, &mut d2)?;
        let (ii, gamma_hat) = self.second_fundamental_form_with_reduced_gamma(&d2)?;

        if vel_norm == 0.0 {
            return Ok(NormalCurvatureReport {
                second_fundamental_form: ii,
                velocity_metric_norm: 0.0,
                kappa_normal: 0.0,
                curvature_radius: f64::INFINITY,
                geodesic_acceleration_ratio: 0.0,
            });
        }

        // Compute (||II|| / ||v||_G) / ||v||_G to avoid intermediate squaring overflow.
        let kappa_normal = (ii.norm / vel_norm) / vel_norm;
        let eps = 2.0 * unit_roundoff();
        let curvature_radius = if kappa_normal > eps {
            1.0 / kappa_normal
        } else {
            f64::INFINITY
        };
        let acc_norm = blue_norm2(&self.augmented_tangent(&gamma_hat));
        let geodesic_acceleration_ratio = acc_norm / vel_norm;

        Ok(NormalCurvatureReport {
            second_fundamental_form: ii,
            velocity_metric_norm: vel_norm,
            kappa_normal,
            curvature_radius,
            geodesic_acceleration_ratio,
        })
    }

    // =========================================================================
    // 6. Exact Intrinsic Sectional Curvature via the Gauss Equation
    // =========================================================================

    /// Exact intrinsic, coordinate-frame-invariant, E(3)-invariant Riemannian sectional
    /// curvature \(K(u, v)\) of the 2-plane \(\operatorname{span}(u_H, v_H)\) via the
    /// Gauss equation:
    /// \[
    ///   R(u, v, v, u) = \langle \widetilde{\mathrm{II}}(u, u), \widetilde{\mathrm{II}}(v, v) \rangle
    ///                   - \|\widetilde{\mathrm{II}}(u, v)\|_2^2,
    ///   \qquad
    ///   K(u, v) = \frac{R(u, v, v, u)}{\|u_H\|_G^2 \|v_H\|_G^2 - \langle u_H, v_H \rangle_G^2}.
    /// \]
    ///
    /// Uses a single 106-bit `Sum2` accumulator for \(R(u, v, v, u)\) (preventing
    /// cancellation on developable/flat immersions) and Kahan's singularity-free
    /// [`rgsafemath_core::angle_rad`] for the 2-plane parallelogram area.
    ///
    /// Returns [`DescError::InvalidGeometry`] when `u` or `v` has no horizontal part, or
    /// when the angle between them in \(G_\lambda\) is not larger than the rounding of
    /// two collinear inputs.
    pub fn sectional_curvature(
        &self,
        desc: &dyn Descriptor,
        sys: &SystemView<'_>,
        u: &[f64],
        v: &[f64],
    ) -> Result<SectionalCurvatureReport, DescError> {
        self.check_sys_and_desc(desc, sys)?;
        let u_hat = self.to_reduced(u)?;
        let v_hat = self.to_reduced(v)?;
        if self.free_dim() < 2 {
            return Err(DescError::InvalidGeometry(
                "sectional curvature requires at least 2 free horizontal degrees of freedom".into(),
            ));
        }

        let aug_u = self.augmented_tangent(&u_hat);
        let aug_v = self.augmented_tangent(&v_hat);
        let nu = blue_norm2(&aug_u);
        let nv = blue_norm2(&aug_v);
        let theta = angle_rad(&aug_u, &aug_v);
        let sin_theta = sin_certified(theta);
        // Exactly collinear inputs still enclose a small angle. Rounding v and forming
        // Z^T v with `dot2` move the reduced vector by at most 2 u ||v||, and
        // (W^{1/2} J_Z, sqrt(lambda) I_k) stretches that by at most sqrt(tr G_lambda),
        // so the direction of v~ is known to 2 u sqrt(tr G_lambda) ||v|| / ||v||_G.
        // No fixed multiple of u bounds this when the metric is soft along v and stiff
        // across it. The products inside v~ (2 u per vector) and the normalisation and
        // arc tangent of `angle_rad` (about 10 u) stay below the constant 16 u.
        let k = self.free_dim();
        let stretch = (0..k)
            .map(|i| self.gram_lambda[i * k + i])
            .sum::<f64>()
            .sqrt();
        let tol =
            unit_roundoff() * (16.0 + 2.0 * stretch * (blue_norm2(u) / nu + blue_norm2(v) / nv));
        if !(nu > 0.0 && nv > 0.0 && theta.is_finite() && sin_theta.abs() > tol) {
            return Err(DescError::InvalidGeometry(
                "tangent vectors span a degenerate 2-plane (zero or collinear in G_lambda)".into(),
            ));
        }
        let area = nu * nv * sin_theta;
        let area_sq = area * area;
        if !(area_sq.is_finite() && area_sq > 0.0) {
            return Err(DescError::InvalidGeometry(
                "2-plane area_sq underflowed or overflowed".into(),
            ));
        }

        let u_h = self.lift_horizontal(&u_hat)?;
        let v_h = self.lift_horizontal(&v_hat)?;
        let d = self.dim();
        let mut d2_uu = vec![0.0_f64; d];
        let mut d2_vv = vec![0.0_f64; d];
        let mut d2_uv = vec![0.0_f64; d];
        desc.directional_second_derivative(sys, &u_h, &u_h, &mut d2_uu)?;
        desc.directional_second_derivative(sys, &v_h, &v_h, &mut d2_vv)?;
        desc.directional_second_derivative(sys, &u_h, &v_h, &mut d2_uv)?;

        let ii_uu = self.second_fundamental_form_from_d2(&d2_uu)?;
        let ii_vv = self.second_fundamental_form_from_d2(&d2_vv)?;
        let ii_uv = self.second_fundamental_form_from_d2(&d2_uv)?;

        // Accumulate <II(u,u), II(v,v)> - ||II(u,v)||_2^2 in a single 106-bit Sum2
        // to preserve exact cancellation on flat / developable manifolds.
        let mut r_acc = Sum2::new();
        for mu in 0..d {
            r_acc.add_prod(ii_uu.desc[mu], ii_vv.desc[mu]);
            r_acc.add_prod(-ii_uv.desc[mu], ii_uv.desc[mu]);
        }
        for m in 0..self.n_dof() {
            r_acc.add_prod(ii_uu.reg[m], ii_vv.reg[m]);
            r_acc.add_prod(-ii_uv.reg[m], ii_uv.reg[m]);
        }
        let riemann_uvvu = r_acc.value();
        let sectional_curvature = riemann_uvvu / area_sq;

        Ok(SectionalCurvatureReport {
            riemann_uvvu,
            area_sq,
            sectional_curvature,
            angle_rad: theta,
            ii_uu,
            ii_vv,
            ii_uv,
        })
    }

    // =========================================================================
    // 7. Curvature-Adaptive Geodesic Trust-Region Retraction
    // =========================================================================

    /// Parameter-free curvature-adaptive second-order geodesic trust-region retraction.
    ///
    /// Computes both the normal chart-fold curvature
    /// \(\kappa_N = \|\widetilde{\mathrm{II}}(v, v)\|_2 / \|v_H\|_{G_\lambda}^2\)
    /// and the geodesic acceleration ratio
    /// \(\eta = \|\Gamma[v_H, v_H]\|_{G_\lambda} / \|v_H\|_{G_\lambda}\)
    /// in a single \(D^2\Phi(x)[v_H, v_H]\) evaluation, then scales the step by
    /// \[
    ///   t_{\mathrm{eff}} = \min\!\big(1,\ t_{\mathrm{fold}},\ t_{\mathrm{acc}}\big),
    ///   \qquad
    ///   t_{\mathrm{fold}} = \min\!\left(1, \frac{1}{\kappa_N \|v_H\|_{G_\lambda}}\right),
    ///   \qquad
    ///   t_{\mathrm{acc}} = \min\!\left(1, \frac{2}{\eta}\right),
    /// \]
    /// and applies exact quadratic scaling
    /// \(\Delta x = t_{\mathrm{eff}} v_H - \tfrac{1}{2} t_{\mathrm{eff}}^2 \Gamma[v_H, v_H]\)
    /// with zero additional second-derivative evaluations.
    pub fn curvature_adaptive_geodesic_retraction(
        &self,
        desc: &dyn Descriptor,
        sys: &SystemView<'_>,
        v: &[f64],
    ) -> Result<CurvatureAdaptiveRetraction, DescError> {
        self.check_sys_and_desc(desc, sys)?;
        let v_hat = self.to_reduced(v)?;
        let v_h = self.lift_horizontal(&v_hat)?;
        let n_dof = self.n_dof();

        if self.free_dim() == 0 {
            return Ok(CurvatureAdaptiveRetraction {
                step_scale: 1.0,
                clipped_by_curvature: false,
                kappa_normal: 0.0,
                curvature_radius: f64::INFINITY,
                retraction: GeodesicRetractionResult {
                    horizontal_velocity: vec![0.0_f64; n_dof],
                    christoffel_term: vec![0.0_f64; n_dof],
                    displacement: vec![0.0_f64; n_dof],
                    retracted_positions: sys.positions.to_vec(),
                    velocity_metric_norm: 0.0,
                    acceleration_metric_norm: 0.0,
                    acceleration_ratio: 0.0,
                },
            });
        }

        let vel_norm = blue_norm2(&self.augmented_tangent(&v_hat));
        if vel_norm == 0.0 {
            return Ok(CurvatureAdaptiveRetraction {
                step_scale: 1.0,
                clipped_by_curvature: false,
                kappa_normal: 0.0,
                curvature_radius: f64::INFINITY,
                retraction: GeodesicRetractionResult {
                    horizontal_velocity: v_h,
                    christoffel_term: vec![0.0_f64; n_dof],
                    displacement: vec![0.0_f64; n_dof],
                    retracted_positions: sys.positions.to_vec(),
                    velocity_metric_norm: 0.0,
                    acceleration_metric_norm: 0.0,
                    acceleration_ratio: 0.0,
                },
            });
        }

        let mut d2 = vec![0.0_f64; self.dim()];
        desc.directional_second_derivative(sys, &v_h, &v_h, &mut d2)?;
        let (ii, gamma_hat) = self.second_fundamental_form_with_reduced_gamma(&d2)?;

        let deflection = ii.norm / vel_norm;
        let kappa_normal = deflection / vel_norm;
        let eps = 2.0 * unit_roundoff();
        let curvature_radius = if kappa_normal > eps {
            1.0 / kappa_normal
        } else {
            f64::INFINITY
        };

        let acc_norm = blue_norm2(&self.augmented_tangent(&gamma_hat));
        let eta = acc_norm / vel_norm;

        let t_fold = if deflection > 1.0 {
            1.0 / deflection
        } else {
            1.0
        };
        let t_acc = if eta > 2.0 { 2.0 / eta } else { 1.0 };
        let step_scale = t_fold.min(t_acc).min(1.0);
        let clipped_by_curvature = step_scale < 1.0;

        let step_scale_sq = step_scale * step_scale;
        let mut scaled_v_h = vec![0.0_f64; n_dof];
        let mut scaled_gamma = vec![0.0_f64; n_dof];
        let mut displacement = vec![0.0_f64; n_dof];
        for i in 0..n_dof {
            if self.frozen_coordinates[i] {
                scaled_v_h[i] = 0.0;
                scaled_gamma[i] = 0.0;
                displacement[i] = 0.0;
            } else {
                let sv = step_scale * v_h[i];
                let sg = step_scale_sq * ii.christoffel[i];
                scaled_v_h[i] = sv;
                scaled_gamma[i] = sg;
                displacement[i] = sv - 0.5 * sg;
            }
        }

        let mut retracted_positions = sys.positions.to_vec();
        for (slot, &atom_idx) in sys.moving_indices().iter().enumerate() {
            retracted_positions[atom_idx][0] += displacement[3 * slot];
            retracted_positions[atom_idx][1] += displacement[3 * slot + 1];
            retracted_positions[atom_idx][2] += displacement[3 * slot + 2];
        }

        Ok(CurvatureAdaptiveRetraction {
            step_scale,
            clipped_by_curvature,
            kappa_normal,
            curvature_radius,
            retraction: GeodesicRetractionResult {
                horizontal_velocity: scaled_v_h,
                christoffel_term: scaled_gamma,
                displacement,
                retracted_positions,
                velocity_metric_norm: step_scale * vel_norm,
                acceleration_metric_norm: step_scale_sq * acc_norm,
                acceleration_ratio: step_scale * eta,
            },
        })
    }

    // =========================================================================
    // 8. Exact Intrinsic Ricci, Mean, and Scalar Curvature
    // =========================================================================

    /// Construct an exact \(G_\lambda\)-orthonormal horizontal basis
    /// \(\{e_1, \dots, e_k\} \subset \mathcal{H}\) satisfying
    /// \(\langle e_a, e_b \rangle_{G_\lambda} = \delta_{ab}\) to machine precision.
    ///
    /// Solves \(L^T y_a = \hat{e}_a\) (with symmetric Ruiz post-scaling \(c_a = D y_a\)
    /// when active) and lifts \(e_a = Z c_a \in \mathcal{H}\).
    pub fn metric_orthonormal_basis(&self) -> Result<Vec<Vec<f64>>, DescError> {
        let k = self.free_dim();
        let mut basis = Vec::with_capacity(k);
        let mut rhs = vec![0.0_f64; k];
        for a in 0..k {
            rhs[a] = 1.0;
            let c_a = self.factor.solve_upper_transpose(&rhs)?;
            rhs[a] = 0.0;
            basis.push(self.lift_horizontal(&c_a)?);
        }
        Ok(basis)
    }

    /// Exact intrinsic directional Ricci curvature along horizontal tangent vector \(u_H\)
    /// via the contracted Gauss equation:
    /// \[
    ///   \mathbf{H} = \sum_{a=1}^k \widetilde{\mathrm{II}}(e_a, e_a),
    ///   \qquad
    ///   \operatorname{Ric}(u_H, u_H)
    ///     = \langle \widetilde{\mathrm{II}}(u_H, u_H), \mathbf{H} \rangle
    ///       - \sum_{a=1}^k \|\widetilde{\mathrm{II}}(u_H, e_a)\|_2^2,
    /// \]
    /// with normalized Ricci curvature \(\operatorname{ric}(u_H) = \operatorname{Ric}(u_H, u_H) / \|u_H\|_{G_\lambda}^2\).
    pub fn ricci_curvature(
        &self,
        desc: &dyn Descriptor,
        sys: &SystemView<'_>,
        u: &[f64],
    ) -> Result<RicciCurvatureReport, DescError> {
        self.check_sys_and_desc(desc, sys)?;
        let u_hat = self.to_reduced(u)?;
        let u_h = self.lift_horizontal(&u_hat)?;
        let d = self.dim();
        let n_dof = self.n_dof();
        let k = self.free_dim();

        if k == 0 {
            return Ok(RicciCurvatureReport {
                ricci_uu: 0.0,
                tangent_metric_norm: 0.0,
                normalized_ricci: 0.0,
                mean_curvature_norm: 0.0,
                ii_uu: SecondFundamentalForm {
                    desc: vec![0.0_f64; d],
                    reg: vec![0.0_f64; n_dof],
                    christoffel: vec![0.0_f64; n_dof],
                    desc_norm: 0.0,
                    reg_norm: 0.0,
                    norm: 0.0,
                },
            });
        }

        let u_norm = blue_norm2(&self.augmented_tangent(&u_hat));
        let mut d2_uu = vec![0.0_f64; d];
        desc.directional_second_derivative(sys, &u_h, &u_h, &mut d2_uu)?;
        let ii_uu = self.second_fundamental_form_from_d2(&d2_uu)?;

        let basis = self.metric_orthonormal_basis()?;
        let mut h_desc_acc = vec![Sum2::new(); d];
        let mut h_reg_acc = vec![Sum2::new(); n_dof];
        let mut ric_acc = Sum2::new();
        let mut d2_aa = vec![0.0_f64; d];
        let mut d2_ua = vec![0.0_f64; d];

        for e_a in &basis {
            desc.directional_second_derivative(sys, e_a, e_a, &mut d2_aa)?;
            let ii_aa = self.second_fundamental_form_from_d2(&d2_aa)?;
            for mu in 0..d {
                h_desc_acc[mu].add(ii_aa.desc[mu]);
            }
            for m in 0..n_dof {
                h_reg_acc[m].add(ii_aa.reg[m]);
            }
            if k >= 2 && u_norm > 0.0 {
                desc.directional_second_derivative(sys, &u_h, e_a, &mut d2_ua)?;
                let ii_ua = self.second_fundamental_form_from_d2(&d2_ua)?;
                for mu in 0..d {
                    ric_acc.add_prod(ii_uu.desc[mu], ii_aa.desc[mu]);
                    ric_acc.add_prod(-ii_ua.desc[mu], ii_ua.desc[mu]);
                }
                for m in 0..n_dof {
                    ric_acc.add_prod(ii_uu.reg[m], ii_aa.reg[m]);
                    ric_acc.add_prod(-ii_ua.reg[m], ii_ua.reg[m]);
                }
            }
        }

        let h_desc: Vec<f64> = h_desc_acc.iter().map(Sum2::value).collect();
        let h_reg: Vec<f64> = h_reg_acc.iter().map(Sum2::value).collect();
        let mean_curvature_norm = blue_norm2(&[blue_norm2(&h_desc), blue_norm2(&h_reg)]);

        let (ricci_uu, normalized_ricci) = if k < 2 || u_norm == 0.0 {
            (0.0, 0.0)
        } else {
            let r_uu = ric_acc.value();
            (r_uu, (r_uu / u_norm) / u_norm)
        };

        Ok(RicciCurvatureReport {
            ricci_uu,
            tangent_metric_norm: u_norm,
            normalized_ricci,
            mean_curvature_norm,
            ii_uu,
        })
    }

    /// Exact intrinsic Riemannian scalar curvature \(S(x)\) via the Gauss equation
    /// of the isometric graph immersion \(\tilde{\Phi}\):
    /// \[
    ///   S(x) = \|\mathbf{H}\|_2^2 - \sum_{a=1}^k \sum_{b=1}^k \|\widetilde{\mathrm{II}}(e_a, e_b)\|_2^2
    ///        = 2 \sum_{1 \le a < b \le k} \Big(
    ///            \langle \widetilde{\mathrm{II}}(e_a, e_a), \widetilde{\mathrm{II}}(e_b, e_b) \rangle
    ///            - \|\widetilde{\mathrm{II}}(e_a, e_b)\|_2^2
    ///          \Big),
    /// \]
    /// requiring only \(k(k+1)/2\) symmetric second-derivative evaluations.
    /// Returns `scalar_curvature = 0.0` and `mean_sectional_curvature = 0.0` for `k < 2`.
    pub fn scalar_curvature(
        &self,
        desc: &dyn Descriptor,
        sys: &SystemView<'_>,
    ) -> Result<ScalarCurvatureReport, DescError> {
        self.check_sys_and_desc(desc, sys)?;
        let d = self.dim();
        let n_dof = self.n_dof();
        let k = self.free_dim();

        if k == 0 {
            return Ok(ScalarCurvatureReport {
                scalar_curvature: 0.0,
                mean_curvature_norm: 0.0,
                mean_curvature_desc: vec![0.0_f64; d],
                mean_curvature_reg: vec![0.0_f64; n_dof],
                frobenius_ii_sq: 0.0,
                mean_sectional_curvature: 0.0,
                free_dim: 0,
            });
        }

        let basis = self.metric_orthonormal_basis()?;
        let mut h_desc_acc = vec![Sum2::new(); d];
        let mut h_reg_acc = vec![Sum2::new(); n_dof];
        let mut frob_acc = Sum2::new();
        let mut ii_diag: Vec<SecondFundamentalForm> = Vec::with_capacity(k);
        let mut d2_buf = vec![0.0_f64; d];

        for e_a in &basis {
            desc.directional_second_derivative(sys, e_a, e_a, &mut d2_buf)?;
            let ii_aa = self.second_fundamental_form_from_d2(&d2_buf)?;
            for mu in 0..d {
                let v = ii_aa.desc[mu];
                h_desc_acc[mu].add(v);
                frob_acc.add_prod(v, v);
            }
            for m in 0..n_dof {
                let v = ii_aa.reg[m];
                h_reg_acc[m].add(v);
                frob_acc.add_prod(v, v);
            }
            ii_diag.push(ii_aa);
        }

        let mean_curvature_desc: Vec<f64> = h_desc_acc.iter().map(Sum2::value).collect();
        let mean_curvature_reg: Vec<f64> = h_reg_acc.iter().map(Sum2::value).collect();
        let mean_curvature_norm = blue_norm2(&[
            blue_norm2(&mean_curvature_desc),
            blue_norm2(&mean_curvature_reg),
        ]);

        if k < 2 {
            return Ok(ScalarCurvatureReport {
                scalar_curvature: 0.0,
                mean_curvature_norm,
                mean_curvature_desc,
                mean_curvature_reg,
                frobenius_ii_sq: frob_acc.value().max(0.0),
                mean_sectional_curvature: 0.0,
                free_dim: k,
            });
        }

        let mut scalar_acc = Sum2::new();
        for a in 0..k {
            for b in (a + 1)..k {
                desc.directional_second_derivative(sys, &basis[a], &basis[b], &mut d2_buf)?;
                let ii_ab = self.second_fundamental_form_from_d2(&d2_buf)?;
                for mu in 0..d {
                    let v = ii_ab.desc[mu];
                    frob_acc.add_prod(2.0 * v, v);
                    scalar_acc.add_prod(2.0 * ii_diag[a].desc[mu], ii_diag[b].desc[mu]);
                    scalar_acc.add_prod(-2.0 * v, v);
                }
                for m in 0..n_dof {
                    let v = ii_ab.reg[m];
                    frob_acc.add_prod(2.0 * v, v);
                    scalar_acc.add_prod(2.0 * ii_diag[a].reg[m], ii_diag[b].reg[m]);
                    scalar_acc.add_prod(-2.0 * v, v);
                }
            }
        }

        let scalar_curvature = scalar_acc.value();
        let mean_sectional_curvature = scalar_curvature / ((k * (k - 1)) as f64);

        Ok(ScalarCurvatureReport {
            scalar_curvature,
            mean_curvature_norm,
            mean_curvature_desc,
            mean_curvature_reg,
            frobenius_ii_sq: frob_acc.value().max(0.0),
            mean_sectional_curvature,
            free_dim: k,
        })
    }

    // =========================================================================
    // 9. Exact Matrix-Free Riemannian Truncated-Newton-CG (Steihaug-Toint)
    // =========================================================================

    /// Compute an exact matrix-free Steihaug-Toint truncated-Newton-CG direction
    /// solving \(\operatorname{Hess}_{G_\lambda} E(x)\lbrack s\rbrack = -g_R\) in the pullback
    /// metric inner product \(\langle \cdot, \cdot \rangle_{G_\lambda}\).
    ///
    /// Uses zero magic numbers:
    /// - max iterations \(= \max(k, 1)\) where \(k = \dim(\mathcal{H})\),
    /// - Eisenstat-Walker forcing tolerance
    ///   \(\tau = \|g_R\|_G \max(\min(0.5, \|g_R\|_G^{1/2}), 2\sqrt{u})\),
    /// - non-positive curvature truncation when
    ///   \(\langle p, \operatorname{Hess}_{G_\lambda} E(x)\lbrack p\rbrack \rangle_G \le 2 u \|p\|_G^2\)
    ///   (returning `-g_R` on iteration 0 or the prior descent iterate otherwise, while
    ///   exposing `negative_curvature_direction` for saddle escape / dimer seeding).
    pub fn riemannian_newton_cg<F>(
        &self,
        desc: &dyn Descriptor,
        sys: &SystemView<'_>,
        euclid_grad: &[f64],
        mut euclid_hvp_fn: F,
    ) -> Result<RiemannianNewtonCgResult, DescError>
    where
        F: FnMut(&[f64]) -> Result<Vec<f64>, DescError>,
    {
        self.check_sys_and_desc(desc, sys)?;
        self.check_vec(euclid_grad, "euclid_grad")?;
        let n_dof = self.n_dof();
        let k = self.free_dim();

        if k == 0 {
            return Ok(RiemannianNewtonCgResult {
                direction: vec![0.0_f64; n_dof],
                riemannian_grad: vec![0.0_f64; n_dof],
                grad_metric_norm: 0.0,
                residual_metric_norm: 0.0,
                forcing_tol: 0.0,
                iterations: 0,
                converged: true,
                hit_negative_curvature: false,
                negative_curvature_direction: None,
                model_reduction: 0.0,
            });
        }

        let g_r = self.riemannian_gradient(euclid_grad)?;
        let r0_norm = self.metric_norm(&g_r)?;
        if r0_norm == 0.0 {
            return Ok(RiemannianNewtonCgResult {
                direction: vec![0.0_f64; n_dof],
                riemannian_grad: g_r,
                grad_metric_norm: 0.0,
                residual_metric_norm: 0.0,
                forcing_tol: 0.0,
                iterations: 0,
                converged: true,
                hit_negative_curvature: false,
                negative_curvature_direction: None,
                model_reduction: 0.0,
            });
        }

        let eps_mach = 2.0 * unit_roundoff();
        let forcing_tol = r0_norm * r0_norm.sqrt().clamp(2.0 * unit_roundoff().sqrt(), 0.5);
        let max_iters = k.max(1);

        let mut s = vec![0.0_f64; n_dof];
        let mut r = g_r.clone();
        let mut p: Vec<f64> = r.iter().map(|&x| -x).collect();
        let mut r_norm = r0_norm;
        let mut r_norm_sq = r0_norm * r0_norm;
        let mut iterations = 0usize;
        let mut converged = false;
        let mut hit_negative_curvature = false;
        let mut negative_curvature_direction: Option<Vec<f64>> = None;
        let mut model_reduction = 0.0_f64;

        for iter in 0..max_iters {
            let euclid_hp = euclid_hvp_fn(&p)?;
            let hp = self.riemannian_hvp(desc, sys, euclid_grad, &p, &euclid_hp)?;
            let p_hp = self.metric_inner(&p, &hp)?;
            let p_norm = self.metric_norm(&p)?;
            let p_norm_sq = p_norm * p_norm;
            iterations = iter + 1;

            if !p_hp.is_finite() || p_hp <= eps_mach * p_norm_sq {
                hit_negative_curvature = true;
                if iter == 0 {
                    negative_curvature_direction = Some(p.clone());
                    s = p;
                    let res: Vec<f64> = (0..n_dof).map(|i| hp[i] + g_r[i]).collect();
                    r_norm = self.metric_norm(&res)?;
                    model_reduction = if p_hp.is_finite() {
                        r0_norm * r0_norm - 0.5 * p_hp
                    } else {
                        r0_norm * r0_norm
                    };
                } else {
                    negative_curvature_direction = Some(p);
                }
                break;
            }

            let alpha = r_norm_sq / p_hp;
            for i in 0..n_dof {
                s[i] += alpha * p[i];
                r[i] += alpha * hp[i];
            }
            model_reduction += 0.5 * alpha * r_norm_sq;

            let r_new_norm = self.metric_norm(&r)?;
            r_norm = r_new_norm;
            if r_new_norm <= forcing_tol {
                converged = true;
                break;
            }

            let r_new_norm_sq = r_new_norm * r_new_norm;
            let beta = r_new_norm_sq / r_norm_sq;
            for i in 0..n_dof {
                p[i] = -r[i] + beta * p[i];
            }
            r_norm_sq = r_new_norm_sq;
        }

        Ok(RiemannianNewtonCgResult {
            direction: s,
            riemannian_grad: g_r,
            grad_metric_norm: r0_norm,
            residual_metric_norm: r_norm,
            forcing_tol,
            iterations,
            converged,
            hit_negative_curvature,
            negative_curvature_direction,
            model_reduction,
        })
    }
}

#[cfg(test)]
#[allow(clippy::disallowed_methods)]
mod tests {
    use super::*;
    use crate::schema::{Aggregation, DescriptorSchema, Normalization};
    use crate::system::CellSpec;
    use ndarray::{Array1, ArrayViewMut2};

    /// Self-contained analytic paraboloid descriptor on 1 moving atom (`n_dof = 3`):
    /// \(\Phi(x, y, z) = s \cdot (x,\ y,\ a (x^2 + y^2))\).
    struct ParaboloidDescriptor {
        a: f64,
        scale: f64,
        schema: DescriptorSchema,
    }

    impl ParaboloidDescriptor {
        fn new(a: f64, scale: f64) -> Self {
            Self {
                a,
                scale,
                schema: DescriptorSchema {
                    family: "test_paraboloid".into(),
                    version: 1,
                    dim: 3,
                    aggregation: Aggregation::SystemSum,
                    normalization: Normalization::None,
                    species_vocab: Vec::new(),
                    params_json: format!("{{\"a\":{a},\"scale\":{scale}}}"),
                },
            }
        }

        fn moving_pos(sys: &SystemView<'_>) -> Result<[f64; 3], DescError> {
            let idx = sys.moving_indices();
            if idx.len() != 1 {
                return Err(DescError::InvalidGeometry(
                    "ParaboloidDescriptor expects exactly 1 moving atom".into(),
                ));
            }
            Ok(sys.positions[idx[0]])
        }
    }

    impl Descriptor for ParaboloidDescriptor {
        fn schema(&self) -> &DescriptorSchema {
            &self.schema
        }

        fn dim_for_system(&self, sys: &SystemView<'_>) -> Result<usize, DescError> {
            let _ = Self::moving_pos(sys)?;
            Ok(3)
        }

        fn eval(&self, sys: &SystemView<'_>, out: &mut [f64]) -> Result<(), DescError> {
            let p = Self::moving_pos(sys)?;
            if out.len() != 3 {
                return Err(DescError::DimensionMismatch {
                    expected: 3,
                    got: out.len(),
                });
            }
            let s = self.scale;
            out[0] = s * p[0];
            out[1] = s * p[1];
            out[2] = s * self.a * (p[0] * p[0] + p[1] * p[1]);
            Ok(())
        }

        fn eval_with_jacobian(
            &self,
            sys: &SystemView<'_>,
            val_out: &mut [f64],
            jac_out: &mut ArrayViewMut2<'_, f64>,
        ) -> Result<(), DescError> {
            let p = Self::moving_pos(sys)?;
            self.eval(sys, val_out)?;
            if jac_out.dim() != (3, 3) {
                return Err(DescError::DimensionMismatch {
                    expected: 3,
                    got: jac_out.nrows(),
                });
            }
            let s = self.scale;
            jac_out.fill(0.0);
            jac_out[[0, 0]] = s;
            jac_out[[1, 1]] = s;
            jac_out[[2, 0]] = 2.0 * s * self.a * p[0];
            jac_out[[2, 1]] = 2.0 * s * self.a * p[1];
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
            let _ = Self::moving_pos(sys)?;
            if u.len() != 3 || v.len() != 3 || out.len() != 3 {
                return Err(DescError::DimensionMismatch {
                    expected: 3,
                    got: out.len(),
                });
            }
            out[0] = 0.0;
            out[1] = 0.0;
            out[2] = 2.0 * self.scale * self.a * (u[0] * v[0] + u[1] * v[1]);
            Ok(())
        }

        fn weighted_hessian_vec(
            &self,
            sys: &SystemView<'_>,
            w: &[f64],
            v: &[f64],
            out: &mut [f64],
        ) -> Result<(), DescError> {
            let _ = Self::moving_pos(sys)?;
            if w.len() != 3 || v.len() != 3 || out.len() != 3 {
                return Err(DescError::DimensionMismatch {
                    expected: 3,
                    got: out.len(),
                });
            }
            let c = 2.0 * self.scale * self.a * w[2];
            out[0] = c * v[0];
            out[1] = c * v[1];
            out[2] = 0.0;
            Ok(())
        }
    }

    /// Self-contained genuinely nonlinear, coupled 3-DOF -> 4D analytic descriptor
    /// with non-constant third derivatives (trig + exponential + cubic terms):
    /// - \(\Phi_0 = s (\sin x \cos y + 0.3 x z)\)
    /// - \(\Phi_1 = s (e^{0.5 y} + 0.4 x^2 z)\)
    /// - \(\Phi_2 = s (x^2 y + y z^2 + 0.2 z^3)\)
    /// - \(\Phi_3 = s \cos z\, e^{0.25 x}\)
    struct NonlinearHarmonicDescriptor {
        scale: f64,
        schema: DescriptorSchema,
    }

    impl NonlinearHarmonicDescriptor {
        fn new(scale: f64) -> Self {
            Self {
                scale,
                schema: DescriptorSchema {
                    family: "test_nonlinear_harmonic".into(),
                    version: 1,
                    dim: 4,
                    aggregation: Aggregation::SystemSum,
                    normalization: Normalization::None,
                    species_vocab: Vec::new(),
                    params_json: format!("{{\"scale\":{scale}}}"),
                },
            }
        }

        fn moving_pos(sys: &SystemView<'_>) -> Result<[f64; 3], DescError> {
            let idx = sys.moving_indices();
            if idx.len() != 1 {
                return Err(DescError::InvalidGeometry(
                    "NonlinearHarmonicDescriptor expects exactly 1 moving atom".into(),
                ));
            }
            Ok(sys.positions[idx[0]])
        }

        fn hessians(&self, p: [f64; 3]) -> [[[f64; 3]; 3]; 4] {
            let [x, y, z] = p;
            let s = self.scale;
            let (sx, cx) = x.sin_cos();
            let (sy, cy) = y.sin_cos();
            let (sz, cz) = z.sin_cos();
            let ey = (0.5 * y).exp();
            let ex = (0.25 * x).exp();

            let h0 = [
                [-s * sx * cy, -s * cx * sy, 0.3 * s],
                [-s * cx * sy, -s * sx * cy, 0.0],
                [0.3 * s, 0.0, 0.0],
            ];
            let h1 = [
                [0.8 * s * z, 0.0, 0.8 * s * x],
                [0.0, 0.25 * s * ey, 0.0],
                [0.8 * s * x, 0.0, 0.0],
            ];
            let h2 = [
                [2.0 * s * y, 2.0 * s * x, 0.0],
                [2.0 * s * x, 0.0, 2.0 * s * z],
                [0.0, 2.0 * s * z, s * (2.0 * y + 1.2 * z)],
            ];
            let h3 = [
                [0.0625 * s * cz * ex, 0.0, -0.25 * s * sz * ex],
                [0.0, 0.0, 0.0],
                [-0.25 * s * sz * ex, 0.0, -s * cz * ex],
            ];
            [h0, h1, h2, h3]
        }
    }

    impl Descriptor for NonlinearHarmonicDescriptor {
        fn schema(&self) -> &DescriptorSchema {
            &self.schema
        }

        fn dim_for_system(&self, sys: &SystemView<'_>) -> Result<usize, DescError> {
            let _ = Self::moving_pos(sys)?;
            Ok(4)
        }

        fn eval(&self, sys: &SystemView<'_>, out: &mut [f64]) -> Result<(), DescError> {
            let [x, y, z] = Self::moving_pos(sys)?;
            if out.len() != 4 {
                return Err(DescError::DimensionMismatch {
                    expected: 4,
                    got: out.len(),
                });
            }
            let s = self.scale;
            out[0] = s * (x.sin() * y.cos() + 0.3 * x * z);
            out[1] = s * ((0.5 * y).exp() + 0.4 * x * x * z);
            out[2] = s * (x * x * y + y * z * z + 0.2 * z * z * z);
            out[3] = s * z.cos() * (0.25 * x).exp();
            Ok(())
        }

        fn eval_with_jacobian(
            &self,
            sys: &SystemView<'_>,
            val_out: &mut [f64],
            jac_out: &mut ArrayViewMut2<'_, f64>,
        ) -> Result<(), DescError> {
            let [x, y, z] = Self::moving_pos(sys)?;
            self.eval(sys, val_out)?;
            if jac_out.dim() != (4, 3) {
                return Err(DescError::DimensionMismatch {
                    expected: 4,
                    got: jac_out.nrows(),
                });
            }
            let s = self.scale;
            let (sx, cx) = x.sin_cos();
            let (sy, cy) = y.sin_cos();
            let (sz, cz) = z.sin_cos();
            let ey = (0.5 * y).exp();
            let ex = (0.25 * x).exp();

            jac_out[[0, 0]] = s * (cx * cy + 0.3 * z);
            jac_out[[0, 1]] = -s * sx * sy;
            jac_out[[0, 2]] = 0.3 * s * x;

            jac_out[[1, 0]] = 0.8 * s * x * z;
            jac_out[[1, 1]] = 0.5 * s * ey;
            jac_out[[1, 2]] = 0.4 * s * x * x;

            jac_out[[2, 0]] = 2.0 * s * x * y;
            jac_out[[2, 1]] = s * (x * x + z * z);
            jac_out[[2, 2]] = s * (2.0 * y * z + 0.6 * z * z);

            jac_out[[3, 0]] = 0.25 * s * cz * ex;
            jac_out[[3, 1]] = 0.0;
            jac_out[[3, 2]] = -s * sz * ex;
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
            let p = Self::moving_pos(sys)?;
            if u.len() != 3 || v.len() != 3 || out.len() != 4 {
                return Err(DescError::DimensionMismatch {
                    expected: 4,
                    got: out.len(),
                });
            }
            let hs = self.hessians(p);
            for mu in 0..4 {
                let mut acc = 0.0;
                for i in 0..3 {
                    for j in 0..3 {
                        acc += u[i] * hs[mu][i][j] * v[j];
                    }
                }
                out[mu] = acc;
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
            let p = Self::moving_pos(sys)?;
            if w.len() != 4 || v.len() != 3 || out.len() != 3 {
                return Err(DescError::DimensionMismatch {
                    expected: 3,
                    got: out.len(),
                });
            }
            let hs = self.hessians(p);
            out.fill(0.0);
            for mu in 0..4 {
                let wm = w[mu];
                for i in 0..3 {
                    for j in 0..3 {
                        out[i] += wm * hs[mu][i][j] * v[j];
                    }
                }
            }
            Ok(())
        }
    }

    fn single_atom_sys(pos: &[[f64; 3]; 1]) -> SystemView<'_> {
        SystemView::new(pos, None, CellSpec::Free, None).unwrap()
    }

    /// Test 1: Exact Paraboloid Gaussian Curvature.
    ///
    /// For \(\tilde{\Phi}(x, y) = (\sqrt{w_{xy}} x,\ \sqrt{w_{xy}} y,\ \sqrt{w_z} a (x^2 + y^2),\ \sqrt{\lambda} x,\ \sqrt{\lambda} y)\),
    /// setting \(s = \sqrt{w_{xy} + \lambda}\) maps the image isometrically onto the graph
    /// \(Z = \frac{\sqrt{w_z} a}{s^2}(X^2 + Y^2)\), whose exact Gaussian curvature is
    /// \[
    ///   K(x, y) = \frac{4 w_z a^2}{\big(w_{xy} + \lambda + 4 w_z a^2 (x^2 + y^2)\big)^2}.
    /// \]
    #[test]
    fn paraboloid_exact_gaussian_curvature() {
        let a = 0.85_f64;
        let desc = ParaboloidDescriptor::new(a, 1.0);
        let pos = [[0.7, -0.4, 0.25]];
        let sys = single_atom_sys(&pos);
        let r2 = pos[0][0] * pos[0][0] + pos[0][1] * pos[0][1];

        let frozen_z = PullbackConstraints {
            frozen_coordinates: vec![false, false, true],
            rigid_group_labels: Vec::new(),
            remove_translation: false,
        };
        let uncon = PullbackConstraints::unconstrained(3);

        for &(w_xy, w_z, lam) in &[(1.0, 1.0, 1e-12), (1.0, 1.0, 0.35), (2.5, 1.7, 0.42)] {
            let weights = Array1::from_vec(vec![w_xy, w_xy, w_z]);
            let denom = w_xy + lam + 4.0 * w_z * a * a * r2;
            let k_exact = (4.0 * w_z * a * a) / (denom * denom);

            // Constrained 2D tangent plane (z frozen, k = 2).
            let m2 = PullbackMetric::from_descriptor(&desc, &sys, weights.view(), &frozen_z, lam)
                .unwrap();
            assert_eq!(m2.dim(), 3);
            assert_eq!(m2.n_dof(), 3);
            assert_eq!(m2.free_dim(), 2);
            assert!(m2.oas_rho().is_none());
            assert!(m2.values().is_some());

            let rep2 = m2
                .sectional_curvature(&desc, &sys, &[1.0, 0.0, 0.0], &[0.0, 1.0, 0.0])
                .unwrap();
            assert!(
                (rep2.sectional_curvature - k_exact).abs() < 1e-13,
                "constrained K mismatch (lam={lam}): got {}, exact {}",
                rep2.sectional_curvature,
                k_exact
            );

            // Unconstrained 3D product Sigma x R with oblique 2-plane in xy, plus flat xz plane.
            let m3 =
                PullbackMetric::from_descriptor(&desc, &sys, weights.view(), &uncon, lam).unwrap();
            let rep3 = m3
                .sectional_curvature(&desc, &sys, &[1.0, 0.3, 0.0], &[-0.4, 1.2, 0.0])
                .unwrap();
            assert!(
                (rep3.sectional_curvature - k_exact).abs() < 1e-13,
                "oblique K mismatch (lam={lam}): got {}, exact {}",
                rep3.sectional_curvature,
                k_exact
            );
            let rep_flat = m3
                .sectional_curvature(&desc, &sys, &[1.0, 0.0, 0.0], &[0.0, 0.0, 1.0])
                .unwrap();
            assert!(
                rep_flat.sectional_curvature.abs() < 1e-14,
                "product xz plane must be flat, got {}",
                rep_flat.sectional_curvature
            );
        }

        // Exact normal curvature & zero Christoffel acceleration at the origin.
        let origin = [[0.0, 0.0, 0.0]];
        let sys0 = single_atom_sys(&origin);
        let lam0 = 0.35;
        let w1 = Array1::ones(3);
        let m0 = PullbackMetric::from_descriptor(&desc, &sys0, w1.view(), &frozen_z, lam0).unwrap();
        let nc = m0.normal_curvature(&desc, &sys0, &[1.0, 0.0, 0.0]).unwrap();
        let expected_kappa = 2.0 * a / (1.0 + lam0);
        assert!((nc.kappa_normal - expected_kappa).abs() < 1e-14);
        assert!((nc.curvature_radius - 1.0 / expected_kappa).abs() < 1e-14);
        assert!(nc.geodesic_acceleration_ratio.abs() < 1e-15);
    }

    /// Test 2: Exact Orthogonality `||J_tilde^T II_tilde(u, v)||_inf < 1e-13`.
    #[test]
    fn second_fundamental_form_is_orthogonal_to_tangent_space() {
        let desc = NonlinearHarmonicDescriptor::new(1.0);
        let pos = [[0.6, -0.5, 0.4]];
        let sys = single_atom_sys(&pos);
        let weights = Array1::from_vec(vec![1.3, 0.7, 2.1, 0.9]);
        let u = [0.8, -0.3, 0.5];
        let v = [-0.2, 1.1, 0.7];

        let constraints_list = [
            PullbackConstraints::unconstrained(3),
            PullbackConstraints {
                frozen_coordinates: vec![false, false, true],
                rigid_group_labels: Vec::new(),
                remove_translation: false,
            },
        ];

        for constraints in &constraints_list {
            for &lam in &[0.25, 1e-6, 0.0] {
                let metric =
                    PullbackMetric::from_descriptor(&desc, &sys, weights.view(), constraints, lam)
                        .unwrap();
                let ii_uv = metric.second_fundamental_form(&desc, &sys, &u, &v).unwrap();
                let ii_vu = metric.second_fundamental_form(&desc, &sys, &v, &u).unwrap();

                let res = metric.tangent_projection_residual(&ii_uv).unwrap();
                let max_res = res.iter().map(|x| x.abs()).fold(0.0_f64, f64::max);
                assert!(
                    max_res < 1e-13,
                    "J_tilde^T II_tilde not zero (lam={lam}, k={}): max_res={max_res:e}",
                    metric.free_dim()
                );

                // Verify norm decomposition and Schwarz symmetry II(u, v) == II(v, u).
                let norm_check = (ii_uv.desc_norm.powi(2) + ii_uv.reg_norm.powi(2)).sqrt();
                assert!((ii_uv.norm - norm_check).abs() < 1e-14);
                for (a, b) in ii_uv.desc.iter().zip(ii_vu.desc.iter()) {
                    assert!((a - b).abs() < 1e-14);
                }
                for (a, b) in ii_uv.reg.iter().zip(ii_vu.reg.iter()) {
                    assert!((a - b).abs() < 1e-14);
                }
            }
        }
    }

    /// Test 3: Exact Koszul Finite-Difference Verification of `Gamma[u, v]`,
    /// geodesic retraction, and parallel-transport metric compatibility.
    #[test]
    fn christoffel_matches_koszul_finite_differences() {
        let desc = NonlinearHarmonicDescriptor::new(1.0);
        let x0 = [0.5, -0.35, 0.6];
        let pos = [x0];
        let sys = single_atom_sys(&pos);
        let weights = Array1::from_vec(vec![1.2, 0.8, 1.7, 0.6]);
        let lam = 0.2;
        let uncon = PullbackConstraints::unconstrained(3);
        let metric =
            PullbackMetric::from_descriptor(&desc, &sys, weights.view(), &uncon, lam).unwrap();

        let u = [0.7, -0.4, 0.25];
        let v = [-0.3, 0.9, 0.5];
        let gamma = metric.levi_civita_christoffel(&desc, &sys, &u, &v).unwrap();
        let gamma_sym = metric.levi_civita_christoffel(&desc, &sys, &v, &u).unwrap();
        for i in 0..3 {
            assert!((gamma[i] - gamma_sym[i]).abs() < 1e-14);
        }

        // Helper: 3x3 metric matrix G_lambda(p) = J(p)^T W J(p) + lam * I.
        let metric_mat = |p: [f64; 3]| -> [[f64; 3]; 3] {
            let p_arr = [p];
            let s = single_atom_sys(&p_arr);
            let m =
                PullbackMetric::from_descriptor(&desc, &s, weights.view(), &uncon, lam).unwrap();
            let mut g = [[0.0_f64; 3]; 3];
            for i in 0..3 {
                for j in 0..3 {
                    g[i][j] = m.gram_lambda()[i * 3 + j];
                }
            }
            g
        };

        let h = 1e-6_f64;
        let shift = |dir: &[f64; 3], step: f64| -> [f64; 3] {
            [
                x0[0] + step * dir[0],
                x0[1] + step * dir[1],
                x0[2] + step * dir[2],
            ]
        };
        let gp_u = metric_mat(shift(&u, h));
        let gm_u = metric_mat(shift(&u, -h));
        let gp_v = metric_mat(shift(&v, h));
        let gm_v = metric_mat(shift(&v, -h));

        let mut rhs = [0.0_f64; 3];
        for c in 0..3 {
            let mut e_c = [0.0_f64; 3];
            e_c[c] = 1.0;
            let gp_c = metric_mat(shift(&e_c, h));
            let gm_c = metric_mat(shift(&e_c, -h));
            let mut dgu_v = 0.0;
            let mut dgv_u = 0.0;
            let mut grad_ugv = 0.0;
            for j in 0..3 {
                dgu_v += ((gp_u[c][j] - gm_u[c][j]) / (2.0 * h)) * v[j];
                dgv_u += ((gp_v[c][j] - gm_v[c][j]) / (2.0 * h)) * u[j];
                for i in 0..3 {
                    grad_ugv += u[i] * ((gp_c[i][j] - gm_c[i][j]) / (2.0 * h)) * v[j];
                }
            }
            rhs[c] = 0.5 * (dgu_v + dgv_u - grad_ugv);
        }
        let gamma_fd = metric.solve_metric_reduced(&rhs).unwrap();
        for i in 0..3 {
            let err = (gamma[i] - gamma_fd[i]).abs();
            assert!(
                err < 1e-7,
                "Koszul FD mismatch at {i}: analytic={}, fd={}, err={err:e}",
                gamma[i],
                gamma_fd[i]
            );
        }

        // Verify geodesic retraction matches x + v_H - 0.5 * Gamma[v_H, v_H].
        let retr = metric.geodesic_retraction(&desc, &sys, &v).unwrap();
        let gamma_vv = metric.levi_civita_christoffel(&desc, &sys, &v, &v).unwrap();
        for i in 0..3 {
            assert!((retr.displacement[i] - (v[i] - 0.5 * gamma_vv[i])).abs() < 1e-14);
            assert!(
                (retr.retracted_positions[0][i] - (x0[i] + retr.displacement[i])).abs() < 1e-14
            );
        }

        // Verify parallel transport metric compatibility: d/dt|_{t=0} <P_{tv}(u), P_{tv}(w)>_{G(x+tv)} == 0.
        let w = [0.4, 0.2, -0.8];
        let t = 1e-6_f64;
        let tv = [t * v[0], t * v[1], t * v[2]];
        let mtv = [-tv[0], -tv[1], -tv[2]];
        let u_plus = metric.parallel_transport(&desc, &sys, &tv, &u).unwrap();
        let w_plus = metric.parallel_transport(&desc, &sys, &tv, &w).unwrap();
        let u_minus = metric.parallel_transport(&desc, &sys, &mtv, &u).unwrap();
        let w_minus = metric.parallel_transport(&desc, &sys, &mtv, &w).unwrap();

        let p_plus = [shift(&v, t)];
        let p_minus = [shift(&v, -t)];
        let m_plus = PullbackMetric::from_descriptor(
            &desc,
            &single_atom_sys(&p_plus),
            weights.view(),
            &uncon,
            lam,
        )
        .unwrap();
        let m_minus = PullbackMetric::from_descriptor(
            &desc,
            &single_atom_sys(&p_minus),
            weights.view(),
            &uncon,
            lam,
        )
        .unwrap();
        let ip_plus = m_plus.metric_inner(&u_plus, &w_plus).unwrap();
        let ip_minus = m_minus.metric_inner(&u_minus, &w_minus).unwrap();
        let deriv = (ip_plus - ip_minus) / (2.0 * t);
        assert!(
            deriv.abs() < 1e-7,
            "parallel transport violated metric compatibility: deriv={deriv:e}"
        );
    }

    /// Test 4: Exact Finite-Difference Riemann Curvature Tensor Test.
    ///
    /// Verifies Gauss-equation \(R(u, v, v, u)\) against central-FD Christoffel derivatives
    /// \(R^l{}_{ijk} = \partial_j \Gamma^l_{ik} - \partial_k \Gamma^l_{ij} + \Gamma^l_{jm}\Gamma^m_{ik} - \Gamma^l_{km}\Gamma^m_{ij}\),
    /// plus 2-plane basis invariance of \(K(u, v)\).
    #[test]
    fn gauss_riemann_curvature_matches_christoffel_fd() {
        let desc = NonlinearHarmonicDescriptor::new(1.0);
        let x0 = [0.45, -0.3, 0.55];
        let pos = [x0];
        let sys = single_atom_sys(&pos);
        let weights = Array1::from_vec(vec![1.4, 0.9, 1.1, 0.7]);
        let lam = 0.25;
        let uncon = PullbackConstraints::unconstrained(3);
        let metric =
            PullbackMetric::from_descriptor(&desc, &sys, weights.view(), &uncon, lam).unwrap();

        let gamma_tensor_at = |p: [f64; 3]| -> [[[f64; 3]; 3]; 3] {
            let p_arr = [p];
            let s = single_atom_sys(&p_arr);
            let m =
                PullbackMetric::from_descriptor(&desc, &s, weights.view(), &uncon, lam).unwrap();
            let mut gam = [[[0.0_f64; 3]; 3]; 3];
            for i in 0..3 {
                let mut ei = [0.0_f64; 3];
                ei[i] = 1.0;
                for j in 0..3 {
                    let mut ej = [0.0_f64; 3];
                    ej[j] = 1.0;
                    let g_ij = m.levi_civita_christoffel(&desc, &s, &ei, &ej).unwrap();
                    for l in 0..3 {
                        gam[l][i][j] = g_ij[l];
                    }
                }
            }
            gam
        };

        let gam0 = gamma_tensor_at(x0);
        let h = 1e-6_f64;
        let mut dgam = [[[[0.0_f64; 3]; 3]; 3]; 3];
        for dir in 0..3 {
            let mut pp = x0;
            let mut pm = x0;
            pp[dir] += h;
            pm[dir] -= h;
            let gp = gamma_tensor_at(pp);
            let gm = gamma_tensor_at(pm);
            for l in 0..3 {
                for i in 0..3 {
                    for j in 0..3 {
                        dgam[dir][l][i][j] = (gp[l][i][j] - gm[l][i][j]) / (2.0 * h);
                    }
                }
            }
        }

        // R^l_{ijk} = d_j Gamma^l_{ik} - d_k Gamma^l_{ij} + Gamma^l_{jm} Gamma^m_{ik} - Gamma^l_{km} Gamma^m_{ij}
        let mut r_up = [[[[0.0_f64; 3]; 3]; 3]; 3];
        for l in 0..3 {
            for i in 0..3 {
                for j in 0..3 {
                    for k in 0..3 {
                        let mut val = dgam[j][l][i][k] - dgam[k][l][i][j];
                        for m in 0..3 {
                            val += gam0[l][j][m] * gam0[m][i][k] - gam0[l][k][m] * gam0[m][i][j];
                        }
                        r_up[l][i][j][k] = val;
                    }
                }
            }
        }

        let u = [0.6, -0.5, 0.3];
        let v = [-0.2, 0.8, 0.7];
        let g = metric.gram_lambda();
        let mut r_fd = 0.0;
        for a in 0..3 {
            for l in 0..3 {
                let g_al = g[a * 3 + l];
                for i in 0..3 {
                    for j in 0..3 {
                        for k in 0..3 {
                            r_fd += g_al * u[a] * r_up[l][i][j][k] * v[i] * u[j] * v[k];
                        }
                    }
                }
            }
        }

        let rep = metric.sectional_curvature(&desc, &sys, &u, &v).unwrap();
        assert!(
            (rep.riemann_uvvu - r_fd).abs() < 1e-6,
            "Gauss R(u,v,v,u) mismatch vs FD Christoffel Riemann: gauss={}, fd={}",
            rep.riemann_uvvu,
            r_fd
        );
        assert!((rep.sectional_curvature - r_fd / rep.area_sq).abs() < 1e-6);

        // Verify 2-plane basis invariance of sectional curvature K(u, v).
        let u2 = [u[0] + 0.7 * v[0], u[1] + 0.7 * v[1], u[2] + 0.7 * v[2]];
        let v2 = [
            -0.3 * u[0] + 1.4 * v[0],
            -0.3 * u[1] + 1.4 * v[1],
            -0.3 * u[2] + 1.4 * v[2],
        ];
        let rep2 = metric.sectional_curvature(&desc, &sys, &u2, &v2).unwrap();
        assert!(
            (rep2.sectional_curvature - rep.sectional_curvature).abs() < 1e-13,
            "sectional curvature not basis-invariant: {} vs {}",
            rep.sectional_curvature,
            rep2.sectional_curvature
        );

        // Degenerate collinear vectors (including non-power-of-two multiples) must fail cleanly.
        assert!(metric.sectional_curvature(&desc, &sys, &u, &u).is_err());
        let u_scaled: Vec<f64> = u.iter().map(|&x| 2.5 * x).collect();
        assert!(
            metric
                .sectional_curvature(&desc, &sys, &u, &u_scaled)
                .is_err()
        );
    }

    /// The anisotropy of the metric amplifies the rounding of the inputs. Collinear
    /// pairs are rejected however soft the metric is along them, and a pair in the same
    /// plane that encloses a real angle keeps its curvature.
    #[test]
    fn collinear_tangents_are_rejected_on_ill_conditioned_metrics() {
        let desc = NonlinearHarmonicDescriptor::new(1.0);
        let pos = [[0.45, -0.3, 0.55]];
        let sys = single_atom_sys(&pos);
        let free = PullbackConstraints::unconstrained(3);
        // One weighted row leaves a plane of directions that only the damping measures.
        let weights = Array1::from_vec(vec![1.0, 1e-30, 1e-30, 1e-30]);
        let angle = 1e-3;
        for damping in [0.25, 1e-6, 1e-12] {
            let metric =
                PullbackMetric::from_descriptor(&desc, &sys, weights.view(), &free, damping)
                    .unwrap();
            let stiff = metric.jacobian.row(0).to_vec();
            let stiff_sq = dot2(&stiff, &stiff);
            // R(u, v, v, u) cancels to angle^2 of its terms, and each term comes from a
            // solve with G_lambda. Nothing is left to compare once this passes one.
            let condition = 1.0 + stiff_sq / damping;
            let spread = 256.0 * unit_roundoff() * (1.0 / angle + condition) / angle;
            for n in 1..=64 {
                let t = f64::from(n);
                let mut u = [(1.3 * t).sin(), (2.1 * t).cos(), (0.7 * t).sin()];
                for _ in 0..2 {
                    let along = dot2(&u, &stiff) / stiff_sq;
                    for (ui, gi) in u.iter_mut().zip(&stiff) {
                        *ui -= along * gi;
                    }
                }
                for factor in [0.3, -1.7, 2.5] {
                    let v = u.map(|x| factor * x);
                    let got = metric.sectional_curvature(&desc, &sys, &u, &v);
                    assert!(
                        matches!(got, Err(DescError::InvalidGeometry(_))),
                        "damping {damping}, pair {n}, factor {factor}: {got:?}"
                    );
                }

                let across = [
                    stiff[1] * u[2] - stiff[2] * u[1],
                    stiff[2] * u[0] - stiff[0] * u[2],
                    stiff[0] * u[1] - stiff[1] * u[0],
                ];
                let near = [0, 1, 2].map(|i| u[i] + angle * across[i]);
                let wide = metric
                    .sectional_curvature(&desc, &sys, &u, &across)
                    .unwrap()
                    .sectional_curvature;
                let narrow = metric
                    .sectional_curvature(&desc, &sys, &u, &near)
                    .unwrap()
                    .sectional_curvature;
                assert!(
                    spread > 1.0 || (narrow - wide).abs() <= spread * wide.abs(),
                    "damping {damping}, pair {n}: {narrow} vs {wide}, allowed {spread:e}"
                );
            }
        }
    }

    /// Test 5: Exact Riemannian Hessian Symmetry & Covariant Derivative Verification.
    #[test]
    fn riemannian_hvp_symmetry_and_covariant_derivative() {
        let desc = NonlinearHarmonicDescriptor::new(1.0);
        let x0 = [0.5, -0.4, 0.35];
        let pos = [x0];
        let sys = single_atom_sys(&pos);
        let weights = Array1::from_vec(vec![1.5, 0.7, 1.2, 1.0]);
        let lam = 0.15;

        // Smooth non-quadratic scalar PES:
        // E(x, y, z) = y^2 sin(x) + 0.5 x exp(0.3 z) + 0.25 x^2 + 0.5 y^2 + 0.75 z^2
        let grad_e = |p: [f64; 3]| -> [f64; 3] {
            let [x, y, z] = p;
            let ez = (0.3 * z).exp();
            [
                y * y * x.cos() + 0.5 * ez + 0.5 * x,
                2.0 * y * x.sin() + y,
                0.15 * x * ez + 1.5 * z,
            ]
        };
        let hess_e_vec = |p: [f64; 3], vec: &[f64]| -> [f64; 3] {
            let [x, y, z] = p;
            let ez = (0.3 * z).exp();
            let h = [
                [-y * y * x.sin() + 0.5, 2.0 * y * x.cos(), 0.15 * ez],
                [2.0 * y * x.cos(), 2.0 * x.sin() + 1.0, 0.0],
                [0.15 * ez, 0.0, 0.045 * x * ez + 1.5],
            ];
            let mut out = [0.0_f64; 3];
            for i in 0..3 {
                for j in 0..3 {
                    out[i] += h[i][j] * vec[j];
                }
            }
            out
        };

        let u = [0.7, -0.5, 0.4];
        let v = [-0.3, 0.8, 0.6];
        let g0 = grad_e(x0);

        let constraint_cases = [
            PullbackConstraints::unconstrained(3),
            PullbackConstraints {
                frozen_coordinates: vec![false, false, true],
                rigid_group_labels: Vec::new(),
                remove_translation: false,
            },
        ];

        for constraints in &constraint_cases {
            let metric =
                PullbackMetric::from_descriptor(&desc, &sys, weights.view(), constraints, lam)
                    .unwrap();
            let u_h = metric.project_horizontal(&u).unwrap();
            let v_h = metric.project_horizontal(&v).unwrap();
            let hu = hess_e_vec(x0, &u_h);
            let hv = hess_e_vec(x0, &v_h);

            let r_hu = metric.riemannian_hvp(&desc, &sys, &g0, &u, &hu).unwrap();
            let r_hv = metric.riemannian_hvp(&desc, &sys, &g0, &v, &hv).unwrap();

            // Self-adjointness: <u, Hess_G E[v]>_G == <v, Hess_G E[u]>_G.
            let lhs = metric.metric_inner(&u, &r_hv).unwrap();
            let rhs = metric.metric_inner(&v, &r_hu).unwrap();
            assert!(
                (lhs - rhs).abs() < 1e-13,
                "Riemannian HVP not symmetric (k={}): lhs={lhs}, rhs={rhs}",
                metric.free_dim()
            );

            // Covariant derivative identity: Hess_G E[v_H] == D_{v_H} g_R + Gamma[v_H, g_R].
            let g_r = metric.riemannian_gradient(&g0).unwrap();
            let h = 1e-6_f64;
            let xp = [x0[0] + h * v_h[0], x0[1] + h * v_h[1], x0[2] + h * v_h[2]];
            let xm = [x0[0] - h * v_h[0], x0[1] - h * v_h[1], x0[2] - h * v_h[2]];
            let pp = [xp];
            let pm = [xm];
            let mp = PullbackMetric::from_descriptor(
                &desc,
                &single_atom_sys(&pp),
                weights.view(),
                constraints,
                lam,
            )
            .unwrap();
            let mm = PullbackMetric::from_descriptor(
                &desc,
                &single_atom_sys(&pm),
                weights.view(),
                constraints,
                lam,
            )
            .unwrap();
            let gr_p = mp.riemannian_gradient(&grad_e(xp)).unwrap();
            let gr_m = mm.riemannian_gradient(&grad_e(xm)).unwrap();
            let gamma_v_gr = metric
                .levi_civita_christoffel(&desc, &sys, &v_h, &g_r)
                .unwrap();

            for i in 0..3 {
                let cov_fd = (gr_p[i] - gr_m[i]) / (2.0 * h) + gamma_v_gr[i];
                let err = (r_hv[i] - cov_fd).abs();
                assert!(
                    err < 1e-7,
                    "Riemannian HVP vs covariant FD mismatch at {i} (k={}): got={}, fd={}, err={err:e}",
                    metric.free_dim(),
                    r_hv[i],
                    cov_fd
                );
            }
        }
    }

    /// Test 6: Scale Invariance & Zero-Damping OAS Test (plus `from_jacobian` & `OzakiCertified`).
    #[test]
    fn oas_zero_damping_scale_invariance_and_spd() {
        let alpha = 250.0_f64;
        let d1 = NonlinearHarmonicDescriptor::new(1.0);
        let d_scaled = NonlinearHarmonicDescriptor::new(alpha);
        let pos = [[0.55, -0.45, 0.3]];
        let sys = single_atom_sys(&pos);
        let w1 = Array1::from_vec(vec![1.2, 0.8, 1.5, 0.9]);
        let w_comp = w1.mapv(|w| w / (alpha * alpha));
        let uncon = PullbackConstraints::unconstrained(3);

        let m1 = PullbackMetric::from_descriptor(&d1, &sys, w1.view(), &uncon, 0.0).unwrap();
        let m2 = PullbackMetric::from_descriptor(&d_scaled, &sys, w1.view(), &uncon, 0.0).unwrap();
        let m3 =
            PullbackMetric::from_descriptor(&d_scaled, &sys, w_comp.view(), &uncon, 0.0).unwrap();

        // Also verify OzakiCertified Gram path and from_jacobian constructor agree to < 1e-13.
        let m1_ozaki = PullbackMetric::from_descriptor_with_precision(
            &d1,
            &sys,
            w1.view(),
            &uncon,
            0.0,
            GramPrecision::OzakiCertified,
        )
        .unwrap();
        assert!(m1_ozaki.gram_abs_bound().is_some());
        assert!((m1.eff_damping() - m1_ozaki.eff_damping()).abs() < 1e-13);

        let m1_from_jac =
            PullbackMetric::from_jacobian(m1.jacobian(), w1.view(), None, &uncon, 0.0).unwrap();
        assert!(m1_from_jac.values().is_none());
        assert!((m1.eff_damping() - m1_from_jac.eff_damping()).abs() < 1e-15);

        let rho1 = m1
            .oas_rho()
            .expect("OAS must populate oas_rho when damping == 0.0");
        let rho2 = m2.oas_rho().expect("OAS must populate oas_rho");
        let rho3 = m3.oas_rho().expect("OAS must populate oas_rho");
        assert!(m1.eff_damping().is_finite() && m1.eff_damping() > 0.0);
        assert!((rho1 - rho2).abs() < 1e-13);
        assert!((rho1 - rho3).abs() < 1e-13);
        assert!(
            ((m2.eff_damping() / m1.eff_damping()) - alpha * alpha).abs() / (alpha * alpha) < 1e-12
        );
        assert!((m3.eff_damping() - m1.eff_damping()).abs() < 1e-12 * m1.eff_damping());

        let u = [0.6, -0.4, 0.25];
        let v = [-0.2, 0.7, 0.5];
        let w = [0.3, 0.5, -0.6];

        // Under uniform descriptor rescaling Phi -> alpha * Phi (c = alpha):
        // Gamma, retraction, parallel transport, and acceleration_ratio are strictly invariant;
        // kappa_normal scales as 1/alpha and sectional_curvature scales as 1/alpha^2.
        let g1 = m1.levi_civita_christoffel(&d1, &sys, &u, &v).unwrap();
        let g2 = m2.levi_civita_christoffel(&d_scaled, &sys, &u, &v).unwrap();
        let g3 = m3.levi_civita_christoffel(&d_scaled, &sys, &u, &v).unwrap();
        for i in 0..3 {
            assert!((g1[i] - g2[i]).abs() < 1e-12);
            assert!((g1[i] - g3[i]).abs() < 1e-12);
        }

        let r1 = m1.geodesic_retraction(&d1, &sys, &v).unwrap();
        let r2 = m2.geodesic_retraction(&d_scaled, &sys, &v).unwrap();
        for i in 0..3 {
            assert!((r1.displacement[i] - r2.displacement[i]).abs() < 1e-12);
        }
        assert!((r1.acceleration_ratio - r2.acceleration_ratio).abs() < 1e-12);

        let pt1 = m1.parallel_transport(&d1, &sys, &v, &w).unwrap();
        let pt2 = m2.parallel_transport(&d_scaled, &sys, &v, &w).unwrap();
        for i in 0..3 {
            assert!((pt1[i] - pt2[i]).abs() < 1e-12);
        }

        let nc1 = m1.normal_curvature(&d1, &sys, &v).unwrap();
        let nc2 = m2.normal_curvature(&d_scaled, &sys, &v).unwrap();
        let nc3 = m3.normal_curvature(&d_scaled, &sys, &v).unwrap();
        assert!(((nc2.kappa_normal * alpha) - nc1.kappa_normal).abs() < 1e-12);
        assert!((nc3.kappa_normal - nc1.kappa_normal).abs() < 1e-12);

        let sc1 = m1.sectional_curvature(&d1, &sys, &u, &v).unwrap();
        let sc2 = m2.sectional_curvature(&d_scaled, &sys, &u, &v).unwrap();
        let sc3 = m3.sectional_curvature(&d_scaled, &sys, &u, &v).unwrap();
        assert!(
            ((sc2.sectional_curvature * alpha * alpha) - sc1.sectional_curvature).abs()
                < 1e-11 * sc1.sectional_curvature.abs().max(1.0)
        );
        assert!(
            (sc3.sectional_curvature - sc1.sectional_curvature).abs()
                < 1e-12 * sc1.sectional_curvature.abs().max(1.0)
        );
    }

    /// Test 7: Curvature-Adaptive Geodesic Trust-Region Retraction.
    #[test]
    fn curvature_adaptive_geodesic_retraction_bounds_fold_and_acceleration() {
        let desc = NonlinearHarmonicDescriptor::new(1.0);
        let pos = [[0.55, -0.35, 0.45]];
        let sys = single_atom_sys(&pos);
        let weights = Array1::from_vec(vec![1.3, 0.9, 1.6, 0.8]);
        let uncon = PullbackConstraints::unconstrained(3);
        let metric =
            PullbackMetric::from_descriptor(&desc, &sys, weights.view(), &uncon, 0.15).unwrap();

        // 1. Small velocity: strictly inside both curvature and acceleration bounds (unclipped).
        let v_small = [0.02, -0.015, 0.01];
        let adap_small = metric
            .curvature_adaptive_geodesic_retraction(&desc, &sys, &v_small)
            .unwrap();
        let plain_small = metric.geodesic_retraction(&desc, &sys, &v_small).unwrap();
        assert_eq!(adap_small.step_scale, 1.0);
        assert!(!adap_small.clipped_by_curvature);
        for i in 0..3 {
            assert!(
                (adap_small.retraction.displacement[i] - plain_small.displacement[i]).abs() < 1e-15
            );
        }

        // 2. Large velocity: clipped parameter-free to satisfy kappa_N * ||t v||_G <= 1 and eta_eff <= 2.
        let v_large = [25.0, -18.0, 14.0];
        let adap_large = metric
            .curvature_adaptive_geodesic_retraction(&desc, &sys, &v_large)
            .unwrap();
        assert!(adap_large.clipped_by_curvature);
        assert!(adap_large.step_scale > 0.0 && adap_large.step_scale < 1.0);
        assert!(
            adap_large.kappa_normal * adap_large.retraction.velocity_metric_norm <= 1.0 + 1e-12,
            "normal deflection exceeded 1 rad: {}",
            adap_large.kappa_normal * adap_large.retraction.velocity_metric_norm
        );
        assert!(
            adap_large.retraction.acceleration_ratio <= 2.0 + 1e-12,
            "effective acceleration ratio exceeded 2: {}",
            adap_large.retraction.acceleration_ratio
        );

        // Must match plain geodesic_retraction(t_eff * v) with zero extra D^2 Phi calls.
        let v_scaled: Vec<f64> = v_large.iter().map(|&x| adap_large.step_scale * x).collect();
        let plain_scaled = metric.geodesic_retraction(&desc, &sys, &v_scaled).unwrap();
        for i in 0..3 {
            assert!(
                (adap_large.retraction.displacement[i] - plain_scaled.displacement[i]).abs()
                    < 1e-13
            );
        }

        // 3. Zero velocity and k == 0 edge cases.
        let adap_zero = metric
            .curvature_adaptive_geodesic_retraction(&desc, &sys, &[0.0, 0.0, 0.0])
            .unwrap();
        assert_eq!(adap_zero.step_scale, 1.0);
        assert!(!adap_zero.clipped_by_curvature);
        assert!(adap_zero.curvature_radius.is_infinite());

        let all_frozen = PullbackConstraints {
            frozen_coordinates: vec![true, true, true],
            rigid_group_labels: Vec::new(),
            remove_translation: false,
        };
        let m0 = PullbackMetric::from_descriptor(&desc, &sys, weights.view(), &all_frozen, 0.15)
            .unwrap();
        let adap_k0 = m0
            .curvature_adaptive_geodesic_retraction(&desc, &sys, &v_large)
            .unwrap();
        assert_eq!(adap_k0.step_scale, 1.0);
        assert!(!adap_k0.clipped_by_curvature);
        assert_eq!(adap_k0.retraction.displacement, vec![0.0; 3]);
    }

    /// Test 8: Exact G_lambda-Orthonormal Basis, Ricci Curvature, and Gauss Scalar Curvature.
    #[test]
    fn orthonormal_basis_ricci_and_scalar_curvature_exact_gauss_identities() {
        // 1. Paraboloid exact analytical Ricci and scalar curvature (k = 2 and k = 3).
        let a = 0.85_f64;
        let desc = ParaboloidDescriptor::new(a, 1.0);
        let pos = [[0.7, -0.4, 0.25]];
        let sys = single_atom_sys(&pos);
        let r2 = pos[0][0] * pos[0][0] + pos[0][1] * pos[0][1];
        let w_xy = 2.5;
        let w_z = 1.7;
        let lam = 0.42;
        let weights = Array1::from_vec(vec![w_xy, w_xy, w_z]);
        let denom = w_xy + lam + 4.0 * w_z * a * a * r2;
        let k_exact = (4.0 * w_z * a * a) / (denom * denom);

        let frozen_z = PullbackConstraints {
            frozen_coordinates: vec![false, false, true],
            rigid_group_labels: Vec::new(),
            remove_translation: false,
        };
        let m2 =
            PullbackMetric::from_descriptor(&desc, &sys, weights.view(), &frozen_z, lam).unwrap();
        let basis2 = m2.metric_orthonormal_basis().unwrap();
        assert_eq!(basis2.len(), 2);
        for p in 0..2 {
            for q in 0..2 {
                let target = if p == q { 1.0 } else { 0.0 };
                let ip = m2.metric_inner(&basis2[p], &basis2[q]).unwrap();
                assert!((ip - target).abs() < 1e-13);
            }
        }
        let sc2 = m2.scalar_curvature(&desc, &sys).unwrap();
        assert_eq!(sc2.free_dim, 2);
        assert!((sc2.scalar_curvature - 2.0 * k_exact).abs() < 1e-13);
        assert!((sc2.mean_sectional_curvature - k_exact).abs() < 1e-13);
        let ric2 = m2.ricci_curvature(&desc, &sys, &[0.8, -0.5, 0.0]).unwrap();
        assert!((ric2.normalized_ricci - k_exact).abs() < 1e-13);
        assert!((ric2.mean_curvature_norm - sc2.mean_curvature_norm).abs() < 1e-13);

        // Product 3-manifold Sigma x R: S = 2 K_exact, ric(x-y) = K_exact, ric(z) = 0.
        let uncon = PullbackConstraints::unconstrained(3);
        let m3 = PullbackMetric::from_descriptor(&desc, &sys, weights.view(), &uncon, lam).unwrap();
        let sc3 = m3.scalar_curvature(&desc, &sys).unwrap();
        assert_eq!(sc3.free_dim, 3);
        assert!((sc3.scalar_curvature - 2.0 * k_exact).abs() < 1e-13);
        assert!((sc3.mean_sectional_curvature - k_exact / 3.0).abs() < 1e-13);
        let ric_xy = m3.ricci_curvature(&desc, &sys, &[1.0, 0.4, 0.0]).unwrap();
        let ric_z = m3.ricci_curvature(&desc, &sys, &[0.0, 0.0, 1.0]).unwrap();
        assert!((ric_xy.normalized_ricci - k_exact).abs() < 1e-13);
        assert!(ric_z.normalized_ricci.abs() < 1e-14);

        // 2. General nonlinear 3-manifold: verify sum_a Ric(e_a, e_a) == S(x) == ||H||^2 - ||II||_F^2.
        let nl_desc = NonlinearHarmonicDescriptor::new(1.0);
        let nl_pos = [[0.5, -0.4, 0.35]];
        let nl_sys = single_atom_sys(&nl_pos);
        let nl_w = Array1::from_vec(vec![1.3, 0.8, 1.7, 0.9]);
        let m_nl =
            PullbackMetric::from_descriptor(&nl_desc, &nl_sys, nl_w.view(), &uncon, 0.2).unwrap();
        let basis_nl = m_nl.metric_orthonormal_basis().unwrap();
        assert_eq!(basis_nl.len(), 3);
        for p in 0..3 {
            for q in 0..3 {
                let target = if p == q { 1.0 } else { 0.0 };
                let ip = m_nl.metric_inner(&basis_nl[p], &basis_nl[q]).unwrap();
                assert!((ip - target).abs() < 1e-13);
            }
        }
        let sc_nl = m_nl.scalar_curvature(&nl_desc, &nl_sys).unwrap();
        let mut ric_trace = 0.0;
        for e_a in &basis_nl {
            let r_a = m_nl.ricci_curvature(&nl_desc, &nl_sys, e_a).unwrap();
            ric_trace += r_a.ricci_uu;
            assert!((r_a.mean_curvature_norm - sc_nl.mean_curvature_norm).abs() < 1e-13);
        }
        assert!(
            (ric_trace - sc_nl.scalar_curvature).abs()
                < 1e-13 * (1.0 + sc_nl.scalar_curvature.abs())
        );
        let gauss_diff = sc_nl.mean_curvature_norm.powi(2) - sc_nl.frobenius_ii_sq;
        assert!(
            (gauss_diff - sc_nl.scalar_curvature).abs() < 1e-12 * (1.0 + sc_nl.frobenius_ii_sq)
        );

        // 3. k == 1 and k == 0 edge cases must cleanly yield zero intrinsic curvature.
        let k1_c = PullbackConstraints {
            frozen_coordinates: vec![false, true, true],
            rigid_group_labels: Vec::new(),
            remove_translation: false,
        };
        let m1 =
            PullbackMetric::from_descriptor(&nl_desc, &nl_sys, nl_w.view(), &k1_c, 0.2).unwrap();
        let sc1 = m1.scalar_curvature(&nl_desc, &nl_sys).unwrap();
        assert_eq!(sc1.free_dim, 1);
        assert_eq!(sc1.scalar_curvature, 0.0);
        assert_eq!(sc1.mean_sectional_curvature, 0.0);
        assert!(sc1.mean_curvature_norm >= 0.0 && sc1.frobenius_ii_sq >= 0.0);
        let ric1 = m1
            .ricci_curvature(&nl_desc, &nl_sys, &[1.0, 0.0, 0.0])
            .unwrap();
        assert_eq!(ric1.ricci_uu, 0.0);
        assert_eq!(ric1.normalized_ricci, 0.0);

        let k0_c = PullbackConstraints {
            frozen_coordinates: vec![true, true, true],
            rigid_group_labels: Vec::new(),
            remove_translation: false,
        };
        let m0 =
            PullbackMetric::from_descriptor(&nl_desc, &nl_sys, nl_w.view(), &k0_c, 0.2).unwrap();
        let sc0 = m0.scalar_curvature(&nl_desc, &nl_sys).unwrap();
        assert_eq!(sc0.free_dim, 0);
        assert_eq!(sc0.scalar_curvature, 0.0);
        assert_eq!(sc0.mean_sectional_curvature, 0.0);
        let ric0 = m0
            .ricci_curvature(&nl_desc, &nl_sys, &[1.0, 0.0, 0.0])
            .unwrap();
        assert_eq!(ric0.ricci_uu, 0.0);
        assert_eq!(ric0.normalized_ricci, 0.0);
    }

    /// Test 9: Matrix-Free Steihaug-Toint Riemannian Truncated-Newton-CG.
    #[test]
    fn riemannian_newton_cg_convergence_and_negative_curvature_detection() {
        // 1. Quadratic/superlinear Newton convergence to strict minimum on curved NonlinearHarmonic chart.
        let desc = NonlinearHarmonicDescriptor::new(1.0);
        let weights = Array1::from_vec(vec![1.2, 0.8, 1.5, 0.9]);
        let uncon = PullbackConstraints::unconstrained(3);
        let x_star = [0.25_f64, -0.2, 0.15];
        let a_diag = [3.0_f64, 5.0, 4.0];

        let grad_e = |p: [f64; 3]| -> [f64; 3] {
            let mut g = [0.0; 3];
            for i in 0..3 {
                let d = p[i] - x_star[i];
                g[i] = a_diag[i] * d + 0.4 * d * d * d;
            }
            g
        };
        let hvp_e = |p: [f64; 3], vec: &[f64]| -> Result<Vec<f64>, DescError> {
            let mut out = vec![0.0; 3];
            for i in 0..3 {
                let d = p[i] - x_star[i];
                out[i] = (a_diag[i] + 1.2 * d * d) * vec[i];
            }
            Ok(out)
        };

        let mut x = [0.40_f64, -0.08, 0.29];
        let mut final_gnorm = f64::INFINITY;
        for _step in 0..20 {
            let pos = [x];
            let sys = single_atom_sys(&pos);
            let metric =
                PullbackMetric::from_descriptor(&desc, &sys, weights.view(), &uncon, 0.2).unwrap();
            let g = grad_e(x);
            let res = metric
                .riemannian_newton_cg(&desc, &sys, &g, |p| hvp_e(x, p))
                .unwrap();
            assert!(!res.hit_negative_curvature);
            assert!(res.negative_curvature_direction.is_none());
            final_gnorm = res.grad_metric_norm;
            if final_gnorm < 1e-12 {
                break;
            }
            assert!(res.model_reduction > 0.0);
            let retr = metric
                .curvature_adaptive_geodesic_retraction(&desc, &sys, &res.direction)
                .unwrap();
            x = retr.retraction.retracted_positions[0];
        }
        assert!(
            final_gnorm < 1e-12,
            "Riemannian Newton-CG failed to converge: final_gnorm={final_gnorm:e}"
        );
        for i in 0..3 {
            assert!((x[i] - x_star[i]).abs() < 1e-11);
        }

        // 2. Iter-0 negative curvature detection: returns -g_R and exposes negative-curvature direction.
        let p_desc = ParaboloidDescriptor::new(0.1, 1.0);
        let p_weights = Array1::ones(3);
        let frozen_z = PullbackConstraints {
            frozen_coordinates: vec![false, false, true],
            rigid_group_labels: Vec::new(),
            remove_translation: false,
        };
        let p_neg = [[0.2_f64, -0.15, 0.0]];
        let sys_neg = single_atom_sys(&p_neg);
        let m_neg =
            PullbackMetric::from_descriptor(&p_desc, &sys_neg, p_weights.view(), &frozen_z, 0.25)
                .unwrap();
        let g_neg = [-2.0 * p_neg[0][0], -3.0 * p_neg[0][1], 0.0];
        let res_neg0 = m_neg
            .riemannian_newton_cg(&p_desc, &sys_neg, &g_neg, |p| {
                Ok(vec![-2.0 * p[0], -3.0 * p[1], 0.0])
            })
            .unwrap();
        assert!(res_neg0.hit_negative_curvature);
        assert_eq!(res_neg0.iterations, 1);
        let nc_dir0 = res_neg0
            .negative_curvature_direction
            .as_ref()
            .expect("must expose negative-curvature direction");
        for i in 0..3 {
            assert!((res_neg0.direction[i] + res_neg0.riemannian_grad[i]).abs() < 1e-14);
            assert!((nc_dir0[i] + res_neg0.riemannian_grad[i]).abs() < 1e-14);
        }
        let hp0 = m_neg
            .riemannian_hvp(
                &p_desc,
                &sys_neg,
                &g_neg,
                nc_dir0,
                &[-2.0 * nc_dir0[0], -3.0 * nc_dir0[1], 0.0],
            )
            .unwrap();
        assert!(m_neg.metric_inner(nc_dir0, &hp0).unwrap() < 0.0);

        // 3. Iter-1 negative curvature detection on an indefinite saddle:
        //    iter 0 has strictly positive curvature and takes a descent step,
        //    iter 1 detects negative curvature and exposes the escape direction.
        let p_sad = [[0.05_f64, -0.375, 0.0]];
        let sys_sad = single_atom_sys(&p_sad);
        let m_sad =
            PullbackMetric::from_descriptor(&p_desc, &sys_sad, p_weights.view(), &frozen_z, 0.25)
                .unwrap();
        let g_sad = [20.0 * p_sad[0][0], -4.0 * p_sad[0][1], 0.0];
        let res_sad = m_sad
            .riemannian_newton_cg(&p_desc, &sys_sad, &g_sad, |p| {
                Ok(vec![20.0 * p[0], -4.0 * p[1], 0.0])
            })
            .unwrap();
        assert!(res_sad.hit_negative_curvature);
        assert_eq!(res_sad.iterations, 2);
        assert!(res_sad.model_reduction > 0.0);
        assert!(
            m_sad
                .metric_inner(&res_sad.riemannian_grad, &res_sad.direction)
                .unwrap()
                < 0.0
        );
        let nc_dir1 = res_sad
            .negative_curvature_direction
            .as_ref()
            .expect("must expose iter-1 negative-curvature direction");
        let hp1 = m_sad
            .riemannian_hvp(
                &p_desc,
                &sys_sad,
                &g_sad,
                nc_dir1,
                &[20.0 * nc_dir1[0], -4.0 * nc_dir1[1], 0.0],
            )
            .unwrap();
        assert!(m_sad.metric_inner(nc_dir1, &hp1).unwrap() < 0.0);
        assert!(
            m_sad
                .metric_inner(&res_sad.riemannian_grad, nc_dir1)
                .unwrap()
                < 0.0
        );
    }

    /// Free-cell OAS uses `min(active rows, N(N-1)/2)` when no atom is frozen.
    /// A pair descriptor is unchanged, a periodic cell keeps the row count, and
    /// the stored metric is the unit-trace convex combination at the new rho.
    #[test]
    fn free_cell_oas_sample_count_matches_the_pair_list() {
        use crate::analysis::assemble_raw_weighted_gram;
        use crate::pair::{InverseDistanceConfig, InverseDistanceDescriptor};
        use crate::soap::{SoapConfig, SoapDescriptor};

        let pos = [
            [0.00, 0.00, 0.00],
            [1.10, 0.15, -0.05],
            [-0.40, 1.25, 0.20],
            [0.30, -0.55, 1.40],
            [1.70, 0.90, 0.80],
            [-0.80, -0.70, 0.95],
        ];
        let species = [1u32; 6];
        let pairs = 6 * 5 / 2;
        assert!(!CellSpec::Free.is_periodic());
        assert!(
            !CellSpec::Orthorhombic {
                lengths: [30.0, 30.0, 30.0],
                periodic: [false, false, false],
            }
            .is_periodic()
        );
        assert!(
            CellSpec::Orthorhombic {
                lengths: [30.0, 30.0, 30.0],
                periodic: [true, false, false],
            }
            .is_periodic()
        );

        let soap = SoapDescriptor::new(SoapConfig {
            cutoff: 5.0,
            max_radial: 3,
            max_angular: 2,
            gaussian_width: 0.4,
            species_vocab: vec![1],
            aggregation: Aggregation::PerAtom,
            ..Default::default()
        })
        .unwrap();
        let pairs_desc = InverseDistanceDescriptor::new(InverseDistanceConfig::default());

        let free = SystemView::new(&pos, Some(&species), CellSpec::Free, None).unwrap();
        let open_box = SystemView::new(
            &pos,
            Some(&species),
            CellSpec::Orthorhombic {
                lengths: [30.0, 30.0, 30.0],
                periodic: [false, false, false],
            },
            None,
        )
        .unwrap();
        let periodic = SystemView::new(
            &pos,
            Some(&species),
            CellSpec::Orthorhombic {
                lengths: [30.0, 30.0, 30.0],
                periodic: [true, true, true],
            },
            None,
        )
        .unwrap();

        // Returns (active rows, sample count, rho).
        let check =
            |desc: &dyn Descriptor, sys: &SystemView<'_>, label: &str| -> (usize, usize, f64) {
                let d = desc.dim_for_system(sys).unwrap();
                let weights = Array1::ones(d);
                let n_dof = 3 * sys.n_moving();
                let z_basis: Vec<Vec<f64>> = (0..n_dof)
                    .map(|c| {
                        let mut column = vec![0.0; n_dof];
                        column[c] = 1.0;
                        column
                    })
                    .collect();
                let metric = PullbackMetric::from_descriptor_with_basis(
                    desc,
                    sys,
                    weights.view(),
                    z_basis.clone(),
                    vec![false; n_dof],
                    0.0,
                    true,
                    GramPrecision::AdaptiveCompensated,
                )
                .unwrap_or_else(|err| panic!("{label}: {err}"));
                let (_, jacobian) = desc.compute_with_jacobian(sys).unwrap();
                let raw = assemble_raw_weighted_gram(
                    jacobian.view(),
                    weights.view(),
                    &z_basis,
                    None,
                    GramPrecision::AdaptiveCompensated,
                )
                .unwrap();
                let active =
                    count_active_weighted_rows(raw.jz.view(), weights.view(), raw.mean_diag);
                let n_frozen = sys.n_atoms() - sys.n_moving();
                let n_samples =
                    oas_sample_count(active, sys.n_atoms(), n_frozen, sys.cell.is_periodic());
                let k = metric.free_dim();
                assert_eq!(k, n_dof, "{label}");
                let rho = oas_shrinkage(raw.trace_gram, raw.trace_gram_sq, k, n_samples)
                    .clamp(unit_roundoff(), 1.0);
                let got = metric.oas_rho().unwrap();
                assert!(
                    (got - rho).abs() <= 1e-12,
                    "{label}: rho {got} vs formula {rho} (active={active}, n_samples={n_samples})"
                );
                let scale = (1.0 - rho) / raw.mean_diag;
                let g = metric.gram_lambda();
                for i in 0..k {
                    for j in 0..k {
                        let mut expected = scale * raw.gram_raw[i * k + j];
                        if i == j {
                            expected += rho;
                        }
                        let err = (g[i * k + j] - expected).abs();
                        assert!(
                            err <= 1e-8 * (1.0 + expected.abs()),
                            "{label}: G[{i},{j}] {got} vs {expected}",
                            got = g[i * k + j]
                        );
                    }
                }
                let trace: f64 = (0..k).map(|i| g[i * k + i]).sum();
                assert!(
                    (trace / (k as f64) - 1.0).abs() < 1e-12,
                    "{label}: tr(G)/k = {}",
                    trace / (k as f64)
                );
                (active, n_samples, rho)
            };

        let (active_pair, n_pair, _) = check(&pairs_desc, &free, "inverse distance, free");
        assert_eq!(pairs_desc.dim_for_system(&free).unwrap(), pairs);
        assert!(
            active_pair <= pairs,
            "pair rows {active_pair} exceed P={pairs}"
        );
        assert_eq!(n_pair, active_pair, "pair descriptor sample count changed");

        let (active_soap, n_soap, rho_soap) = check(&soap, &free, "soap, free");
        assert!(
            active_soap > pairs,
            "soap active rows {active_soap} should exceed P={pairs}"
        );
        assert_eq!(
            n_soap, pairs,
            "soap on six atoms should shrink with P samples"
        );
        let (_, jacobian) = soap.compute_with_jacobian(&free).unwrap();
        let d = soap.dim_for_system(&free).unwrap();
        let weights = Array1::ones(d);
        let n_dof = 3 * free.n_moving();
        let z_basis: Vec<Vec<f64>> = (0..n_dof)
            .map(|c| {
                let mut column = vec![0.0; n_dof];
                column[c] = 1.0;
                column
            })
            .collect();
        let raw = assemble_raw_weighted_gram(
            jacobian.view(),
            weights.view(),
            &z_basis,
            None,
            GramPrecision::AdaptiveCompensated,
        )
        .unwrap();
        let rho_rows = oas_shrinkage(raw.trace_gram, raw.trace_gram_sq, n_dof, active_soap)
            .clamp(unit_roundoff(), 1.0);
        assert!(
            rho_soap > rho_rows,
            "distance cap should shrink more than the row count: {rho_soap} vs {rho_rows}"
        );

        let (active_open, n_open, _) = check(&soap, &open_box, "soap, open box");
        assert_eq!(n_open, active_open.min(pairs));

        let (active_pbc, n_pbc, rho_pbc) = check(&soap, &periodic, "soap, periodic");
        assert!(active_pbc > pairs);
        assert_eq!(n_pbc, active_pbc, "periodic cell must keep the row count");
        assert!(
            (rho_soap - rho_pbc).abs() > 1e-3,
            "free rho {rho_soap} and periodic rho {rho_pbc} should differ"
        );
    }

    /// Frozen atoms drop `F(F-1)/2` from the free-cell cap. A pair descriptor
    /// stays on its active rows. A periodic cell ignores `F`. Fewer than two
    /// atoms do not produce a zero sample count.
    #[test]
    fn frozen_atoms_remove_frozen_pairs_and_leave_pair_descriptors() {
        use crate::pair::{
            InverseDistanceConfig, InverseDistanceDescriptor, MorsePairConfig, MorsePairDescriptor,
        };
        use crate::soap::{SoapConfig, SoapDescriptor};

        let pos = [
            [0.00, 0.00, 0.00],
            [1.10, 0.15, -0.05],
            [-0.40, 1.25, 0.20],
            [0.30, -0.55, 1.40],
            [1.70, 0.90, 0.80],
            [-0.80, -0.70, 0.95],
        ];
        let species = [1u32; 6];
        let pairs = 15usize;
        let frozen_pairs = 1usize;
        let variable = pairs - frozen_pairs;
        // Atoms 0 and 1 are frozen. The moving mask is the SystemView record.
        let moving = [false, false, true, true, true, true];
        let free = SystemView::new(&pos, Some(&species), CellSpec::Free, Some(&moving)).unwrap();
        assert_eq!(free.n_atoms() - free.n_moving(), 2);
        let periodic = SystemView::new(
            &pos,
            Some(&species),
            CellSpec::Orthorhombic {
                lengths: [30.0, 30.0, 30.0],
                periodic: [true, true, true],
            },
            Some(&moving),
        )
        .unwrap();

        let soap = SoapDescriptor::new(SoapConfig {
            cutoff: 5.0,
            max_radial: 3,
            max_angular: 2,
            gaussian_width: 0.4,
            species_vocab: vec![1],
            aggregation: Aggregation::PerAtom,
            ..Default::default()
        })
        .unwrap();
        let morse = MorsePairDescriptor::new(MorsePairConfig::default()).unwrap();
        let inv = InverseDistanceDescriptor::new(InverseDistanceConfig::default());

        let check =
            |desc: &dyn Descriptor, sys: &SystemView<'_>, label: &str| -> (usize, usize, f64) {
                let d = desc.dim_for_system(sys).unwrap();
                let weights = Array1::ones(d);
                let n_dof = 3 * sys.n_moving();
                let z_basis: Vec<Vec<f64>> = (0..n_dof)
                    .map(|c| {
                        let mut column = vec![0.0; n_dof];
                        column[c] = 1.0;
                        column
                    })
                    .collect();
                let metric = PullbackMetric::from_descriptor_with_basis(
                    desc,
                    sys,
                    weights.view(),
                    z_basis.clone(),
                    vec![false; n_dof],
                    0.0,
                    true,
                    GramPrecision::AdaptiveCompensated,
                )
                .unwrap_or_else(|err| panic!("{label}: {err}"));
                let (_, jacobian) = desc.compute_with_jacobian(sys).unwrap();
                let raw = assemble_raw_weighted_gram(
                    jacobian.view(),
                    weights.view(),
                    &z_basis,
                    None,
                    GramPrecision::AdaptiveCompensated,
                )
                .unwrap();
                let active =
                    count_active_weighted_rows(raw.jz.view(), weights.view(), raw.mean_diag);
                let n_frozen = sys.n_atoms() - sys.n_moving();
                let n_samples =
                    oas_sample_count(active, sys.n_atoms(), n_frozen, sys.cell.is_periodic());
                let rho = oas_shrinkage(
                    raw.trace_gram,
                    raw.trace_gram_sq,
                    metric.free_dim(),
                    n_samples,
                )
                .clamp(unit_roundoff(), 1.0);
                let got = metric.oas_rho().unwrap();
                assert!(
                    (got - rho).abs() <= 1e-12,
                    "{label}: rho {got} vs {rho} (active={active}, n_samples={n_samples})"
                );
                (active, n_samples, got)
            };

        let (active_soap, n_soap, rho_soap) = check(&soap, &free, "soap, two frozen");
        assert_eq!(n_soap, active_soap.min(variable));
        assert!(
            active_soap > variable,
            "soap active rows {active_soap} should exceed the varying-distance count {variable}"
        );
        assert_eq!(n_soap, variable);
        let rho_uncapped = {
            let d = soap.dim_for_system(&free).unwrap();
            let weights = Array1::ones(d);
            let n_dof = 3 * free.n_moving();
            let z_basis: Vec<Vec<f64>> = (0..n_dof)
                .map(|c| {
                    let mut column = vec![0.0; n_dof];
                    column[c] = 1.0;
                    column
                })
                .collect();
            let (_, jacobian) = soap.compute_with_jacobian(&free).unwrap();
            let raw = assemble_raw_weighted_gram(
                jacobian.view(),
                weights.view(),
                &z_basis,
                None,
                GramPrecision::AdaptiveCompensated,
            )
            .unwrap();
            oas_shrinkage(raw.trace_gram, raw.trace_gram_sq, n_dof, active_soap)
                .clamp(unit_roundoff(), 1.0)
        };
        assert!(
            rho_soap > rho_uncapped,
            "dropping frozen pairs should shrink more: {rho_soap} vs {rho_uncapped}"
        );

        let (active_morse, n_morse, rho_morse) = check(&morse, &free, "morse, two frozen");
        assert_eq!(morse.dim_for_system(&free).unwrap(), pairs);
        assert!(
            active_morse <= variable,
            "frozen-frozen Morse rows must be inactive: active={active_morse}, P_F={variable}"
        );
        assert_eq!(
            n_morse, active_morse,
            "Morse sample count changed under the cap"
        );
        let (active_inv, n_inv, _) = check(&inv, &free, "inverse distance, two frozen");
        assert_eq!(inv.dim_for_system(&free).unwrap(), variable);
        assert_eq!(n_inv, active_inv, "inverse-distance sample count changed");

        // Same geometry, frozen atoms recorded only on the coordinate mask.
        let full = SystemView::new(&pos, Some(&species), CellSpec::Free, None).unwrap();
        let mut frozen_coordinates = vec![false; 18];
        for c in 0..6 {
            frozen_coordinates[c] = true;
        }
        let z_basis: Vec<Vec<f64>> = (0..18)
            .filter(|&c| !frozen_coordinates[c])
            .map(|c| {
                let mut column = vec![0.0; 18];
                column[c] = 1.0;
                column
            })
            .collect();
        let d = morse.dim_for_system(&full).unwrap();
        let weights = Array1::ones(d);
        let metric = PullbackMetric::from_descriptor_with_basis(
            &morse,
            &full,
            weights.view(),
            z_basis.clone(),
            frozen_coordinates,
            0.0,
            true,
            GramPrecision::AdaptiveCompensated,
        )
        .unwrap();
        let (_, jacobian) = morse.compute_with_jacobian(&full).unwrap();
        let raw = assemble_raw_weighted_gram(
            jacobian.view(),
            weights.view(),
            &z_basis,
            None,
            GramPrecision::AdaptiveCompensated,
        )
        .unwrap();
        let active = count_active_weighted_rows(raw.jz.view(), weights.view(), raw.mean_diag);
        assert!(
            active <= variable,
            "coordinate-frozen Morse active={active}"
        );
        let n_samples = oas_sample_count(active, 6, 2, false);
        assert_eq!(n_samples, active);
        let rho = oas_shrinkage(
            raw.trace_gram,
            raw.trace_gram_sq,
            metric.free_dim(),
            n_samples,
        )
        .clamp(unit_roundoff(), 1.0);
        let rho_rows = oas_shrinkage(raw.trace_gram, raw.trace_gram_sq, metric.free_dim(), active)
            .clamp(unit_roundoff(), 1.0);
        assert!((metric.oas_rho().unwrap() - rho).abs() <= 1e-12);
        assert!((rho - rho_rows).abs() <= 1e-12);
        assert!(rho_morse.is_finite());

        let (active_pbc, n_pbc, _) = check(&soap, &periodic, "soap, periodic, two frozen");
        assert_eq!(n_pbc, active_pbc, "periodic cell must keep the row count");

        let one = [[0.2_f64, -0.4, 0.1]];
        let sys_one = SystemView::new(&one, None, CellSpec::Free, None).unwrap();
        let paraboloid = ParaboloidDescriptor::new(0.85, 1.0);
        let w = Array1::ones(3);
        let metric_one = PullbackMetric::from_descriptor(
            &paraboloid,
            &sys_one,
            w.view(),
            &PullbackConstraints::unconstrained(3),
            0.0,
        )
        .unwrap();
        let rho_one = metric_one.oas_rho().unwrap();
        assert!(rho_one.is_finite());
        let (_, jac_one) = paraboloid.compute_with_jacobian(&sys_one).unwrap();
        let z_one = metric_one.z_basis().to_vec();
        let raw_one = assemble_raw_weighted_gram(
            jac_one.view(),
            w.view(),
            &z_one,
            None,
            GramPrecision::AdaptiveCompensated,
        )
        .unwrap();
        let active_one = count_active_weighted_rows(raw_one.jz.view(), w.view(), raw_one.mean_diag);
        let n_one = oas_sample_count(active_one, 1, 0, false);
        assert!(n_one >= 1);
        assert_ne!(n_one, 0);
        let rho_formula = oas_shrinkage(
            raw_one.trace_gram,
            raw_one.trace_gram_sq,
            metric_one.free_dim(),
            n_one,
        )
        .clamp(unit_roundoff(), 1.0);
        assert!((rho_one - rho_formula).abs() <= 1e-12);
    }
}
