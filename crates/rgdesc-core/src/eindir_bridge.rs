//! Optional bridge coupling [`eindir_core::DifferentiableObjective`] scalar objectives
//! over flat `3N` Cartesian coordinates with an atomistic [`Descriptor`] and its
//! constrained isometric-graph [`PullbackMetric`].

use crate::analysis::{GramPrecision, PullbackConstraints};
use crate::error::DescError;
use crate::geometry::{CurvatureAdaptiveRetraction, PullbackMetric};
use crate::system::{CellSpec, SystemView};
use crate::traits::Descriptor;
use eindir_core::{DifferentiableObjective, Gradient, Objective};
use ndarray::ArrayView1;

/// Result of evaluating a [`PullbackObjective`] at flat `3N` Cartesian coordinates.
#[derive(Debug, Clone)]
pub struct PullbackEvaluation {
    /// Scalar Euclidean objective value \(E(x)\).
    pub value: f64,
    /// Full Euclidean gradient \(\nabla E(x)\) (length `3N`).
    pub euclid_grad: Vec<f64>,
    /// Constrained Riemannian gradient
    /// \(g_R = Z G_\lambda^{-1} Z^T \nabla_{\mathrm{mov}} E(x)\) over moving DOFs.
    pub riemannian_grad: Vec<f64>,
    /// Pullback metric norm \(\|g_R\|_{G_\lambda}\) of the Riemannian gradient.
    pub riemannian_grad_norm: f64,
    /// Pre-factored constrained pullback metric \(G_\lambda\) at `x`.
    pub metric: PullbackMetric,
}

/// Output of a curvature-adaptive Riemannian geodesic descent step on a [`PullbackObjective`].
#[derive(Debug, Clone)]
pub struct PullbackStepResult {
    /// Evaluation at the starting point `x` (value, gradients, and pre-factored metric).
    pub evaluation: PullbackEvaluation,
    /// Curvature-adaptive second-order geodesic retraction along `-step_size * g_R`.
    pub retraction: CurvatureAdaptiveRetraction,
    /// Flat `3N` Cartesian coordinates after applying the retracted displacement.
    pub next_x: Vec<f64>,
    /// Objective value \(E(\mathrm{next\_x})\) at the retracted configuration.
    pub next_value: f64,
}

/// Bridge coupling an [`eindir_core::DifferentiableObjective`] defined over flat `3N`
/// Cartesian coordinates with an atomistic [`Descriptor`] and its constrained
/// isometric-graph [`PullbackMetric`].
///
/// Supports both atom-level mobility masks (`moving_mask`, length `N`) and
/// coordinate-level frozen masks (`constraints.frozen_coordinates`, length `3 * n_moving`).
/// Fixed atoms are omitted from the descriptor Jacobian (`n_dof = 3 * n_moving`), and
/// coordinate-level frozen entries receive exact zero Riemannian gradient and geodesic
/// displacement so every constrained Cartesian coordinate remains bit-exact unchanged
/// across retractions.
pub struct PullbackObjective<'a, O> {
    objective: &'a O,
    descriptor: &'a dyn Descriptor,
    species: Option<Vec<u32>>,
    cell: CellSpec,
    moving_mask: Option<Vec<bool>>,
    weights: Option<Vec<f64>>,
    constraints: PullbackConstraints,
    damping: f64,
    precision: GramPrecision,
}

impl<'a, O> PullbackObjective<'a, O>
where
    O: DifferentiableObjective<f64>,
{
    /// Construct a pullback-metric objective bridge over flat `3N` coordinates.
    ///
    /// - `objective`: differentiable scalar objective with `Objective::dim == 3 * N`.
    /// - `descriptor`: differentiable descriptor supplying the local chart Jacobian
    ///   (and second-order derivatives for geodesic retractions).
    /// - `species`, `cell`, `moving_mask`: atomistic topology metadata passed to [`SystemView`];
    ///   when `moving_mask` is `Some(mask)`, fixed atoms (`false`) are excluded from the
    ///   moving DOF vector (`n_dof = 3 * n_moving`) and stay bit-exact unchanged.
    /// - `constraints`: linear Cartesian constraints of length `3 * n_moving` (including
    ///   optional coordinate-level `frozen_coordinates`, global translation removal, and
    ///   linearized rigid-group bond constraints).
    /// - `damping`: Tikhonov damping (`0.0` selects parameter-free closed-form OAS shrinkage).
    pub fn new(
        objective: &'a O,
        descriptor: &'a dyn Descriptor,
        species: Option<Vec<u32>>,
        cell: CellSpec,
        moving_mask: Option<Vec<bool>>,
        constraints: PullbackConstraints,
        damping: f64,
    ) -> Result<Self, DescError> {
        let n_total = Objective::dim(objective);
        let g_dim = Gradient::dim(objective);
        if g_dim != n_total {
            return Err(DescError::DimensionMismatch {
                expected: n_total,
                got: g_dim,
            });
        }
        if !n_total.is_multiple_of(3) {
            return Err(DescError::InvalidGeometry(
                "eindir objective dimension must be a multiple of 3 (flat 3N Cartesian coordinates)"
                    .into(),
            ));
        }
        let n_atoms = n_total / 3;
        if let Some(ref sp) = species
            && sp.len() != n_atoms
        {
            return Err(DescError::DimensionMismatch {
                expected: n_atoms,
                got: sp.len(),
            });
        }
        if let Some(ref mm) = moving_mask
            && mm.len() != n_atoms
        {
            return Err(DescError::DimensionMismatch {
                expected: n_atoms,
                got: mm.len(),
            });
        }
        let n_moving = match moving_mask.as_deref() {
            None => n_atoms,
            Some(m) => m.iter().filter(|&&b| b).count(),
        };
        let n_dof = 3 * n_moving;
        if constraints.frozen_coordinates.len() != n_dof {
            return Err(DescError::DimensionMismatch {
                expected: n_dof,
                got: constraints.frozen_coordinates.len(),
            });
        }
        if !damping.is_finite() || damping < 0.0 {
            return Err(DescError::InvalidConfig(
                "pullback damping must be finite and non-negative".into(),
            ));
        }

        Ok(Self {
            objective,
            descriptor,
            species,
            cell,
            moving_mask,
            weights: None,
            constraints,
            damping,
            precision: GramPrecision::AdaptiveCompensated,
        })
    }

    /// Supply explicit positive descriptor weights \(w_1, \dots, w_D\) (defaults to all ones).
    pub fn with_weights(mut self, weights: Vec<f64>) -> Result<Self, DescError> {
        if weights.iter().any(|&w| !w.is_finite() || w <= 0.0) {
            return Err(DescError::InvalidConfig(
                "descriptor weights must be finite and strictly positive".into(),
            ));
        }
        self.weights = Some(weights);
        Ok(self)
    }

    /// Select the Gram-matrix accumulation precision ([`GramPrecision`]).
    pub fn with_precision(mut self, precision: GramPrecision) -> Self {
        self.precision = precision;
        self
    }

    /// Underlying [`eindir_core::DifferentiableObjective`].
    #[inline]
    pub fn objective(&self) -> &'a O {
        self.objective
    }

    /// Underlying [`Descriptor`].
    #[inline]
    pub fn descriptor(&self) -> &'a dyn Descriptor {
        self.descriptor
    }

    /// Configured Tikhonov damping (`0.0` = parameter-free OAS shrinkage).
    #[inline]
    pub fn damping(&self) -> f64 {
        self.damping
    }

    /// Configured [`GramPrecision`].
    #[inline]
    pub fn precision(&self) -> GramPrecision {
        self.precision
    }

    /// Configured [`PullbackConstraints`].
    #[inline]
    pub fn constraints(&self) -> &PullbackConstraints {
        &self.constraints
    }

    fn positions_from_flat(&self, x: &[f64]) -> Result<Vec<[f64; 3]>, DescError> {
        let expected = Objective::dim(self.objective);
        if x.len() != expected {
            return Err(DescError::DimensionMismatch {
                expected,
                got: x.len(),
            });
        }
        if x.iter().any(|v| !v.is_finite()) {
            return Err(DescError::InvalidGeometry(
                "non-finite flat coordinate input in PullbackObjective".into(),
            ));
        }
        Ok(x.as_chunks::<3>().0.to_vec())
    }

    fn build_metric(&self, sys: &SystemView<'_>) -> Result<PullbackMetric, DescError> {
        let d = self.descriptor.dim_for_system(sys)?;
        let default_weights;
        let weights_slice: &[f64] = match self.weights.as_deref() {
            Some(w) => {
                if w.len() != d {
                    return Err(DescError::DimensionMismatch {
                        expected: d,
                        got: w.len(),
                    });
                }
                w
            }
            None => {
                default_weights = vec![1.0_f64; d];
                &default_weights
            }
        };

        PullbackMetric::from_descriptor_with_precision(
            self.descriptor,
            sys,
            ArrayView1::from(weights_slice),
            &self.constraints,
            self.damping,
            self.precision,
        )
    }

    fn evaluate_with_view(
        &self,
        x: &[f64],
        sys: &SystemView<'_>,
    ) -> Result<PullbackEvaluation, DescError> {
        let (value, grad_arr) = self.objective.value_and_gradient(ArrayView1::from(x));
        if !value.is_finite() {
            return Err(DescError::InvalidConfig(
                "eindir objective returned non-finite value".into(),
            ));
        }
        let euclid_grad = grad_arr.to_vec();
        if euclid_grad.len() != x.len() {
            return Err(DescError::DimensionMismatch {
                expected: x.len(),
                got: euclid_grad.len(),
            });
        }
        if euclid_grad.iter().any(|g| !g.is_finite()) {
            return Err(DescError::InvalidConfig(
                "eindir objective returned non-finite gradient".into(),
            ));
        }

        let metric = self.build_metric(sys)?;

        let moving_grad_buf;
        let moving_grad: &[f64] = match self.moving_mask.as_deref() {
            None => &euclid_grad,
            Some(mask) => {
                let mut out = Vec::with_capacity(3 * sys.n_moving());
                for (atom_idx, &is_moving) in mask.iter().enumerate() {
                    if is_moving {
                        let base = 3 * atom_idx;
                        out.extend_from_slice(&euclid_grad[base..base + 3]);
                    }
                }
                moving_grad_buf = out;
                &moving_grad_buf
            }
        };

        let riemannian_grad = metric.riemannian_gradient(moving_grad)?;
        let riemannian_grad_norm = metric.metric_norm(&riemannian_grad)?;

        Ok(PullbackEvaluation {
            value,
            euclid_grad,
            riemannian_grad,
            riemannian_grad_norm,
            metric,
        })
    }

    /// Evaluate the Euclidean objective and gradient at flat `3N` coordinates `x`,
    /// pre-factor the exact constrained [`PullbackMetric`], and compute the
    /// Riemannian gradient \(g_R = Z G_\lambda^{-1} Z^T \nabla_{\mathrm{mov}} E(x)\).
    pub fn evaluate(&self, x: &[f64]) -> Result<PullbackEvaluation, DescError> {
        let positions = self.positions_from_flat(x)?;
        let sys = SystemView::new(
            &positions,
            self.species.as_deref(),
            self.cell,
            self.moving_mask.as_deref(),
        )?;
        self.evaluate_with_view(x, &sys)
    }

    /// Evaluate at `x` and take one parameter-free curvature-adaptive second-order
    /// geodesic descent step along `v = -step_size * g_R`, returning the evaluation,
    /// [`CurvatureAdaptiveRetraction`], updated flat `3N` coordinates, and new objective value.
    pub fn curvature_adaptive_descent_step(
        &self,
        x: &[f64],
        step_size: f64,
    ) -> Result<PullbackStepResult, DescError> {
        if !step_size.is_finite() || step_size <= 0.0 {
            return Err(DescError::InvalidConfig(
                "step_size must be finite and strictly positive".into(),
            ));
        }
        let positions = self.positions_from_flat(x)?;
        let sys = SystemView::new(
            &positions,
            self.species.as_deref(),
            self.cell,
            self.moving_mask.as_deref(),
        )?;
        let evaluation = self.evaluate_with_view(x, &sys)?;
        let velocity: Vec<f64> = evaluation
            .riemannian_grad
            .iter()
            .map(|&g| -step_size * g)
            .collect();
        let retraction = evaluation.metric.curvature_adaptive_geodesic_retraction(
            self.descriptor,
            &sys,
            &velocity,
        )?;

        let mut next_x = Vec::with_capacity(x.len());
        for pos in &retraction.retraction.retracted_positions {
            next_x.extend_from_slice(pos);
        }
        let next_value = self.objective.eval(ArrayView1::from(&next_x[..]));
        if !next_value.is_finite() {
            return Err(DescError::InvalidConfig(
                "eindir objective returned non-finite value after geodesic retraction".into(),
            ));
        }

        Ok(PullbackStepResult {
            evaluation,
            retraction,
            next_x,
            next_value,
        })
    }

    /// Take one parameter-free curvature-adaptive geodesic step at `x` along an
    /// explicit moving-DOF tangent vector `velocity` (length `3 * n_moving`).
    pub fn curvature_adaptive_step_along(
        &self,
        x: &[f64],
        velocity: &[f64],
    ) -> Result<CurvatureAdaptiveRetraction, DescError> {
        let positions = self.positions_from_flat(x)?;
        let sys = SystemView::new(
            &positions,
            self.species.as_deref(),
            self.cell,
            self.moving_mask.as_deref(),
        )?;
        let metric = self.build_metric(&sys)?;
        metric.curvature_adaptive_geodesic_retraction(self.descriptor, &sys, velocity)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pair::{MorsePairConfig, MorsePairDescriptor};
    use eindir_core::{Bounds, Rosenbrock};
    use ndarray::Array1;
    use rgsafemath_core::dot2;

    struct QuadraticClusterObjective {
        target: Vec<f64>,
        bounds: Bounds<f64>,
    }

    impl QuadraticClusterObjective {
        fn new(target: Vec<f64>) -> Self {
            let n = target.len();
            let bounds = Bounds::new(Array1::from_elem(n, -10.0), Array1::from_elem(n, 10.0), 0.0);
            Self { target, bounds }
        }
    }

    impl Objective<f64> for QuadraticClusterObjective {
        fn dim(&self) -> usize {
            self.target.len()
        }

        fn bounds(&self) -> &Bounds<f64> {
            &self.bounds
        }

        fn eval(&self, x: ArrayView1<f64>) -> f64 {
            0.5 * x
                .iter()
                .zip(self.target.iter())
                .map(|(&xi, &ti)| {
                    let d = xi - ti;
                    d * d
                })
                .sum::<f64>()
        }
    }

    impl Gradient<f64> for QuadraticClusterObjective {
        fn grad(&self, x: ArrayView1<f64>) -> Array1<f64> {
            x.iter()
                .zip(self.target.iter())
                .map(|(&xi, &ti)| xi - ti)
                .collect()
        }

        fn dim(&self) -> usize {
            self.target.len()
        }
    }

    impl DifferentiableObjective<f64> for QuadraticClusterObjective {}

    #[test]
    fn pullback_objective_computes_riemannian_grad_and_geodesic_descent() {
        let target = vec![0.0, 0.0, 0.0, 1.2, 0.1, -0.05, -0.35, 1.05, 0.2];
        let x0 = [0.04, -0.03, 0.02, 1.15, 0.14, -0.07, -0.39, 1.01, 0.22];
        let obj = QuadraticClusterObjective::new(target);
        let morse = MorsePairDescriptor::new(MorsePairConfig::default()).unwrap();
        let constraints = PullbackConstraints {
            frozen_coordinates: vec![false; 9],
            rigid_group_labels: Vec::new(),
            remove_translation: true,
        };

        let bridge = PullbackObjective::new(
            &obj,
            &morse,
            Some(vec![6, 7, 1]),
            CellSpec::Free,
            None,
            constraints.clone(),
            0.0, // parameter-free OAS shrinkage
        )
        .unwrap();

        let eval = bridge.evaluate(&x0).unwrap();
        assert!(eval.value > 0.0);
        assert!(eval.riemannian_grad_norm > 0.0);

        // Exact Riemannian gradient identity: <g_euclid, g_R> == ||g_R||_{G_lambda}^2.
        let lhs = dot2(&eval.euclid_grad, &eval.riemannian_grad);
        let rhs = eval.riemannian_grad_norm * eval.riemannian_grad_norm;
        assert!(
            (lhs - rhs).abs() < 1e-12 * (1.0 + rhs),
            "Riemannian gradient identity mismatch: lhs={lhs}, rhs={rhs}"
        );

        // Small curvature-adaptive descent step strictly lowers objective value.
        let step = bridge.curvature_adaptive_descent_step(&x0, 0.1).unwrap();
        assert!(step.next_value < step.evaluation.value);
        assert_eq!(step.next_x.len(), 9);

        // Three descriptor rows for six free directions saturate the shrinkage at rho = 1.
        // The metric is then a multiple of the identity: flat, so nothing bounds the step.
        assert_eq!(eval.metric.oas_rho(), Some(1.0));
        let flat = bridge.curvature_adaptive_descent_step(&x0, 1e3).unwrap();
        assert!(!flat.retraction.clipped_by_curvature);
        assert_eq!(flat.retraction.step_scale, 1.0);
        assert_eq!(flat.retraction.kappa_normal, 0.0);
        assert!(flat.retraction.curvature_radius.is_infinite());

        // A fixed damping keeps the descriptor part of the metric, and with it the curvature
        // that bounds a large step without magic numbers.
        let curved = PullbackObjective::new(
            &obj,
            &morse,
            Some(vec![6, 7, 1]),
            CellSpec::Free,
            None,
            constraints,
            0.25,
        )
        .unwrap();
        let big = curved.curvature_adaptive_descent_step(&x0, 1e3).unwrap();
        assert!(big.retraction.clipped_by_curvature);
        assert!(big.retraction.step_scale > 0.0 && big.retraction.step_scale < 1.0);
    }

    #[test]
    fn pullback_objective_works_with_builtin_eindir_rosenbrock_and_frozen_atom() {
        let rosen = Rosenbrock::<9>::new();
        let morse = MorsePairDescriptor::new(MorsePairConfig::default()).unwrap();
        let moving_mask = vec![true, true, false];
        let constraints = PullbackConstraints::unconstrained(6);

        let bridge = PullbackObjective::new(
            &rosen,
            &morse,
            None,
            CellSpec::Free,
            Some(moving_mask),
            constraints,
            0.25,
        )
        .unwrap()
        .with_precision(GramPrecision::OzakiCertified);

        let x = [0.1, 0.2, 0.3, 1.3, 0.4, 0.2, -0.4, 1.1, 0.5];
        let eval = bridge.evaluate(&x).unwrap();
        assert_eq!(eval.euclid_grad.len(), 9);
        assert_eq!(eval.riemannian_grad.len(), 6);
        assert!(eval.metric.gram_abs_bound().is_some());

        let step = bridge.curvature_adaptive_descent_step(&x, 1e-3).unwrap();
        assert_eq!(step.next_x.len(), 9);
        // Frozen atom 2 remains bit-exact unchanged after retraction.
        assert_eq!(&step.next_x[6..9], &x[6..9]);
    }

    #[test]
    fn pullback_objective_respects_coordinate_frozen_dofs_weights_and_step_along() {
        let target = vec![0.0, 0.0, 0.0, 1.2, 0.1, -0.05, -0.35, 1.05, 0.2];
        let x0 = [0.06, -0.04, 0.03, 1.14, 0.15, -0.08, -0.39, 1.01, 0.22];
        let obj = QuadraticClusterObjective::new(target);
        let morse = MorsePairDescriptor::new(MorsePairConfig::default()).unwrap();

        // Atom 2 fixed at atom level; z-coordinates of moving atoms 0 and 1 frozen at DOF level.
        let moving_mask = vec![true, true, false];
        let constraints = PullbackConstraints {
            frozen_coordinates: vec![false, false, true, false, false, true],
            rigid_group_labels: Vec::new(),
            remove_translation: false,
        };

        let bridge = PullbackObjective::new(
            &obj,
            &morse,
            Some(vec![6, 7, 1]),
            CellSpec::Free,
            Some(moving_mask.clone()),
            constraints,
            0.25,
        )
        .unwrap()
        .with_weights(vec![1.5, 0.75, 2.0])
        .unwrap();

        let eval = bridge.evaluate(&x0).unwrap();
        assert_eq!(eval.metric.free_dim(), 4);
        assert_eq!(eval.riemannian_grad.len(), 6);
        assert_eq!(eval.riemannian_grad[2], 0.0);
        assert_eq!(eval.riemannian_grad[5], 0.0);
        assert!(eval.riemannian_grad_norm > 0.0);

        let direct_norm = eval.metric.metric_norm(&eval.riemannian_grad).unwrap();
        assert!((direct_norm - eval.riemannian_grad_norm).abs() < 1e-14);

        // Exact constrained Riemannian gradient identity over moving DOFs:
        // <g_mov, g_R> == ||g_R||_{G_lambda}^2.
        let lhs = dot2(&eval.euclid_grad[..6], &eval.riemannian_grad);
        let rhs = eval.riemannian_grad_norm * eval.riemannian_grad_norm;
        assert!(
            (lhs - rhs).abs() < 1e-12 * (1.0 + rhs),
            "constrained Riemannian gradient identity mismatch: lhs={lhs}, rhs={rhs}"
        );

        let step = bridge.curvature_adaptive_descent_step(&x0, 0.05).unwrap();
        assert!(step.next_value < step.evaluation.value);
        // Coordinate-level frozen z DOFs and atom-level fixed atom 2 stay bit-exact unchanged.
        assert_eq!(step.next_x[2], x0[2]);
        assert_eq!(step.next_x[5], x0[5]);
        assert_eq!(&step.next_x[6..9], &x0[6..9]);

        // Explicit tangent step honors frozen coordinates and parameter-free curvature bounds.
        let large_vel = [40.0, -30.0, 25.0, -20.0, 35.0, -15.0];
        let retr = bridge
            .curvature_adaptive_step_along(&x0, &large_vel)
            .unwrap();
        assert!(retr.clipped_by_curvature);
        assert!(retr.step_scale > 0.0 && retr.step_scale < 1.0);
        assert!(retr.kappa_normal * retr.retraction.velocity_metric_norm <= 1.0 + 1e-12);
        assert!(retr.retraction.acceleration_ratio <= 2.0 + 1e-12);
        assert_eq!(retr.retraction.displacement[2], 0.0);
        assert_eq!(retr.retraction.displacement[5], 0.0);
        assert_eq!(retr.retraction.retracted_positions[0][2], x0[2]);
        assert_eq!(retr.retraction.retracted_positions[1][2], x0[5]);
        assert_eq!(
            retr.retraction.retracted_positions[2],
            [x0[6], x0[7], x0[8]]
        );

        // Input validation guards.
        assert!(matches!(
            bridge.curvature_adaptive_descent_step(&x0, 0.0),
            Err(DescError::InvalidConfig(_))
        ));
        assert!(matches!(
            PullbackObjective::new(
                &obj,
                &morse,
                None,
                CellSpec::Free,
                Some(moving_mask.clone()),
                PullbackConstraints::unconstrained(6),
                0.25,
            )
            .unwrap()
            .with_weights(vec![1.0, 0.0, 1.0]),
            Err(DescError::InvalidConfig(_))
        ));
        assert!(matches!(
            PullbackObjective::new(
                &obj,
                &morse,
                None,
                CellSpec::Free,
                Some(moving_mask),
                PullbackConstraints::unconstrained(9),
                0.25,
            ),
            Err(DescError::DimensionMismatch {
                expected: 6,
                got: 9
            })
        ));
    }
}
