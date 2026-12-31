//! One to one assignment of atoms within species.

use crate::{AlignError, Cloud};

/// The criterion of an assignment.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
#[non_exhaustive]
pub enum AssignMethod {
    /// Least total cost.
    #[default]
    Optimal,
    /// Constrained shortest distance assignment of Gunde et al. (2021).
    ShortestDistance,
}

/// The cost of a pair.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
#[non_exhaustive]
pub enum Cost {
    /// Squared distance.
    #[default]
    Squared,
    /// Distance.
    Euclidean,
}

/// The solver of an optimal assignment.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
#[non_exhaustive]
pub enum AssignSolver {
    /// Successive shortest paths, optimal at every scale.
    #[default]
    ShortestPaths,
    /// A guarded Kuhn-Munkres walk below 98 atoms.
    Crossover,
}

/// How [`identical`] pairs atoms.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
#[non_exhaustive]
pub enum IdentityRule {
    /// Any one to one pairing within the tolerance.
    #[default]
    Optimal,
    /// Pairs by index first, then the nearest free atom.
    IndexFirst,
}

/// Options of an assignment.
#[derive(Clone, Copy, Debug, PartialEq)]
#[non_exhaustive]
pub struct AssignConfig {
    /// Criterion.
    pub method: AssignMethod,
    /// Cost of a pair.
    pub cost: Cost,
    /// Solver.
    pub solver: AssignSolver,
    /// Largest allowed distance of a pair.
    pub limit: Option<f64>,
}

impl Default for AssignConfig {
    fn default() -> Self {
        Self::new()
    }
}

impl AssignConfig {
    /// The default configuration.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            method: AssignMethod::Optimal,
            cost: Cost::Squared,
            solver: AssignSolver::ShortestPaths,
            limit: None,
        }
    }

    /// Sets `method`.
    #[must_use]
    pub const fn with_method(mut self, method: AssignMethod) -> Self {
        self.method = method;
        self
    }

    /// Sets `cost`.
    #[must_use]
    pub const fn with_cost(mut self, cost: Cost) -> Self {
        self.cost = cost;
        self
    }

    /// Sets `solver`.
    #[must_use]
    pub const fn with_solver(mut self, solver: AssignSolver) -> Self {
        self.solver = solver;
        self
    }

    /// Sets `limit`.
    #[must_use]
    pub const fn with_limit(mut self, limit: Option<f64>) -> Self {
        self.limit = limit;
        self
    }
}

/// Pairs of atoms. `mobile[k]` is the partner of `reference[k]`.
#[derive(Clone, Debug, Default, PartialEq)]
#[non_exhaustive]
pub struct Correspondence {
    /// Reference atoms in ascending order.
    pub reference: Vec<usize>,
    /// Mobile atoms.
    pub mobile: Vec<usize>,
    /// Distance of each pair.
    pub distances: Vec<f64>,
    /// Total cost under the criterion used.
    pub total: f64,
}

impl Correspondence {
    /// Number of pairs.
    #[must_use]
    pub fn len(&self) -> usize {
        self.reference.len()
    }

    /// Whether there is no pair.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.reference.is_empty()
    }

    /// The largest distance of a pair.
    #[must_use]
    pub fn hausdorff(&self) -> f64 {
        self.distances.iter().copied().fold(0.0, f64::max)
    }

    /// The unweighted RMSD over the pairs.
    #[must_use]
    pub fn rmsd(&self) -> f64 {
        if self.distances.is_empty() {
            return 0.0;
        }
        let squares: f64 = self.distances.iter().map(|d| d * d).sum();
        (squares / self.distances.len() as f64).sqrt()
    }

    /// The mobile atoms in reference order when every reference atom has a partner.
    #[must_use]
    pub fn permutation(&self, reference_count: usize) -> Option<Vec<usize>> {
        (self.reference.len() == reference_count).then(|| self.mobile.clone())
    }
}

/// Pairs the atoms of two clouds in their given pose.
///
/// # Errors
///
/// See [`AlignError`].
pub fn assign<'a, 'b>(
    reference: impl Into<Cloud<'a>>,
    mobile: impl Into<Cloud<'b>>,
    config: &AssignConfig,
) -> Result<Correspondence, AlignError> {
    let _ = (reference, mobile, config);
    Err(AlignError::Config("not implemented"))
}

/// Whether two clouds hold the same atoms within `tolerance`.
///
/// # Errors
///
/// See [`AlignError`].
pub fn identical<'a, 'b>(
    reference: impl Into<Cloud<'a>>,
    mobile: impl Into<Cloud<'b>>,
    tolerance: f64,
    rule: IdentityRule,
) -> Result<bool, AlignError> {
    let _ = (reference, mobile, tolerance, rule);
    Err(AlignError::Config("not implemented"))
}
