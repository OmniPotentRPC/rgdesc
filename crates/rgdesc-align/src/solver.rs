//! The only calls into the assignment solver of `rgsafemath-algo`.

use rgsafemath_algo::assignment::{
    Assignment, AssignmentConfig, AssignmentError, AssignmentWork, NonFinite, Solver,
};

use crate::{AlignError, AssignSolver};

/// Reusable scratch for minimum cost assignments.
#[allow(dead_code)]
pub(crate) struct Scratch {
    work: AssignmentWork,
    out: Assignment,
}

#[allow(dead_code)]
impl Scratch {
    pub(crate) fn new() -> Self {
        Self {
            work: AssignmentWork::new(),
            out: Assignment {
                rows: Vec::new(),
                columns: Vec::new(),
                total: 0.0,
                unique: None,
                certificate: None,
                solver: Solver::ShortestPaths,
            },
        }
    }

    /// Pairs of the minimum cost matching of the row major matrix `costs`.
    /// An entry of positive infinity forbids its pair.
    pub(crate) fn solve(
        &mut self,
        costs: &[f64],
        rows: usize,
        columns: usize,
        solver: AssignSolver,
    ) -> Result<(&[usize], &[usize]), AlignError> {
        let solver = match solver {
            AssignSolver::ShortestPaths => Solver::ShortestPaths,
            AssignSolver::Crossover => Solver::default(),
        };
        let config = AssignmentConfig::default()
            .with_solver(solver)
            .with_non_finite(NonFinite::Forbid);
        self.work
            .solve_into(costs, rows, columns, &config, &mut self.out)
            .map_err(|error| match error {
                AssignmentError::Infeasible => AlignError::NoMatch,
                AssignmentError::Overflow => AlignError::Overflow,
                AssignmentError::NonFinite { .. } => AlignError::NotFinite,
                AssignmentError::Shape
                | AssignmentError::Unsupported
                | AssignmentError::Stalled => AlignError::Assignment,
            })?;
        Ok((&self.out.rows, &self.out.columns))
    }
}
