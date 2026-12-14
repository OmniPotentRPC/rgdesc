//! Core `Descriptor` trait, sparse atomic environment Jacobians, and external provider hook.

use crate::error::DescError;
use crate::schema::DescriptorSchema;
use crate::system::SystemView;
use ndarray::{Array2, Array3, ArrayViewMut2};

/// Per-atom sparse environment representation and moving-atom Jacobian support.
///
/// Directly serves Gaussian-process surrogates (such as `gpridge`) that need
/// per-center features and sparse derivative blocks only over moving atoms
/// inside each center's cutoff neighbourhood.
#[derive(Debug, Clone)]
pub struct SparseAtomEnvironments {
    /// Per-atom feature rows, shape `[n_centers, d_atom]`.
    pub features: Array2<f64>,
    /// Center atom index in the input `SystemView` for each row.
    pub center_indices: Vec<usize>,
    /// Species (atomic number) of each center atom.
    pub center_species: Vec<u32>,
    /// For each center `c`, sorted list of moving-atom indices (in `0..n_moving`)
    /// that affect center `c`'s feature vector.
    pub support: Vec<Vec<usize>>,
    /// For each center `c`, derivative tensor of shape `[support[c].len(), 3, d_atom]`:
    /// `blocks[c][[k, xyz, f]] = d(features[c, f]) / d(R_moving[support[c][k], xyz])`.
    pub jacobian_blocks: Vec<Array3<f64>>,
}

/// Core trait implemented by all differentiable descriptors in `rgdesc`.
pub trait Descriptor: Send + Sync {
    /// Canonical versioned schema (and SHA-256 identity digest).
    fn schema(&self) -> &DescriptorSchema;

    /// Output descriptor vector length for a given system.
    fn dim_for_system(&self, sys: &SystemView<'_>) -> Result<usize, DescError>;

    /// Evaluate descriptor values into `out` (`out.len() == dim_for_system(sys)`).
    fn eval(&self, sys: &SystemView<'_>, out: &mut [f64]) -> Result<(), DescError>;

    /// Evaluate descriptor values and dense Jacobian `jac_out` of shape `[D, 3 * n_moving]`.
    fn eval_with_jacobian(
        &self,
        sys: &SystemView<'_>,
        val_out: &mut [f64],
        jac_out: &mut ArrayViewMut2<'_, f64>,
    ) -> Result<(), DescError>;

    /// Matrix-free Jacobian-vector product `out = J * v`, where `v.len() == 3 * n_moving`.
    fn jvp(&self, sys: &SystemView<'_>, v: &[f64], out: &mut [f64]) -> Result<(), DescError> {
        let d = self.dim_for_system(sys)?;
        let n_dof = 3 * sys.n_moving();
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
        let mut val = vec![0.0; d];
        let mut jac = Array2::<f64>::zeros((d, n_dof));
        self.eval_with_jacobian(sys, &mut val, &mut jac.view_mut())?;
        for r in 0..d {
            let mut acc = 0.0;
            for c in 0..n_dof {
                acc += jac[[r, c]] * v[c];
            }
            out[r] = acc;
        }
        Ok(())
    }

    /// Matrix-free vector-Jacobian product (pullback) `out = J^T * u`, where `u.len() == D`.
    fn vjp(&self, sys: &SystemView<'_>, u: &[f64], out: &mut [f64]) -> Result<(), DescError> {
        let d = self.dim_for_system(sys)?;
        let n_dof = 3 * sys.n_moving();
        if u.len() != d {
            return Err(DescError::DimensionMismatch {
                expected: d,
                got: u.len(),
            });
        }
        if out.len() != n_dof {
            return Err(DescError::DimensionMismatch {
                expected: n_dof,
                got: out.len(),
            });
        }
        let mut val = vec![0.0; d];
        let mut jac = Array2::<f64>::zeros((d, n_dof));
        self.eval_with_jacobian(sys, &mut val, &mut jac.view_mut())?;
        out.fill(0.0);
        for r in 0..d {
            let ur = u[r];
            if ur != 0.0 {
                for c in 0..n_dof {
                    out[c] += ur * jac[[r, c]];
                }
            }
        }
        Ok(())
    }

    /// Convenience allocating evaluation.
    fn compute(&self, sys: &SystemView<'_>) -> Result<Vec<f64>, DescError> {
        let d = self.dim_for_system(sys)?;
        let mut out = vec![0.0; d];
        self.eval(sys, &mut out)?;
        Ok(out)
    }

    /// Convenience allocating evaluation with dense Jacobian.
    fn compute_with_jacobian(
        &self,
        sys: &SystemView<'_>,
    ) -> Result<(Vec<f64>, Array2<f64>), DescError> {
        let d = self.dim_for_system(sys)?;
        let n_dof = 3 * sys.n_moving();
        let mut val = vec![0.0; d];
        let mut jac = Array2::<f64>::zeros((d, n_dof));
        self.eval_with_jacobian(sys, &mut val, &mut jac.view_mut())?;
        Ok((val, jac))
    }
}
