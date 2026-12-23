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

    /// Features of every atom and the derivative blocks of the moving atoms in its
    /// neighbourhood. Only [`crate::SoapDescriptor`] implements it.
    ///
    /// The rows are those of [`crate::Aggregation::PerAtom`] with the normalization of
    /// the plan, whichever aggregation the plan has.
    fn eval_sparse_environments(
        &self,
        _sys: &SystemView<'_>,
    ) -> Result<SparseAtomEnvironments, DescError> {
        Err(DescError::Unsupported(format!(
            "descriptor family '{}' does not implement sparse environments",
            self.schema().family
        )))
    }

    /// Whether this descriptor provides exact analytic second-order directional
    /// derivatives (`directional_second_derivative`) and weighted Hessian-vector
    /// products (`weighted_hessian_vec`).
    fn supports_second_order(&self) -> bool {
        false
    }

    /// Exact analytic second directional derivative
    /// `out[mu] = D^2 p_mu(x)[u, v] = u^T (nabla_x^2 p_mu(x)) v`
    /// where `u.len() == v.len() == 3 * n_moving` and `out.len() == dim_for_system(sys)`.
    ///
    /// Computed matrix-free in a single forward pass without materializing the
    /// `D x 3N x 3N` Hessian tensor.
    fn directional_second_derivative(
        &self,
        _sys: &SystemView<'_>,
        _u: &[f64],
        _v: &[f64],
        _out: &mut [f64],
    ) -> Result<(), DescError> {
        Err(DescError::Unsupported(format!(
            "descriptor family '{}' does not implement exact second-order derivatives",
            self.schema().family
        )))
    }

    /// Exact analytic weighted Hessian-vector product (adjoint second derivative)
    /// `out = (D_v J(x))^T w = sum_{mu=1}^D w_mu (nabla_x^2 p_mu(x)) v`
    /// where `w.len() == dim_for_system(sys)`, `v.len() == 3 * n_moving`, and
    /// `out.len() == 3 * n_moving`.
    ///
    /// Computed matrix-free in a single adjoint pass in `O(single eval)` time.
    fn weighted_hessian_vec(
        &self,
        _sys: &SystemView<'_>,
        _w: &[f64],
        _v: &[f64],
        _out: &mut [f64],
    ) -> Result<(), DescError> {
        Err(DescError::Unsupported(format!(
            "descriptor family '{}' does not implement exact weighted Hessian-vector products",
            self.schema().family
        )))
    }

    /// Convenience allocating second directional derivative `D^2 p(x)[u, v]`.
    fn compute_directional_second_derivative(
        &self,
        sys: &SystemView<'_>,
        u: &[f64],
        v: &[f64],
    ) -> Result<Vec<f64>, DescError> {
        let d = self.dim_for_system(sys)?;
        let mut out = vec![0.0; d];
        self.directional_second_derivative(sys, u, v, &mut out)?;
        Ok(out)
    }

    /// Convenience allocating weighted Hessian-vector product `(D_v J(x))^T w`.
    fn compute_weighted_hessian_vec(
        &self,
        sys: &SystemView<'_>,
        w: &[f64],
        v: &[f64],
    ) -> Result<Vec<f64>, DescError> {
        let n_dof = 3 * sys.n_moving();
        let mut out = vec![0.0; n_dof];
        self.weighted_hessian_vec(sys, w, v, &mut out)?;
        Ok(out)
    }
}
