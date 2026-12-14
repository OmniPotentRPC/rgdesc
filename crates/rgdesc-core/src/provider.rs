//! External descriptor provider hook for learned MLIP latents (e.g. `metatomic`/PET-MAD),
//! `featomic` oracle bridges, or FFI/Python callbacks.

use crate::error::DescError;
use crate::schema::{Aggregation, DescriptorSchema, Normalization};
use crate::system::SystemView;
use crate::traits::Descriptor;
use ndarray::ArrayViewMut2;
use std::sync::Arc;

type EvalFn = dyn Fn(&SystemView<'_>, &mut [f64]) -> Result<(), DescError> + Send + Sync;
type EvalJacFn = dyn Fn(&SystemView<'_>, &mut [f64], &mut ArrayViewMut2<'_, f64>) -> Result<(), DescError>
    + Send
    + Sync;

/// Wrap an external invariant descriptor provider (with optional Jacobian callback)
/// as a first-class `rgdesc::Descriptor` carrying a canonical SHA-256 `DescriptorSchema`.
pub struct ExternalProvider {
    schema: DescriptorSchema,
    dim: usize,
    eval_fn: Arc<EvalFn>,
    eval_jac_fn: Option<Arc<EvalJacFn>>,
}

impl ExternalProvider {
    pub fn new(
        name: impl Into<String>,
        version: u32,
        dim: usize,
        model_digest_json: impl Into<String>,
        eval_fn: Arc<EvalFn>,
        eval_jac_fn: Option<Arc<EvalJacFn>>,
    ) -> Self {
        let schema = DescriptorSchema {
            family: format!("external:{}", name.into()),
            version,
            dim,
            aggregation: Aggregation::SystemMean,
            normalization: Normalization::None,
            species_vocab: Vec::new(),
            params_json: model_digest_json.into(),
        };
        Self {
            schema,
            dim,
            eval_fn,
            eval_jac_fn,
        }
    }
}

impl Descriptor for ExternalProvider {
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
        (self.eval_fn)(sys, out)
    }

    fn eval_with_jacobian(
        &self,
        sys: &SystemView<'_>,
        val_out: &mut [f64],
        jac_out: &mut ArrayViewMut2<'_, f64>,
    ) -> Result<(), DescError> {
        if let Some(ref f) = self.eval_jac_fn {
            return f(sys, val_out, jac_out);
        }
        Err(DescError::Unsupported(format!(
            "external provider '{}' does not supply an analytic Jacobian",
            self.schema.family
        )))
    }
}
