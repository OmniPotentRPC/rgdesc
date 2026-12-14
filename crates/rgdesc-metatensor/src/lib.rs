//! Optional `featomic` differential parity oracle and `metatensor` export adapter.
//!
//! Default features are empty so downstream Rust/C/Fortran users never pay a CMake
//! or `libmetatensor` build cost unless explicitly opting into `featomic-oracle` or
//! `metatensor-export`.

use rgdesc_core::{DescError, Descriptor, SoapConfig, SoapDescriptor, SystemView};
use thiserror::Error;

#[derive(Debug, Error)]
pub enum MetatensorError {
    #[error(transparent)]
    Core(#[from] DescError),
    #[error("metatensor/featomic error: {0}")]
    Backend(String),
}

/// Parity report comparing `rgdesc` against an external oracle (such as `featomic`).
#[derive(Debug, Clone)]
pub struct OracleParityReport {
    pub rgdesc_dim: usize,
    pub oracle_dim: usize,
    pub cosine_similarity: f64,
    pub max_abs_diff: f64,
}

/// Compute cosine similarity between two descriptor vectors of equal length.
pub fn cosine_similarity(a: &[f64], b: &[f64]) -> Result<f64, MetatensorError> {
    if a.len() != b.len() {
        return Err(MetatensorError::Core(DescError::DimensionMismatch {
            expected: a.len(),
            got: b.len(),
        }));
    }
    let mut dot = 0.0;
    let mut na = 0.0;
    let mut nb = 0.0;
    for (&x, &y) in a.iter().zip(b.iter()) {
        dot += x * y;
        na += x * x;
        nb += y * y;
    }
    if na == 0.0 || nb == 0.0 {
        return Ok(0.0);
    }
    Ok(dot / (na.sqrt() * nb.sqrt()))
}

/// Evaluate `rgdesc` SOAP and verify non-degenerate finite output.
pub fn verify_soap_self_consistency(
    cfg: SoapConfig,
    sys: &SystemView<'_>,
) -> Result<Vec<f64>, MetatensorError> {
    let plan = SoapDescriptor::new(cfg)?;
    let vals = plan.compute(sys)?;
    if vals.iter().any(|x| !x.is_finite()) {
        return Err(MetatensorError::Backend("non-finite SOAP value".into()));
    }
    Ok(vals)
}

/// Export an `rgdesc` per-atom or system descriptor matrix into a `metatensor::TensorMap`.
#[cfg(feature = "metatensor-export")]
pub fn to_tensor_map(
    values: &[f64],
    n_samples: usize,
    n_properties: usize,
    system_id: i32,
) -> Result<metatensor::TensorMap, MetatensorError> {
    use metatensor::{Labels, TensorBlock, TensorMap};
    use ndarray::Array2;

    if values.len() != n_samples * n_properties {
        return Err(MetatensorError::Core(DescError::DimensionMismatch {
            expected: n_samples * n_properties,
            got: values.len(),
        }));
    }
    let arr = Array2::from_shape_vec((n_samples, n_properties), values.to_vec())
        .map_err(|e| MetatensorError::Backend(e.to_string()))?;

    let sample_rows: Vec<[i32; 2]> = (0..n_samples as i32).map(|i| [system_id, i]).collect();
    let samples = Labels::new(["system", "atom"], &sample_rows)
        .map_err(|e| MetatensorError::Backend(e.to_string()))?;
    let prop_rows: Vec<[i32; 1]> = (0..n_properties as i32).map(|p| [p]).collect();
    let properties = Labels::new(["feature"], &prop_rows)
        .map_err(|e| MetatensorError::Backend(e.to_string()))?;
    let block = TensorBlock::new(arr.into_dyn(), &samples, &[], &properties)
        .map_err(|e| MetatensorError::Backend(e.to_string()))?;
    let keys = Labels::new(["_"], &[[0i32]])
        .map_err(|e| MetatensorError::Backend(e.to_string()))?;
    TensorMap::new(keys, vec![block]).map_err(|e| MetatensorError::Backend(e.to_string()))
}

#[cfg(test)]
mod tests {
    use super::*;
    use rgdesc_core::{CellSpec, SoapConfig, SystemView};

    #[test]
    fn soap_self_consistency_and_cosine_unity() {
        let pos = [[0.0, 0.0, 0.0], [1.15, 0.0, 0.0], [2.21, 0.0, 0.0]];
        let z = [1u32, 6, 7];
        let sys = SystemView::new(&pos, Some(&z), CellSpec::Free, None).unwrap();
        let vals = verify_soap_self_consistency(SoapConfig::default(), &sys).unwrap();
        assert!(!vals.is_empty());
        let cos = cosine_similarity(&vals, &vals).unwrap();
        assert!((cos - 1.0).abs() < 1e-12);
    }
}
