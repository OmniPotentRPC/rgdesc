//! Error types for `rgdesc-core`.

use thiserror::Error;

#[derive(Debug, Error)]
pub enum DescError {
    #[error("invalid configuration: {0}")]
    InvalidConfig(String),
    #[error("invalid system geometry: {0}")]
    InvalidGeometry(String),
    #[error("dimension mismatch: expected {expected}, got {got}")]
    DimensionMismatch { expected: usize, got: usize },
    #[error("linear algebra error: {0}")]
    LinearAlgebra(String),
    #[error("unsupported operation: {0}")]
    Unsupported(String),
}
