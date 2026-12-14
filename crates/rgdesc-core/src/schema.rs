//! Versioned descriptor schema and SHA-256 identity digest.

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum Aggregation {
    PerAtom,
    SystemMean,
    SystemSum,
    SpeciesMean,
    SpeciesLeftover,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum Normalization {
    None,
    L2Unit,
    ContractiveL2,
}

#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct DescriptorDigest(pub [u8; 32]);

impl DescriptorDigest {
    pub fn to_hex(&self) -> String {
        let mut s = String::with_capacity(64);
        for b in &self.0 {
            use std::fmt::Write;
            let _ = write!(&mut s, "{b:02x}");
        }
        s
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DescriptorSchema {
    pub family: String,
    pub version: u32,
    pub dim: usize,
    pub aggregation: Aggregation,
    pub normalization: Normalization,
    pub species_vocab: Vec<u32>,
    pub params_json: String,
}

impl DescriptorSchema {
    pub fn digest(&self) -> DescriptorDigest {
        let canonical = serde_json::to_vec(self).unwrap_or_default();
        let mut hasher = Sha256::new();
        hasher.update(b"rgdesc.schema.v1\0");
        hasher.update(&canonical);
        let out: [u8; 32] = hasher.finalize().into();
        DescriptorDigest(out)
    }
}
