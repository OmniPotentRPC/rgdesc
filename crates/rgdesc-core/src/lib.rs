#![cfg_attr(feature = "enzyme", feature(autodiff))]
//! `rgdesc-core`: Pure-Rust differentiable atomistic structural descriptors,
//! analytic Jacobians, JVP/VJP operators, and constrained pullback.

#![allow(clippy::needless_range_loop)]

pub mod ace;
pub mod analysis;
pub mod enzyme;
pub mod error;
pub mod fast_gemm;
pub mod geometry;
pub mod neighbors;
pub mod order;
pub mod pair;
pub mod provider;
pub mod schema;
pub mod soap;
pub mod spherical;
pub mod system;
pub mod traits;

pub use ace::{ace_triples, AceConfig, AceDescriptor};
pub use analysis::{
    certified_weighted_gram, leader_cluster, oas_shrinkage, regularized_pullback,
    select_active_atoms, solve_spd, ActiveAtomReport, CertifiedWeightedGram, GramPrecision,
    LeaderClustering, PullbackConfig, PullbackConstraints, PullbackResult,
};
pub use error::DescError;
pub use geometry::{
    CurvatureAdaptiveRetraction, GeodesicRetractionResult, NormalCurvatureReport, PullbackMetric,
    RicciCurvatureReport, RiemannianNewtonCgResult, ScalarCurvatureReport, SecondFundamentalForm,
    SectionalCurvatureReport,
};
pub use neighbors::{
    build_neighbor_list, median_nearest_neighbor_distance, mic_displacement, NeighborList,
    NeighborPair,
};
pub use order::{tetrahedral_order_parameter, SteinhardtConfig, SteinhardtDescriptor};
pub use pair::{
    build_pair_scheme, InverseDistanceConfig, InverseDistanceDescriptor, MorsePairConfig,
    MorsePairDescriptor, PairAngularChiralConfig, PairAngularChiralDescriptor, PairScheme,
};
pub use provider::ExternalProvider;
pub use schema::{Aggregation, DescriptorDigest, DescriptorSchema, Normalization};
pub use soap::{AutoScaleParams, SoapConfig, SoapDescriptor};
pub use spherical::{
    lm_index, n_lm, real_spherical_harmonics_and_grad, CutoffSmoothing, RadialBasis,
    RadialBasisKind,
};
pub use system::{CellSpec, SystemView};
pub use traits::{Descriptor, SparseAtomEnvironments};
