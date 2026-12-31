#![cfg_attr(feature = "enzyme", feature(autodiff))]
//! `rgdesc-core`: Pure-Rust differentiable atomistic structural descriptors,
//! analytic Jacobians, JVP/VJP operators, and constrained pullback.

#![allow(clippy::needless_range_loop)]

pub mod ace;
pub mod analysis;
#[cfg(feature = "eindir")]
pub mod eindir_bridge;
pub mod enzyme;
pub mod error;
pub mod expansion;
pub mod fast_gemm;
pub mod geometry;
pub mod neighbors;
pub mod order;
pub mod pair;
pub mod provider;
#[cfg(feature = "readcon")]
pub mod readcon_bridge;
pub mod schema;
pub mod soap;
pub mod spherical;
pub mod structure;
pub mod system;
pub mod traits;
mod vec3;

pub use ace::{AceConfig, AceDescriptor, ace_triples};
pub use analysis::{
    ActiveAtomReport, CertifiedWeightedGram, GramPrecision, LeaderClustering, PullbackConfig,
    PullbackConstraints, PullbackResult, certified_weighted_gram, leader_cluster, oas_sample_count,
    oas_shrinkage, regularized_pullback, select_active_atoms, solve_spd,
};
#[cfg(feature = "eindir")]
pub use eindir_bridge::{PullbackEvaluation, PullbackObjective, PullbackStepResult};
pub use error::DescError;
pub use expansion::{ExpansionJet, NeighborExpansion, RadialFunctions, SmoothedBasis};
pub use geometry::{
    CurvatureAdaptiveRetraction, GeodesicRetractionResult, NormalCurvatureReport, PullbackMetric,
    RicciCurvatureReport, RiemannianNewtonCgResult, ScalarCurvatureReport, SecondFundamentalForm,
    SectionalCurvatureReport,
};
pub use neighbors::{
    NeighborList, NeighborPair, build_neighbor_list, median_nearest_neighbor_distance,
    mic_displacement, nearest_neighbor_list,
};
pub use order::{SteinhardtConfig, SteinhardtDescriptor, tetrahedral_order_parameter};
pub use pair::{
    InverseDistanceConfig, InverseDistanceDescriptor, MorsePairConfig, MorsePairDescriptor,
    PairAngularChiralConfig, PairAngularChiralDescriptor, PairScheme, build_pair_scheme,
};
pub use provider::ExternalProvider;
#[cfg(feature = "readcon")]
pub use readcon_bridge::{
    ConCloud, OwnedSystem, align_con_frames, eval_con_frame, eval_con_frame_with_jacobian,
    match_con_frames, system_from_con_frame,
};
pub use rgdesc_align as align;
pub use schema::{Aggregation, DescriptorDigest, DescriptorSchema, Normalization};
pub use soap::{AutoScaleParams, SoapConfig, SoapDescriptor};
pub use spherical::{
    CutoffSmoothing, RadialBasis, RadialBasisKind, lm_index, n_lm,
    real_spherical_harmonics_and_grad,
};
pub use structure::{
    CommonNeighbors, RingCensus, StructureClass, TemplateMatch, adaptive_common_neighbor_analysis,
    common_neighbor_analysis, polyhedral_template_matching, ring_census,
};
pub use system::{CellSpec, SystemView};
pub use traits::{Descriptor, PackedAtomEnvironments, SparseAtomEnvironments};
