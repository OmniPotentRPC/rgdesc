//! Rigid alignment, RMSD, atom assignment and structure matching.
//!
//! Points are row vectors. A fit moves the mobile cloud onto the reference,
//! `placed = scale * ((x - mobile_center) R) + reference_center`, and
//! `placed[j] = sum_i x[i] R[i][j]`. The quaternion is `[w, x, y, z]` with a
//! non-negative scalar. It is right-handed: a quarter turn about z,
//! `[cos(pi/4), 0, 0, sin(pi/4)]`, takes x to y, as [`axis_angle`] does.
//! It is the quaternion of `R`, or of `-R` when reflected.
//! An improper map stores `R` with determinant -1.
//! [`Parity::Improper`] returns that reflection on every rigid path that
//! builds a pose, including a seeded search, a local search, a collinear
//! cloud, a single atom, an empty cloud and the fixed-order fallback.
//! A translation is refused instead.
//! The check runs before an empty cloud, a single atom, a zero mass and an
//! empty batch.
//! [`Motion::TranslationOnly`] with [`Parity::Improper`] returns
//! [`AlignError::Config`] and the message
//! `Parity::Improper with Motion::TranslationOnly; use Motion::Rigid`.
//! [`Periodic::Translate`] with [`Parity::Improper`], when either cloud has
//! a cell, returns [`AlignError::Config`] and the message
//! `Parity::Improper with Periodic::Translate and a cell; use Periodic::Rotate`.
//! The cell test is the one that selects the translation.
//! Without a cell, [`Periodic::Translate`] stays a free fit.
//! [`Parity::Proper`] and [`Parity::Either`] are unchanged.
//! [`rmsd`] and [`covariance`] build no pose and do not refuse.
//! [`rmsd_batch`], [`rmsd_matrix`] and [`rmsd_upper`] apply the refusal
//! only for [`PairMode::Aligned`]. [`PairMode::Direct`] accepts the
//! configuration, as [`rmsd`] does.
//!
//! readcon-ops and rgsafemath use this matrix and this argument order.
//! rgmin, rgsaddle and libira use column vectors, so their matrix is the transpose,
//! [`Fit::column_rotation`].
//! rgmin takes `(source, target)`, which is `(mobile, reference)` here.
//! A column of the eigenvector matrix in rgmin is a row of [`Spectrum::vectors`].
//!
//! The nine numbers of `R` have one order in Rust, C, C++, Fortran and Python.
//! Index `3 * i + j` is `R[i][j]`.
//! Fortran fills a rank-2 array down the columns.
//! In that view the columns of a `(3, 3)` array are the rows of `R`.
//!
//! [`RotationSolver::Adaptive`] uses Kabsch when a lower bound on the Horn
//! gap clears the tie. A safely positive determinant uses the Gram fraction.
//! Any other finite determinant uses `2 (lambda - ||H||_F)` after Kabsch,
//! minus 64 units of `|lambda| + ||H||_F`, and the tie window grows by
//! `1e-4`. Rank is decided before either test. Otherwise the spectrum
//! decides the map. Every RMSD is the root mean square of the placed points.
//! [`quaternion_to_matrix`] divides by the largest absolute component and
//! then by the Euclidean norm, so a huge or tiny finite quaternion keeps
//! its map. A zero quaternion returns a matrix of `NaN`.
//! A fit uses the unchecked map.
//!
//! The arithmetic of the reductions and the elementary functions goes through
//! `rgsafemath-core`.
//!
//! # References
//!
//! R. Goswami, MethodsX 16, 103851 (2026), doi:10.1016/j.mex.2026.103851.
//! R. Goswami, MethodsX 16, 103899 (2026), doi:10.1016/j.mex.2026.103899.
//! M. Gunde et al., J. Chem. Inf. Model. 61, 5446 (2021), doi:10.1021/acs.jcim.1c00567.
//! W. Kabsch, Acta Cryst. A 32, 922 (1976), doi:10.1107/S0567739476001873.
//! B. K. P. Horn, J. Opt. Soc. Am. A 4, 629 (1987), doi:10.1364/JOSAA.4.000629.
//! S. Umeyama, IEEE Trans. Pattern Anal. Mach. Intell. 13, 376 (1991), doi:10.1109/34.88573.

#![forbid(unsafe_code)]
#![warn(missing_docs)]

mod assign;
mod batch;
mod cloud;
mod config;
mod error;
mod fit;
mod matching;
mod rotation;
mod solver;

pub use assign::{
    AssignConfig, AssignMethod, AssignSolver, Correspondence, Cost, IdentityRule, assign, identical,
};
pub use batch::{PairMode, fit_batch, rmsd_batch, rmsd_matrix, rmsd_upper};
pub use cloud::{Cell, Cloud};
pub use config::{
    Center, Degenerate, FitConfig, Motion, Parity, Periodic, Placement, Residual, RotationSolver,
    Scale, Summation, TieRule,
};
pub use error::AlignError;
pub use fit::{
    Fit, Orientation, Spectrum, align_into, aligned_rmsd, axis_angle, centroid, covariance, fit,
    quaternion_from_spectrum, quaternion_to_matrix, rmsd, rotation_from_covariance, spectrum,
};
pub use matching::{
    Anchors, Guard, Match, MatchConfig, MatchSource, Refine, Score, Search, match_structures,
};

/// A Cartesian point.
pub type Point = [f64; 3];
/// A 3 by 3 matrix, indexed `[row][column]`.
pub type Matrix3 = [[f64; 3]; 3];
/// A right-handed unit quaternion `[w, x, y, z]`, scalar first.
///
/// The scalar is non-negative. A quarter turn about `z` is
/// `[sqrt(1/2), 0, 0, sqrt(1/2)]` and takes `x` to `y`, as [`axis_angle`] does.
pub type Quaternion = [f64; 4];
