//! Options of a fit.

use crate::Point;

/// The point about which each cloud turns.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
#[non_exhaustive]
pub enum Center {
    /// The weighted centroid of each cloud.
    #[default]
    Centroid,
    /// The origin of the coordinates.
    Origin,
    /// Pivots given by the caller.
    Fixed {
        /// Pivot of the reference.
        reference: Point,
        /// Pivot of the mobile cloud.
        mobile: Point,
    },
}

/// The motion that a fit removes.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
#[non_exhaustive]
pub enum Motion {
    /// Rotation and translation.
    #[default]
    Rigid,
    /// Translation alone.
    ///
    /// [`Parity::Improper`] is refused. A reflection needs [`Motion::Rigid`].
    TranslationOnly,
}

/// The choice among rotations of equal residual.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
#[non_exhaustive]
pub enum TieRule {
    /// The rotation closest to the identity among those tied within rounding.
    #[default]
    NearestIdentity,
    /// Eigenvalues within this fraction of the largest magnitude tie.
    Tolerance(f64),
    /// Rank of the covariance with weights that sum to one.
    Rank {
        /// Largest singular value at or below which there is no rotation.
        point: f64,
        /// Ratio of the second to the first singular value at or below which the spin is free.
        axis: f64,
    },
    /// The eigenvector that the solver returns.
    Arbitrary,
}

impl TieRule {
    /// The rank thresholds of readcon-ops.
    pub const READCON: Self = Self::Rank {
        point: 1e-12,
        axis: 1e-8,
    };
}

/// The handedness that a map may have.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
#[non_exhaustive]
pub enum Parity {
    /// Rotations only.
    #[default]
    Proper,
    /// Reflections and inversions only.
    ///
    /// Refused with [`Motion::TranslationOnly`], and with
    /// [`Periodic::Translate`] when a cell is present. Use [`Motion::Rigid`]
    /// or [`Periodic::Rotate`].
    Improper,
    /// Whichever fits better, a rotation on a tie.
    Either,
}

/// The uniform scale of the mobile cloud.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
#[non_exhaustive]
pub enum Scale {
    /// No scaling.
    #[default]
    Fixed,
    /// The scale of least squared residual.
    LeastSquares,
    /// The ratio of the root mean square radii.
    Symmetric,
}

/// Where a periodic translation leaves the atoms.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
#[non_exhaustive]
pub enum Placement {
    /// Every atom moves by one vector.
    #[default]
    Shift,
    /// Each atom also moves to the image nearest its partner.
    NearestImage,
}

/// The treatment of a periodic cell.
#[derive(Clone, Copy, Debug, PartialEq)]
#[non_exhaustive]
pub enum Periodic {
    /// Remove the mean minimum image displacement without rotation.
    ///
    /// With a cell, [`Parity::Improper`] is refused. A reflection needs
    /// [`Periodic::Rotate`]. Without a cell this stays a free fit.
    Translate(Placement),
    /// Unwrap onto the reference and fit a rotation.
    Rotate,
    /// Treat the clouds as free.
    Ignore,
}

impl Default for Periodic {
    fn default() -> Self {
        Self::Translate(Placement::Shift)
    }
}

/// The arithmetic of the reductions.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
#[non_exhaustive]
pub enum Summation {
    /// Compensated sums in a fixed order.
    #[default]
    Compensated,
    /// Correctly rounded sums, independent of the order of the atoms.
    Exact,
}

/// The weighting of the reported RMSD.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
#[non_exhaustive]
pub enum Residual {
    /// Weighted by the masses.
    #[default]
    Weighted,
    /// The plain mean over the atoms.
    Unweighted,
}

/// The solver of the rotation.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
#[non_exhaustive]
pub enum RotationSolver {
    /// All four eigenpairs of the Horn matrix.
    Spectrum,
    /// Kabsch when a lower bound on the Horn gap clears the tie.
    ///
    /// A safely positive determinant uses the fraction from the Gram.
    /// Any other finite determinant uses `2 (λ - ||H||_F)` after Kabsch.
    /// That bound keeps a margin of 64 units of `|λ| + ||H||_F` and an
    /// extra `1e-4` of the tie window. Rank is decided before either test.
    /// Otherwise the spectrum. Every RMSD is the root mean square of the
    /// placed points.
    #[default]
    Adaptive,
}

/// The answer to an empty pair or to masses that sum to zero.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
#[non_exhaustive]
pub enum Degenerate {
    /// The identity and an RMSD of zero.
    #[default]
    Identity,
    /// An error.
    Reject,
}

/// Options of a fit.
#[derive(Clone, Copy, Debug, PartialEq)]
#[non_exhaustive]
pub struct FitConfig {
    /// Pivots.
    pub center: Center,
    /// Motion removed.
    pub motion: Motion,
    /// Tie rule.
    pub tie: TieRule,
    /// Handedness.
    pub parity: Parity,
    /// Scale.
    pub scale: Scale,
    /// Periodic treatment.
    pub periodic: Periodic,
    /// Reductions.
    pub summation: Summation,
    /// Weighting of the RMSD.
    pub residual: Residual,
    /// Solver.
    pub solver: RotationSolver,
    /// Empty pairs and zero mass.
    pub degenerate: Degenerate,
}

impl Default for FitConfig {
    fn default() -> Self {
        Self::new()
    }
}

impl FitConfig {
    /// The default configuration.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            center: Center::Centroid,
            motion: Motion::Rigid,
            tie: TieRule::NearestIdentity,
            parity: Parity::Proper,
            scale: Scale::Fixed,
            periodic: Periodic::Translate(Placement::Shift),
            summation: Summation::Compensated,
            residual: Residual::Weighted,
            solver: RotationSolver::Adaptive,
            degenerate: Degenerate::Identity,
        }
    }

    /// Sets `center`.
    #[must_use]
    pub const fn with_center(mut self, center: Center) -> Self {
        self.center = center;
        self
    }

    /// Sets `motion`.
    #[must_use]
    pub const fn with_motion(mut self, motion: Motion) -> Self {
        self.motion = motion;
        self
    }

    /// Sets `tie`.
    #[must_use]
    pub const fn with_tie(mut self, tie: TieRule) -> Self {
        self.tie = tie;
        self
    }

    /// Sets `parity`.
    #[must_use]
    pub const fn with_parity(mut self, parity: Parity) -> Self {
        self.parity = parity;
        self
    }

    /// Sets `scale`.
    #[must_use]
    pub const fn with_scale(mut self, scale: Scale) -> Self {
        self.scale = scale;
        self
    }

    /// Sets `periodic`.
    #[must_use]
    pub const fn with_periodic(mut self, periodic: Periodic) -> Self {
        self.periodic = periodic;
        self
    }

    /// Sets `summation`.
    #[must_use]
    pub const fn with_summation(mut self, summation: Summation) -> Self {
        self.summation = summation;
        self
    }

    /// Sets `residual`.
    #[must_use]
    pub const fn with_residual(mut self, residual: Residual) -> Self {
        self.residual = residual;
        self
    }

    /// Sets `solver`.
    #[must_use]
    pub const fn with_solver(mut self, solver: RotationSolver) -> Self {
        self.solver = solver;
        self
    }

    /// Sets `degenerate`.
    #[must_use]
    pub const fn with_degenerate(mut self, degenerate: Degenerate) -> Self {
        self.degenerate = degenerate;
        self
    }
}
