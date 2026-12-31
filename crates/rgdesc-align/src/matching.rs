//! Matching of structures with unknown correspondence.

use crate::{AlignError, AssignMethod, Cloud, Correspondence, Fit, FitConfig, Point};

/// Where a match looks for a pose.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
#[non_exhaustive]
pub enum Search {
    /// Over candidate frames of the whole rotation group.
    #[default]
    Global,
    /// From the given pose.
    Local,
}

/// The score that ranks candidate frames.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
#[non_exhaustive]
pub enum Score {
    /// The largest distance of a pair.
    #[default]
    Hausdorff,
    /// The RMSD over the pairs.
    Rmsd,
}

/// The refinement after the search.
#[derive(Clone, Copy, Debug, PartialEq)]
#[non_exhaustive]
pub enum Refine {
    /// Alternate optimal assignment and refitting while the RMSD falls.
    Alternate {
        /// Largest number of rounds.
        rounds: usize,
    },
    /// One least squares fit.
    Once,
    /// Keep the frame of the search.
    None,
}

impl Default for Refine {
    fn default() -> Self {
        Self::Alternate { rounds: 8 }
    }
}

/// Whether the input order competes with the search.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
#[non_exhaustive]
pub enum Guard {
    /// Keep the input order when it gives a lower RMSD.
    #[default]
    FixedOrder,
    /// Keep the result of the search.
    Off,
}

/// Where the returned correspondence came from.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
#[non_exhaustive]
pub enum MatchSource {
    /// The search.
    #[default]
    Search,
    /// The input order.
    FixedOrder,
}

/// The points that anchor candidate frames.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
#[non_exhaustive]
pub enum Anchors {
    /// Centroids for equal compositions, atoms otherwise.
    #[default]
    Auto,
    /// The centroids.
    Centroid,
    /// Candidate atoms of each cloud. An empty list leaves that side automatic.
    Atoms {
        /// Reference atoms.
        reference: Vec<usize>,
        /// Mobile atoms.
        mobile: Vec<usize>,
    },
}

/// Options of a match.
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub struct MatchConfig {
    /// Search.
    pub search: Search,
    /// Factor on the radius of candidate frame vectors.
    pub kmax: f64,
    /// Anchors.
    pub anchors: Anchors,
    /// Assignment in the search.
    pub assignment: AssignMethod,
    /// Score.
    pub score: Score,
    /// Refinement.
    pub refine: Refine,
    /// Guard.
    pub guard: Guard,
    /// Score at which the search stops early.
    pub accept: Option<f64>,
    /// Largest number of frames evaluated.
    pub budget: Option<usize>,
    /// Options of the fits.
    pub fit: FitConfig,
}

impl Default for MatchConfig {
    fn default() -> Self {
        Self::new()
    }
}

impl MatchConfig {
    /// The default configuration.
    #[must_use]
    pub fn new() -> Self {
        Self {
            search: Search::Global,
            kmax: 1.8,
            anchors: Anchors::Auto,
            assignment: AssignMethod::ShortestDistance,
            score: Score::Hausdorff,
            refine: Refine::Alternate { rounds: 8 },
            guard: Guard::FixedOrder,
            accept: None,
            budget: None,
            fit: FitConfig::new(),
        }
    }

    /// Sets `search`.
    #[must_use]
    pub fn with_search(mut self, search: Search) -> Self {
        self.search = search;
        self
    }

    /// Sets `kmax`.
    #[must_use]
    pub fn with_kmax(mut self, kmax: f64) -> Self {
        self.kmax = kmax;
        self
    }

    /// Sets `anchors`.
    #[must_use]
    pub fn with_anchors(mut self, anchors: Anchors) -> Self {
        self.anchors = anchors;
        self
    }

    /// Sets `assignment`.
    #[must_use]
    pub fn with_assignment(mut self, assignment: AssignMethod) -> Self {
        self.assignment = assignment;
        self
    }

    /// Sets `score`.
    #[must_use]
    pub fn with_score(mut self, score: Score) -> Self {
        self.score = score;
        self
    }

    /// Sets `refine`.
    #[must_use]
    pub fn with_refine(mut self, refine: Refine) -> Self {
        self.refine = refine;
        self
    }

    /// Sets `guard`.
    #[must_use]
    pub fn with_guard(mut self, guard: Guard) -> Self {
        self.guard = guard;
        self
    }

    /// Sets `accept`.
    #[must_use]
    pub fn with_accept(mut self, accept: Option<f64>) -> Self {
        self.accept = accept;
        self
    }

    /// Sets `budget`.
    #[must_use]
    pub fn with_budget(mut self, budget: Option<usize>) -> Self {
        self.budget = budget;
        self
    }

    /// Sets `fit`.
    #[must_use]
    pub fn with_fit(mut self, fit: FitConfig) -> Self {
        self.fit = fit;
        self
    }
}

/// The result of a match.
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub struct Match {
    /// Map of the mobile cloud onto the reference.
    pub fit: Fit,
    /// Pairs and their distances after the fit.
    pub correspondence: Correspondence,
    /// Largest distance of a pair after the fit.
    pub hausdorff: f64,
    /// Number of candidate frames evaluated.
    pub evaluated: usize,
    /// Origin of the correspondence.
    pub source: MatchSource,
}

impl Match {
    /// The placed mobile atoms in the order of the pairs.
    #[must_use]
    pub fn placed(&self, mobile: &[Point]) -> Vec<Point> {
        self.correspondence
            .mobile
            .iter()
            .filter_map(|&i| mobile.get(i))
            .map(|&x| self.fit.apply(x))
            .collect()
    }
}

/// Finds the correspondence and the fit of `mobile` onto `reference`.
///
/// # Errors
///
/// See [`AlignError`].
pub fn match_structures<'a, 'b>(
    reference: impl Into<Cloud<'a>>,
    mobile: impl Into<Cloud<'b>>,
    config: &MatchConfig,
) -> Result<Match, AlignError> {
    let _ = (reference, mobile, config);
    Err(AlignError::Config("not implemented"))
}
