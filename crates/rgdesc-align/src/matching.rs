//! Matching of structures with unknown correspondence.
//!
//! The search follows M. Gunde, N. Salles, A. Hémeryck and L. Martin-Samos,
//! J. Chem. Inf. Model. 61, 5446 (2021), doi:10.1021/acs.jcim.1c00567.
//!
//! Candidate frames are ordered by how closely their edge lengths and angle
//! match the anchor frame, so a good pose is scored first and later poses can
//! be pruned. The unrestricted minimum is unchanged by that order.
//! Basis vectors may have any species. Species restrict the assignment only.

use std::cmp::Ordering;
use std::collections::BTreeMap;

use crate::assign::{AssignHit, AssignScratch, Ceiling, assign_in, point_distance, shared_cell};
use crate::fit::{self, Orientation};
use crate::{
    AlignError, AssignConfig, AssignMethod, AssignSolver, Cell, Cloud, Correspondence, Cost, Fit,
    FitConfig, Matrix3, Parity, Periodic, Placement, Point, Scale,
};

/// Where a match looks for a pose.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
#[non_exhaustive]
pub enum Search {
    /// Over candidate frames of the whole rotation group.
    #[default]
    Global,
    /// From the given pose.
    Local,
    /// Global frames plus the local optimal pose.
    ///
    /// Four distinct candidates are refit. [`Refine::Alternate`] supplies the
    /// number of alternating rounds. [`Refine::Once`] is a single refit.
    /// [`Refine::None`] returns [`AlignError::Config`]. The kept pose is the
    /// one with the lowest refined RMSD. One of the four slots is reserved
    /// for the local pose when that pose is not already among the frames.
    /// [`Parity::Improper`] refits that local pose as a reflection.
    /// A periodic translation still searches anchor shifts only.
    /// Frames are still ranked by [`MatchConfig::score`].
    Seeded,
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
    ///
    /// `kmax` is not a distance. A vector is a candidate when its length is at
    /// most `kmax` times the longer anchor vector. Values of 1 and below are
    /// rejected.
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
    /// Whether later anchor bases are searched after the first one that yields a candidate.
    ///
    /// The default is false. When true, up to three further bases are added,
    /// and each of those keeps the 24 pairs with the smallest relative length
    /// residual.
    pub extra_frames: bool,
    /// Score at which the search stops early.
    pub accept: Option<f64>,
    /// Largest number of frames evaluated.
    ///
    /// `Some(0)` evaluates no frame and stays [`AlignError::NoMatch`].
    /// That result does not fall back to the input order.
    /// A local search does not use this limit.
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
            extra_frames: false,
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

    /// Sets `extra_frames`.
    #[must_use]
    pub fn with_extra_frames(mut self, extra_frames: bool) -> Self {
        self.extra_frames = extra_frames;
        self
    }

    /// The like for like IRA setting.
    ///
    /// One refit, no guard, either parity, periodicity ignored, Hausdorff
    /// score, shortest distance assignment, and `kmax` 1.8.
    #[must_use]
    pub fn published() -> Self {
        Self::new()
            .with_refine(Refine::Once)
            .with_guard(Guard::Off)
            .with_fit(
                FitConfig::new()
                    .with_parity(Parity::Either)
                    .with_periodic(Periodic::Ignore),
            )
    }

    /// Seeded alignment of scrambled reaction endpoints.
    ///
    /// Proper rotation and the fixed order guard. The cell is ignored.
    /// The setting suits endpoints whose atom order is scrambled and that
    /// may be rotated. A hop between symmetry equivalent sites of identical
    /// atoms can come out at a near zero RMSD. Callers with a genuinely
    /// periodic system should use [`Self::local_endpoints`].
    #[must_use]
    pub fn endpoints() -> Self {
        Self::new()
            .with_search(Search::Seeded)
            .with_guard(Guard::FixedOrder)
            .with_fit(
                FitConfig::new()
                    .with_parity(Parity::Proper)
                    .with_periodic(Periodic::Ignore),
            )
    }

    /// Local alignment of endpoints that share a frame.
    ///
    /// Optimal assignment, the fixed order guard, eight alternating rounds,
    /// a proper rotation, and
    /// [`Periodic::Translate`]`(Placement::NearestImage)`.
    /// This is the hungarian setting. Both endpoints are assumed to share a
    /// frame. Without a cell the fit is free.
    #[must_use]
    pub fn local_endpoints() -> Self {
        Self::new()
            .with_search(Search::Local)
            .with_assignment(AssignMethod::Optimal)
            .with_guard(Guard::FixedOrder)
            .with_refine(Refine::Alternate { rounds: 8 })
            .with_fit(
                FitConfig::new()
                    .with_parity(Parity::Proper)
                    .with_periodic(Periodic::Translate(Placement::NearestImage)),
            )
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
/// [`Parity::Improper`] with [`crate::Motion::TranslationOnly`] returns
/// [`AlignError::Config`] and names [`crate::Motion::Rigid`].
/// [`Parity::Improper`] with [`Periodic::Translate`] and a cell returns
/// [`AlignError::Config`] and names [`Periodic::Rotate`].
///
/// # Errors
///
/// See [`AlignError`].
pub fn match_structures<'a, 'b>(
    reference: impl Into<Cloud<'a>>,
    mobile: impl Into<Cloud<'b>>,
    config: &MatchConfig,
) -> Result<Match, AlignError> {
    let reference = reference.into();
    let mobile = mobile.into();
    reference.validate()?;
    mobile.validate()?;
    fit::refuse_improper_translation(&config.fit, reference.cell().or(mobile.cell()).is_some())?;
    species_sides(reference.species(), mobile.species())?;
    if !(config.kmax.is_finite() && config.kmax > 1.0) {
        return Err(AlignError::Config("kmax"));
    }
    if config.search == Search::Seeded && config.refine == Refine::None {
        return Err(AlignError::Config("refine"));
    }
    if reference.is_empty() || mobile.is_empty() {
        return Ok(empty_match(config.fit.parity));
    }
    if config.budget == Some(0) && config.search != Search::Local {
        return Err(AlignError::NoMatch);
    }
    let a_is_mobile = mobile.len() <= reference.len();
    let compositions_equal = compositions(&reference, &mobile, a_is_mobile)?;
    let cell = shared_cell(&reference, &mobile);
    let translating = config.fit.motion == crate::Motion::TranslationOnly
        || matches!(
            (cell, config.fit.periodic),
            (Some(_), Periodic::Translate(_))
        );
    let mut scratch = AssignScratch::new();
    let seeded = config.search == Search::Seeded && !translating;
    let searched = if config.search == Search::Local {
        local_hit(&reference, &mobile, config, cell, &mut scratch)
    } else if translating {
        translate_hit(
            &reference,
            &mobile,
            config,
            cell,
            a_is_mobile,
            compositions_equal,
            &mut scratch,
        )
    } else {
        rotate_hit(
            &reference,
            &mobile,
            config,
            cell,
            a_is_mobile,
            compositions_equal,
            &mut scratch,
        )
    };
    match searched {
        Ok(hit) if seeded => {
            let mut narrowed = config.clone();
            narrowed.refine = Refine::Once;
            finish(reference, mobile, &narrowed, cell, hit, &mut scratch)
        }
        Ok(hit) => finish(reference, mobile, config, cell, hit, &mut scratch),
        Err(AlignError::NoMatch)
            if config.guard != Guard::Off && same_order(&reference, &mobile) =>
        {
            input_order_match(&reference, &mobile, config, cell)
        }
        Err(error) => Err(error),
    }
}

/// Stop when every pair lies within `1e-8` of the cloud radius.
///
/// The bound is a fraction of `radius`, so a uniform scaling of both clouds
/// keeps the same correspondence. `magnitude` is the largest absolute
/// coordinate. A few units of roundoff at that magnitude are allowed,
/// because a cloud far from the origin loses digits when the local vectors
/// are formed.
fn exact_score(radius: f64, magnitude: f64) -> f64 {
    let relative = 1e-8 * radius.max(0.0);
    let roundoff = 8.0 * magnitude.abs() * f64::EPSILON;
    relative.max(roundoff)
}

fn max_abs(points: &[Point]) -> f64 {
    points
        .iter()
        .flatten()
        .fold(0.0_f64, |largest, value| largest.max(value.abs()))
}

/// Window for [`improves`], in the same frame as the scores.
///
/// `unit` is the larger cloud radius, or 1 when the search has already
/// divided both clouds by their radii. `magnitude` is the largest absolute
/// coordinate in that frame, so a few units of roundoff count as a tie.
#[derive(Clone, Copy)]
struct Tie {
    unit: f64,
    magnitude: f64,
}

fn length_unit(radius_ref: f64, radius_mob: f64) -> f64 {
    let radius = radius_ref.max(radius_mob);
    if radius.is_finite() && radius > 0.0 {
        radius
    } else {
        1.0
    }
}

fn search_tie(active: bool, radius_ref: f64, radius_mob: f64, magnitude: f64) -> Tie {
    if active {
        Tie {
            unit: 1.0,
            magnitude: magnitude / radius_ref,
        }
    } else {
        Tie {
            unit: length_unit(radius_ref, radius_mob),
            magnitude,
        }
    }
}

fn tie_tolerance(score: f64, tie: Tie) -> f64 {
    let relative = 1e-9 * (tie.unit + score.abs());
    let roundoff = 8.0 * tie.magnitude.abs() * f64::EPSILON;
    relative.max(roundoff)
}

const COLLINEAR: f64 = 1e-12;
/// Further bases used when [`MatchConfig::extra_frames`] is set.
const EXTRA_BASES: usize = 4;
/// Candidate pairs kept for every basis after the nearest successful one.
const EXTRA_KEPT: usize = 24;
/// Distinct poses refit by [`Search::Seeded`].
const SEEDED_KEEP: usize = 4;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Anchor {
    Centroid,
    Atom(usize),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Kind {
    Frame,
    Axis,
    Shift,
}

struct Cand {
    kind: Kind,
    a: Anchor,
    b: Anchor,
    a_first: usize,
    a_second: usize,
    b_first: usize,
    b_second: usize,
    mirror: bool,
    flip: bool,
    len_err: f64,
    ang_err: f64,
    basis: u8,
    species_rank: u8,
    serial: u32,
}

#[derive(Clone)]
struct Hit {
    correspondence: Correspondence,
    rotation: Matrix3,
    reflected: bool,
    scale: f64,
    mobile_center: Point,
    reference_center: Point,
    orientation: Orientation,
    evaluated: usize,
    score: f64,
    secondary: f64,
    ordinal: usize,
}

fn empty_match(parity: Parity) -> Match {
    let mut fit = Fit::identity();
    if parity == Parity::Improper {
        let rotation = reflection_fixing_axis([0.0, 0.0, 1.0]);
        fit.quaternion = quaternion_of_row(neg(rotation));
        fit.rotation = rotation;
        fit.reflected = true;
    }
    Match {
        fit,
        correspondence: Correspondence::default(),
        hausdorff: 0.0,
        evaluated: 0,
        source: MatchSource::Search,
    }
}

fn species_sides(reference: Option<&[u32]>, mobile: Option<&[u32]>) -> Result<(), AlignError> {
    if reference.is_some() == mobile.is_some() {
        Ok(())
    } else {
        Err(AlignError::Species)
    }
}

fn counts(species: Option<&[u32]>, len: usize) -> BTreeMap<u32, usize> {
    let mut counts = BTreeMap::new();
    match species {
        None => {
            counts.insert(0, len);
        }
        Some(species) => {
            for species in species {
                *counts.entry(*species).or_insert(0) += 1;
            }
        }
    }
    counts
}

fn compositions(
    reference: &Cloud<'_>,
    mobile: &Cloud<'_>,
    a_is_mobile: bool,
) -> Result<bool, AlignError> {
    let reference_counts = counts(reference.species(), reference.len());
    let mobile_counts = counts(mobile.species(), mobile.len());
    let (smaller, larger) = if a_is_mobile {
        (&mobile_counts, &reference_counts)
    } else {
        (&reference_counts, &mobile_counts)
    };
    for (species, count) in smaller {
        if *count > larger.get(species).copied().unwrap_or(0) {
            return Err(AlignError::Coverage);
        }
    }
    Ok(reference_counts == mobile_counts)
}

fn search_config(method: AssignMethod) -> AssignConfig {
    AssignConfig::new()
        .with_method(method)
        .with_cost(Cost::Euclidean)
        .with_solver(AssignSolver::ShortestPaths)
}

fn image_cell(cell: Option<Cell>, periodic: Periodic) -> Option<Cell> {
    match (cell, periodic) {
        (Some(_), Periodic::Ignore) | (None, _) => None,
        (Some(cell), _) => Some(cell),
    }
}

fn rotation_metric(cell: Option<Cell>, periodic: Periodic) -> Option<Cell> {
    match (cell, periodic) {
        (Some(cell), Periodic::Rotate) => Some(cell),
        _ => None,
    }
}

fn centroid_radius(points: &[Point]) -> (Point, f64) {
    if points.is_empty() {
        return ([0.0; 3], 0.0);
    }
    let scale = 1.0 / points.len() as f64;
    let mut center = [0.0; 3];
    for point in points {
        center = add(center, scale_point(*point, scale));
    }
    let mut squares = 0.0;
    for point in points {
        squares += dot(sub(*point, center), sub(*point, center));
    }
    (center, (squares * scale).sqrt())
}

fn centroid_of(points: &[Point]) -> Point {
    centroid_radius(points).0
}

fn scaled_points(points: &[Point], center: Point, radius: f64, active: bool) -> Vec<Point> {
    if !active {
        return points.to_vec();
    }
    points
        .iter()
        .map(|point| scale_point(sub(*point, center), 1.0 / radius))
        .collect()
}

fn original_anchor(points: &[Point], anchor: Anchor, center: Point) -> Point {
    match anchor {
        Anchor::Atom(index) => points[index],
        Anchor::Centroid => center,
    }
}

fn search_anchor(points: &[Point], anchor: Anchor) -> Point {
    match anchor {
        Anchor::Atom(index) => points[index],
        Anchor::Centroid => centroid_of(points),
    }
}

fn locals(space: &[Point], original: &[Point], anchor: Anchor, metric: Option<Cell>) -> Vec<Point> {
    let mut out = Vec::new();
    fill_locals(&mut out, space, original, anchor, metric);
    out
}

fn fill_locals(
    out: &mut Vec<Point>,
    space: &[Point],
    original: &[Point],
    anchor: Anchor,
    metric: Option<Cell>,
) {
    out.clear();
    if let Some(cell) = metric {
        let origin = original_anchor(original, anchor, centroid_of(original));
        out.extend(
            original
                .iter()
                .map(|point| cell.displacement(origin, *point)),
        );
    } else {
        let origin = search_anchor(space, anchor);
        out.extend(space.iter().map(|point| sub(*point, origin)));
    }
}

#[derive(Default)]
struct FrameBuf {
    local_a: Vec<Point>,
    local_b: Vec<Point>,
    placed: Vec<Point>,
    anchors: Option<(Anchor, Anchor)>,
}

fn atom_list(indices: &[usize], len: usize) -> Result<Vec<Anchor>, AlignError> {
    let mut anchors = Vec::new();
    for &index in indices {
        if index >= len {
            return Err(AlignError::Config("anchors"));
        }
        let anchor = Anchor::Atom(index);
        if !anchors.contains(&anchor) {
            anchors.push(anchor);
        }
    }
    Ok(anchors)
}

fn species_atoms(species: Option<&[u32]>, wanted: u32, len: usize) -> Vec<Anchor> {
    match species {
        None => (0..len).map(Anchor::Atom).collect(),
        Some(species) => species
            .iter()
            .enumerate()
            .filter(|(_, species)| **species == wanted)
            .map(|(index, _)| Anchor::Atom(index))
            .collect(),
    }
}

fn same_species(
    left: Option<&[u32]>,
    left_index: usize,
    right: Option<&[u32]>,
    right_index: usize,
) -> bool {
    match (left, right) {
        (Some(left), Some(right)) => left[left_index] == right[right_index],
        _ => true,
    }
}

fn anchor_pairs(
    anchors: &Anchors,
    a_is_mobile: bool,
    reference: &Cloud<'_>,
    mobile: &Cloud<'_>,
    space_ref: &[Point],
    space_mob: &[Point],
    compositions_equal: bool,
) -> Result<Vec<(Anchor, Anchor)>, AlignError> {
    if matches!(anchors, Anchors::Centroid) {
        return Ok(vec![(Anchor::Centroid, Anchor::Centroid)]);
    }
    let (a_points, b_len, a_species, b_species, a_user, b_user) = if a_is_mobile {
        let (a_user, b_user) = user_anchors(anchors, true);
        (
            space_mob,
            reference.len(),
            mobile.species(),
            reference.species(),
            a_user,
            b_user,
        )
    } else {
        let (a_user, b_user) = user_anchors(anchors, false);
        (
            space_ref,
            mobile.len(),
            reference.species(),
            mobile.species(),
            a_user,
            b_user,
        )
    };
    let a_len = a_points.len();
    let a_anchors = if let Some(list) = a_user {
        atom_list(list, a_len)?
    } else if compositions_equal {
        vec![Anchor::Centroid]
    } else {
        vec![Anchor::Atom(nearest_atom(a_points))]
    };
    let mut pairs = Vec::new();
    for anchor_a in a_anchors {
        let anchors_b = if let Some(list) = b_user {
            atom_list(list, b_len)?
        } else if matches!(anchor_a, Anchor::Centroid) || compositions_equal {
            vec![Anchor::Centroid]
        } else {
            let Anchor::Atom(index) = anchor_a else {
                unreachable!("centroid anchors are handled above");
            };
            let species = a_species.map(|species| species[index]).unwrap_or(0);
            species_atoms(b_species, species, b_len)
        };
        for anchor_b in anchors_b {
            if let (Anchor::Atom(left), Anchor::Atom(right)) = (anchor_a, anchor_b)
                && !same_species(a_species, left, b_species, right)
            {
                continue;
            }
            pairs.push((anchor_a, anchor_b));
        }
    }
    Ok(pairs)
}

fn user_anchors(anchors: &Anchors, a_is_mobile: bool) -> (Option<&[usize]>, Option<&[usize]>) {
    let Anchors::Atoms { reference, mobile } = anchors else {
        return (None, None);
    };
    let reference = (!reference.is_empty()).then_some(reference.as_slice());
    let mobile = (!mobile.is_empty()).then_some(mobile.as_slice());
    if a_is_mobile {
        (mobile, reference)
    } else {
        (reference, mobile)
    }
}

fn nearest_atom(points: &[Point]) -> usize {
    let center = centroid_of(points);
    let mut best = 0usize;
    let mut best_distance = f64::INFINITY;
    for (index, point) in points.iter().enumerate() {
        let distance = dot(sub(*point, center), sub(*point, center));
        if distance < best_distance {
            best_distance = distance;
            best = index;
        }
    }
    best
}

fn rotate_hit(
    reference: &Cloud<'_>,
    mobile: &Cloud<'_>,
    config: &MatchConfig,
    cell: Option<Cell>,
    a_is_mobile: bool,
    compositions_equal: bool,
    scratch: &mut AssignScratch,
) -> Result<Hit, AlignError> {
    let keep = if config.search == Search::Seeded {
        SEEDED_KEEP
    } else {
        1
    };
    let metric = rotation_metric(cell, config.fit.periodic);
    let (center_ref, radius_ref) = centroid_radius(reference.positions());
    let (center_mob, radius_mob) = centroid_radius(mobile.positions());
    let active = config.fit.scale != Scale::Fixed
        && metric.is_none()
        && radius_ref > 0.0
        && radius_mob > 0.0;
    let space_ref = scaled_points(reference.positions(), center_ref, radius_ref, active);
    let space_mob = scaled_points(mobile.positions(), center_mob, radius_mob, active);
    let pairs = anchor_pairs(
        &config.anchors,
        a_is_mobile,
        reference,
        mobile,
        &space_ref,
        &space_mob,
        compositions_equal,
    )?;
    let (space_a, space_b, species_a, species_b, original_a, original_b) = if a_is_mobile {
        (
            space_mob.as_slice(),
            space_ref.as_slice(),
            mobile.species(),
            reference.species(),
            mobile.positions(),
            reference.positions(),
        )
    } else {
        (
            space_ref.as_slice(),
            space_mob.as_slice(),
            reference.species(),
            mobile.species(),
            reference.positions(),
            mobile.positions(),
        )
    };
    let mut candidates = Vec::new();
    let mut serial = 0u32;
    for (anchor_a, anchor_b) in &pairs {
        let local_a = locals(space_a, original_a, *anchor_a, metric);
        let local_b = locals(space_b, original_b, *anchor_b, metric);
        push_candidates(
            &mut candidates,
            *anchor_a,
            *anchor_b,
            &local_a,
            &local_b,
            species_a,
            species_b,
            config.kmax,
            config.fit.parity,
            config.extra_frames,
            &mut serial,
        );
    }
    if candidates.is_empty() && keep <= 1 {
        return Err(AlignError::NoMatch);
    }
    candidates.sort_by(|left, right| {
        left.basis
            .cmp(&right.basis)
            .then(left.species_rank.cmp(&right.species_rank))
            .then(left.len_err.total_cmp(&right.len_err))
            .then(left.ang_err.total_cmp(&right.ang_err))
            .then(left.serial.cmp(&right.serial))
    });
    let mut seed = if keep > 1 {
        let mut local = config.clone();
        local.assignment = AssignMethod::Optimal;
        match local_hit(reference, mobile, &local, cell, scratch) {
            Ok(hit) => Some(hit),
            Err(AlignError::NoMatch) => None,
            Err(error) => return Err(error),
        }
    } else {
        None
    };
    let mut best: Option<Hit> = None;
    let mut kept: Vec<Hit> = Vec::new();
    let mut frames = FrameBuf::default();
    let mut evaluated = 0usize;
    let magnitude = max_abs(reference.positions()).max(max_abs(mobile.positions()));
    let tie = search_tie(active, radius_ref, radius_mob, magnitude);
    let exact = if active {
        exact_score(1.0, tie.magnitude)
    } else {
        exact_score(radius_ref.max(radius_mob), magnitude)
    };
    // The local seed is scored on the original coordinates. Candidate scores
    // are in the scaled frame, so the seed enters that frame here.
    if active && let Some(hit) = seed.as_mut() {
        hit.score /= radius_ref;
        hit.secondary /= radius_ref;
    }
    for (ordinal, candidate) in candidates.iter().enumerate() {
        if config.budget.is_some_and(|budget| evaluated >= budget) {
            break;
        }
        if let Some(hit) = &best {
            if config.accept.is_some_and(|accept| hit.score <= accept) {
                break;
            }
            if exact_hit(hit, config.fit.parity, exact) {
                break;
            }
        }
        evaluated += 1;
        let ceiling = if keep > 1 && kept.len() >= keep {
            score_ceiling(config.score, kept[worst_index(&kept, tie)].score)
        } else if keep > 1 {
            Ceiling::Off
        } else {
            match best.as_ref().map(|hit| (config.score, hit.score)) {
                None => Ceiling::Off,
                Some((Score::Hausdorff, score)) => Ceiling::Hausdorff(score),
                Some((Score::Rmsd, score)) => Ceiling::Rmsd(score),
            }
        };
        let Some(mut hit) = score_candidate(
            candidate,
            reference,
            mobile,
            space_a,
            space_b,
            original_a,
            original_b,
            center_ref,
            center_mob,
            a_is_mobile,
            metric,
            config,
            ceiling,
            scratch,
            &mut frames,
        )?
        else {
            continue;
        };
        hit.ordinal = ordinal;
        if keep > 1 {
            consider(&mut kept, hit.clone(), keep, tie);
        }
        let replace = best
            .as_ref()
            .is_none_or(|current| improves(&hit, current, tie));
        if replace {
            best = Some(hit);
        }
    }
    if keep > 1 {
        if let Some(seed) = seed
            && !kept.iter().any(|hit| same_pairs(hit, &seed))
        {
            if kept.len() >= keep {
                let worst = worst_index(&kept, tie);
                kept.remove(worst);
            }
            kept.push(seed);
            evaluated += 1;
        }
        if kept.is_empty() {
            return Err(AlignError::NoMatch);
        }
        let mut chosen = polish_kept(reference, mobile, config, cell, &kept, scratch, tie)?;
        chosen.evaluated = evaluated;
        chosen.scale = if active { radius_ref / radius_mob } else { 1.0 };
        return Ok(chosen);
    }
    let mut best = best.ok_or(AlignError::NoMatch)?;
    best.evaluated = evaluated;
    best.scale = if active { radius_ref / radius_mob } else { 1.0 };
    Ok(best)
}

fn score_ceiling(score: Score, value: f64) -> Ceiling {
    match score {
        Score::Hausdorff => Ceiling::Hausdorff(value),
        Score::Rmsd => Ceiling::Rmsd(value),
    }
}

fn same_pairs(left: &Hit, right: &Hit) -> bool {
    left.correspondence.reference == right.correspondence.reference
        && left.correspondence.mobile == right.correspondence.mobile
}

fn worst_index(kept: &[Hit], tie: Tie) -> usize {
    let mut index = 0;
    for (slot, hit) in kept.iter().enumerate().skip(1) {
        if improves(&kept[index], hit, tie) {
            index = slot;
        }
    }
    index
}

fn consider(kept: &mut Vec<Hit>, hit: Hit, limit: usize, tie: Tie) {
    if let Some(slot) = kept.iter().position(|old| same_pairs(old, &hit)) {
        if improves(&hit, &kept[slot], tie) {
            kept[slot] = hit;
        }
        return;
    }
    if kept.len() < limit {
        kept.push(hit);
        return;
    }
    let worst = worst_index(kept, tie);
    if improves(&hit, &kept[worst], tie) {
        kept[worst] = hit;
    }
}

fn polish_kept(
    reference: &Cloud<'_>,
    mobile: &Cloud<'_>,
    config: &MatchConfig,
    cell: Option<Cell>,
    pool: &[Hit],
    scratch: &mut AssignScratch,
    tie: Tie,
) -> Result<Hit, AlignError> {
    let mut ordered: Vec<Hit> = pool.to_vec();
    ordered.sort_by(|left, right| {
        if improves(left, right, tie) {
            Ordering::Less
        } else if improves(right, left, tie) {
            Ordering::Greater
        } else {
            Ordering::Equal
        }
    });
    let mut winner: Option<(f64, Hit)> = None;
    for hit in ordered {
        let (rmsd, correspondence) = polish_one(reference, mobile, config, cell, &hit, scratch)?;
        let replace = winner
            .as_ref()
            .is_none_or(|(best_rmsd, _)| rmsd < *best_rmsd);
        if replace {
            let mut chosen = hit;
            chosen.correspondence = correspondence;
            winner = Some((rmsd, chosen));
        }
    }
    winner.map(|(_, hit)| hit).ok_or(AlignError::NoMatch)
}

fn polish_one(
    reference: &Cloud<'_>,
    mobile: &Cloud<'_>,
    config: &MatchConfig,
    cell: Option<Cell>,
    hit: &Hit,
    scratch: &mut AssignScratch,
) -> Result<(f64, Correspondence), AlignError> {
    let mut correspondence = hit.correspondence.clone();
    let mut fit = refit(
        reference,
        mobile,
        &correspondence,
        &config.fit,
        hit.reflected,
        cell,
    )?;
    let mut cfg = config.fit;
    cfg.parity = if hit.reflected {
        Parity::Improper
    } else {
        Parity::Proper
    };
    let optimal = AssignConfig::new()
        .with_method(AssignMethod::Optimal)
        .with_cost(Cost::Squared)
        .with_solver(AssignSolver::ShortestPaths);
    let rounds = match config.refine {
        Refine::Alternate { rounds } => rounds,
        Refine::Once => 0,
        Refine::None => return Err(AlignError::Config("refine")),
    };
    for _ in 0..rounds {
        let placed: Vec<Point> = mobile
            .positions()
            .iter()
            .copied()
            .map(|point| fit.apply(point))
            .collect();
        let metric = image_cell(cell, config.fit.periodic);
        let Some(next) = assign_clouds(
            reference.positions(),
            &placed,
            reference.species(),
            mobile.species(),
            metric,
            &optimal,
            Ceiling::Off,
            scratch,
        )?
        else {
            break;
        };
        let trial = call_fit(reference, mobile, &next, &cfg, cell)?;
        if trial.rmsd.total_cmp(&fit.rmsd) != Ordering::Less {
            break;
        }
        fit = trial;
        correspondence = next;
    }
    Ok((fit.rmsd, correspondence))
}

fn translate_hit(
    reference: &Cloud<'_>,
    mobile: &Cloud<'_>,
    config: &MatchConfig,
    cell: Option<Cell>,
    a_is_mobile: bool,
    compositions_equal: bool,
    scratch: &mut AssignScratch,
) -> Result<Hit, AlignError> {
    let pairs = anchor_pairs(
        &config.anchors,
        a_is_mobile,
        reference,
        mobile,
        reference.positions(),
        mobile.positions(),
        compositions_equal,
    )?;
    if pairs.is_empty() {
        return Err(AlignError::NoMatch);
    }
    let (center_ref, radius_ref) = centroid_radius(reference.positions());
    let (center_mob, radius_mob) = centroid_radius(mobile.positions());
    let magnitude = max_abs(reference.positions()).max(max_abs(mobile.positions()));
    let tie = search_tie(false, radius_ref, radius_mob, magnitude);
    let exact = exact_score(radius_ref.max(radius_mob), magnitude);
    let mut best: Option<Hit> = None;
    let mut evaluated = 0usize;
    for (ordinal, (anchor_a, anchor_b)) in pairs.iter().enumerate() {
        if config.budget.is_some_and(|budget| evaluated >= budget) {
            break;
        }
        if let Some(hit) = &best
            && (config.accept.is_some_and(|accept| hit.score <= accept)
                || exact_hit(hit, config.fit.parity, exact))
        {
            break;
        }
        evaluated += 1;
        let anchor_ref = if a_is_mobile {
            original_anchor(reference.positions(), *anchor_b, center_ref)
        } else {
            original_anchor(reference.positions(), *anchor_a, center_ref)
        };
        let anchor_mob = if a_is_mobile {
            original_anchor(mobile.positions(), *anchor_a, center_mob)
        } else {
            original_anchor(mobile.positions(), *anchor_b, center_mob)
        };
        let shift = match cell {
            Some(cell) => cell.displacement(anchor_mob, anchor_ref),
            None => sub(anchor_ref, anchor_mob),
        };
        let placed: Vec<Point> = mobile
            .positions()
            .iter()
            .map(|point| add(*point, shift))
            .collect();
        let ceiling = match best.as_ref().map(|hit| (config.score, hit.score)) {
            None => Ceiling::Off,
            Some((Score::Hausdorff, score)) => Ceiling::Hausdorff(score),
            Some((Score::Rmsd, score)) => Ceiling::Rmsd(score),
        };
        let Some(correspondence) = assign_clouds(
            reference.positions(),
            &placed,
            reference.species(),
            mobile.species(),
            cell,
            &search_config(config.assignment),
            ceiling,
            scratch,
        )?
        else {
            continue;
        };
        // Improper translations are refused before this search.
        let rotation = fit::IDENTITY;
        let reflected = false;
        let hit = Hit {
            score: score_of(&correspondence, config.score),
            secondary: correspondence.rmsd(),
            correspondence,
            rotation,
            reflected,
            scale: 1.0,
            mobile_center: anchor_mob,
            reference_center: add(anchor_mob, shift),
            orientation: Orientation::Fixed,
            evaluated,
            ordinal,
        };
        if best
            .as_ref()
            .is_none_or(|current| improves(&hit, current, tie))
        {
            best = Some(hit);
        }
    }
    let mut best = best.ok_or(AlignError::NoMatch)?;
    best.evaluated = evaluated;
    Ok(best)
}

fn local_hit(
    reference: &Cloud<'_>,
    mobile: &Cloud<'_>,
    config: &MatchConfig,
    cell: Option<Cell>,
    scratch: &mut AssignScratch,
) -> Result<Hit, AlignError> {
    let metric = image_cell(cell, config.fit.periodic);
    let Some(correspondence) = assign_clouds(
        reference.positions(),
        mobile.positions(),
        reference.species(),
        mobile.species(),
        metric,
        &search_config(config.assignment),
        Ceiling::Off,
        scratch,
    )?
    else {
        return Err(AlignError::NoMatch);
    };
    let (rotation, reflected) = improper_pose(config.fit.parity);
    Ok(Hit {
        score: score_of(&correspondence, config.score),
        secondary: correspondence.rmsd(),
        correspondence,
        rotation,
        reflected,
        scale: 1.0,
        mobile_center: [0.0; 3],
        reference_center: [0.0; 3],
        orientation: Orientation::Fixed,
        evaluated: 0,
        ordinal: 0,
    })
}

#[allow(clippy::too_many_arguments)]
fn push_candidates(
    out: &mut Vec<Cand>,
    anchor_a: Anchor,
    anchor_b: Anchor,
    local_a: &[Point],
    local_b: &[Point],
    species_a: Option<&[u32]>,
    species_b: Option<&[u32]>,
    kmax: f64,
    parity: Parity,
    extra_frames: bool,
    serial: &mut u32,
) {
    let mut rels = Vec::new();
    for (index, vector) in local_a.iter().copied().enumerate() {
        if matches!(anchor_a, Anchor::Atom(anchor) if anchor == index) {
            continue;
        }
        let distance = norm(vector);
        if distance > 0.0 {
            rels.push((distance, index, vector));
        }
    }
    let span = rels
        .iter()
        .fold(0.0_f64, |largest, item| largest.max(item.0));
    let floor = span * 1e-15;
    rels.retain(|item| item.0 > floor);
    rels.sort_by(|left, right| left.0.total_cmp(&right.0).then(left.1.cmp(&right.1)));
    let mut kept = 0usize;
    let limit = if extra_frames { EXTRA_BASES } else { 1 };
    for index_i in 0..rels.len() {
        for index_j in (index_i + 1)..rels.len() {
            if !noncollinear(rels[index_i].2, rels[index_j].2) {
                continue;
            }
            let produced = push_basis(
                out,
                anchor_a,
                anchor_b,
                &rels,
                index_i,
                index_j,
                local_b,
                species_a,
                species_b,
                kmax,
                parity,
                kept,
                extra_frames,
                serial,
            );
            if !produced {
                continue;
            }
            kept += 1;
            if kept == limit {
                return;
            }
        }
    }
    if kept > 0 {
        return;
    }
    if let Some((distance, a_first, _)) = rels.first().copied() {
        let cutoff = kmax * distance;
        for (b_first, _) in within_cutoff(local_b, anchor_b, cutoff) {
            let len_err = (norm(local_b[b_first]) - distance).abs();
            push_one(
                out,
                anchor_a,
                anchor_b,
                a_first,
                usize::MAX,
                b_first,
                usize::MAX,
                false,
                false,
                Kind::Axis,
                len_err,
                0.0,
                serial,
            );
            push_one(
                out,
                anchor_a,
                anchor_b,
                a_first,
                usize::MAX,
                b_first,
                usize::MAX,
                false,
                true,
                Kind::Axis,
                len_err,
                1.0,
                serial,
            );
        }
        return;
    }
    push_one(
        out,
        anchor_a,
        anchor_b,
        usize::MAX,
        usize::MAX,
        usize::MAX,
        usize::MAX,
        false,
        false,
        Kind::Shift,
        0.0,
        0.0,
        serial,
    );
}

#[allow(clippy::too_many_arguments)]
fn push_basis(
    out: &mut Vec<Cand>,
    anchor_a: Anchor,
    anchor_b: Anchor,
    rels: &[(f64, usize, Point)],
    index_i: usize,
    index_j: usize,
    local_b: &[Point],
    species_a: Option<&[u32]>,
    species_b: Option<&[u32]>,
    kmax: f64,
    parity: Parity,
    rank: usize,
    extra_frames: bool,
    serial: &mut u32,
) -> bool {
    let (_, a_first, v1) = rels[index_i];
    let (_, a_second, v2) = rels[index_j];
    let longer = rels[index_i].0.max(rels[index_j].0);
    let cutoff = kmax * longer;
    let cos_a = dot(
        scale_point(v1, 1.0 / rels[index_i].0),
        scale_point(v2, 1.0 / rels[index_j].0),
    );
    let pool = within_cutoff(local_b, anchor_b, cutoff);
    let mut drafts = Vec::new();
    for (b_first, vb1) in &pool {
        for (b_second, vb2) in &pool {
            if b_first == b_second || !noncollinear(*vb1, *vb2) {
                continue;
            }
            let len_err =
                (norm(*vb1) - rels[index_i].0).abs() + (norm(*vb2) - rels[index_j].0).abs();
            let cos_b = dot(unit_or_zero(*vb1), unit_or_zero(*vb2));
            let same = same_species(species_a, a_first, species_b, *b_first)
                && same_species(species_a, a_second, species_b, *b_second);
            drafts.push((
                *b_first,
                *b_second,
                len_err,
                (cos_b - cos_a).abs(),
                if same { 0u8 } else { 1u8 },
            ));
        }
    }
    if drafts.is_empty() {
        return false;
    }
    if extra_frames && rank > 0 {
        drafts.sort_by(|left, right| {
            (left.2 / longer)
                .total_cmp(&(right.2 / longer))
                .then(left.3.total_cmp(&right.3))
                .then(left.4.cmp(&right.4))
                .then(left.0.cmp(&right.0))
                .then(left.1.cmp(&right.1))
        });
        drafts.truncate(EXTRA_KEPT);
    }
    for (b_first, b_second, len_err, ang_err, species_rank) in drafts {
        let start = out.len();
        if parity != Parity::Improper {
            push_one(
                out,
                anchor_a,
                anchor_b,
                a_first,
                a_second,
                b_first,
                b_second,
                false,
                false,
                Kind::Frame,
                len_err,
                ang_err,
                serial,
            );
        }
        if parity != Parity::Proper {
            push_one(
                out,
                anchor_a,
                anchor_b,
                a_first,
                a_second,
                b_first,
                b_second,
                true,
                false,
                Kind::Frame,
                len_err,
                ang_err,
                serial,
            );
        }
        for candidate in &mut out[start..] {
            candidate.basis = rank as u8;
            candidate.species_rank = species_rank;
        }
    }
    true
}

fn within_cutoff(local: &[Point], anchor: Anchor, cutoff: f64) -> Vec<(usize, Point)> {
    local
        .iter()
        .copied()
        .enumerate()
        .filter(|(index, vector)| {
            !matches!(anchor, Anchor::Atom(anchor) if anchor == *index)
                && norm(*vector) <= cutoff
                && norm(*vector) > cutoff * 1e-15
        })
        .collect()
}

#[allow(clippy::too_many_arguments)]
fn push_one(
    out: &mut Vec<Cand>,
    a: Anchor,
    b: Anchor,
    a_first: usize,
    a_second: usize,
    b_first: usize,
    b_second: usize,
    mirror: bool,
    flip: bool,
    kind: Kind,
    len_err: f64,
    ang_err: f64,
    serial: &mut u32,
) {
    out.push(Cand {
        kind,
        a,
        b,
        a_first,
        a_second,
        b_first,
        b_second,
        mirror,
        flip,
        len_err,
        ang_err,
        basis: 0,
        species_rank: 0,
        serial: *serial,
    });
    *serial += 1;
}

#[allow(clippy::too_many_arguments)]
fn score_candidate(
    candidate: &Cand,
    reference: &Cloud<'_>,
    mobile: &Cloud<'_>,
    space_a: &[Point],
    space_b: &[Point],
    original_a: &[Point],
    original_b: &[Point],
    center_ref: Point,
    center_mob: Point,
    a_is_mobile: bool,
    metric: Option<Cell>,
    config: &MatchConfig,
    ceiling: Ceiling,
    scratch: &mut AssignScratch,
    frames: &mut FrameBuf,
) -> Result<Option<Hit>, AlignError> {
    let anchors = (candidate.a, candidate.b);
    if frames.anchors != Some(anchors) {
        fill_locals(
            &mut frames.local_a,
            space_a,
            original_a,
            candidate.a,
            metric,
        );
        fill_locals(
            &mut frames.local_b,
            space_b,
            original_b,
            candidate.b,
            metric,
        );
        frames.anchors = Some(anchors);
    }
    let Some((rotation_ab, reflected)) =
        candidate_rotation(candidate, &frames.local_a, &frames.local_b)
    else {
        return Ok(None);
    };
    let axis = if candidate.kind == Kind::Axis {
        Some(if a_is_mobile {
            frames.local_b[candidate.b_first]
        } else {
            frames.local_a[candidate.a_first]
        })
    } else {
        None
    };
    let rotation = if a_is_mobile {
        rotation_ab
    } else {
        transpose(rotation_ab)
    };
    let mobile_axis = if candidate.kind == Kind::Axis {
        let index = if a_is_mobile {
            candidate.a_first
        } else {
            candidate.b_first
        };
        let local = if a_is_mobile {
            frames.local_a.as_slice()
        } else {
            frames.local_b.as_slice()
        };
        local.get(index).copied()
    } else {
        None
    };
    let (rotation, reflected) =
        enforce_improper(rotation, reflected, config.fit.parity, mobile_axis);
    let mobile_len = if a_is_mobile {
        frames.local_a.len()
    } else {
        frames.local_b.len()
    };
    frames.placed.clear();
    frames.placed.reserve(mobile_len);
    for index in 0..mobile_len {
        let point = if a_is_mobile {
            frames.local_a[index]
        } else {
            frames.local_b[index]
        };
        frames.placed.push(row_mul(point, rotation));
    }
    let (local_reference, placed) = if a_is_mobile {
        (frames.local_b.as_slice(), frames.placed.as_slice())
    } else {
        (frames.local_a.as_slice(), frames.placed.as_slice())
    };
    let Some(correspondence) = assign_clouds(
        local_reference,
        placed,
        reference.species(),
        mobile.species(),
        None,
        &search_config(config.assignment),
        ceiling,
        scratch,
    )?
    else {
        return Ok(None);
    };
    let (anchor_a, anchor_b) = (
        original_anchor(
            original_a,
            candidate.a,
            if a_is_mobile { center_mob } else { center_ref },
        ),
        original_anchor(
            original_b,
            candidate.b,
            if a_is_mobile { center_ref } else { center_mob },
        ),
    );
    let (mobile_center, reference_center) = if a_is_mobile {
        (anchor_a, anchor_b)
    } else {
        (anchor_b, anchor_a)
    };
    let orientation = match candidate.kind {
        Kind::Frame => Orientation::Determined,
        Kind::Shift => Orientation::Fixed,
        Kind::Axis => Orientation::Axis(unit_or_zero(axis.unwrap_or([0.0, 0.0, 1.0]))),
    };
    Ok(Some(Hit {
        score: score_of(&correspondence, config.score),
        secondary: correspondence.rmsd(),
        correspondence,
        rotation,
        reflected,
        scale: 1.0,
        mobile_center,
        reference_center,
        orientation,
        evaluated: 0,
        ordinal: 0,
    }))
}

fn exact_hit(hit: &Hit, parity: Parity, exact: f64) -> bool {
    hit.score <= exact
        && match parity {
            Parity::Improper => hit.reflected,
            Parity::Proper | Parity::Either => !hit.reflected,
        }
}

/// A proper pose becomes a reflection when the caller asked for one.
fn improper_pose(parity: Parity) -> (Matrix3, bool) {
    if parity == Parity::Improper {
        (reflection_fixing_axis([0.0, 0.0, 1.0]), true)
    } else {
        (fit::IDENTITY, false)
    }
}

/// An axis or a shift has no mirror frame. `Parity::Improper` still needs a
/// reflection, and the reflection has to leave the aligned axis in place.
fn enforce_improper(
    rotation: Matrix3,
    reflected: bool,
    parity: Parity,
    mobile_axis: Option<Point>,
) -> (Matrix3, bool) {
    if parity != Parity::Improper || reflected {
        return (rotation, reflected);
    }
    let target = mobile_axis
        .and_then(unit)
        .map(|vector| row_mul(vector, rotation));
    (improper_preserving(rotation, target), true)
}

/// `R` times a reflection that fixes `target`, or a fixed reflection.
fn improper_preserving(rotation: Matrix3, target: Option<Point>) -> Matrix3 {
    let axis = target.and_then(unit).unwrap_or([0.0, 0.0, 1.0]);
    matmul(rotation, reflection_fixing_axis(axis))
}

/// Reflection through a plane that contains `axis`.
fn reflection_fixing_axis(axis: Point) -> Matrix3 {
    let normal = perpendicular(axis);
    let mut mirror = fit::IDENTITY;
    for row in 0..3 {
        for column in 0..3 {
            mirror[row][column] -= 2.0 * normal[row] * normal[column];
        }
    }
    mirror
}

fn candidate_rotation(
    candidate: &Cand,
    local_a: &[Point],
    local_b: &[Point],
) -> Option<(Matrix3, bool)> {
    match candidate.kind {
        Kind::Shift => Some((fit::IDENTITY, false)),
        Kind::Axis => {
            let mut target = unit(local_b[candidate.b_first])?;
            if candidate.flip {
                target = scale_point(target, -1.0);
            }
            let source = unit(local_a[candidate.a_first])?;
            Some((rotation_mapping_unit(source, target), false))
        }
        Kind::Frame => {
            let left = orthonormal(
                local_a[candidate.a_first],
                local_a[candidate.a_second],
                false,
            )?;
            let right = orthonormal(
                local_b[candidate.b_first],
                local_b[candidate.b_second],
                candidate.mirror,
            )?;
            Some((rotation_between(left, right), candidate.mirror))
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn assign_clouds(
    reference: &[Point],
    mobile: &[Point],
    reference_species: Option<&[u32]>,
    mobile_species: Option<&[u32]>,
    cell: Option<Cell>,
    config: &AssignConfig,
    ceiling: Ceiling,
    scratch: &mut AssignScratch,
) -> Result<Option<Correspondence>, AlignError> {
    let mut left = Cloud::new(reference);
    let mut right = Cloud::new(mobile);
    if let (Some(reference_species), Some(mobile_species)) = (reference_species, mobile_species) {
        left = left.with_species(reference_species);
        right = right.with_species(mobile_species);
    }
    if let Some(cell) = cell {
        left = left.with_cell(cell);
    }
    match assign_in(&left, &right, config, ceiling, scratch) {
        Ok(AssignHit::Found(correspondence)) => Ok(Some(correspondence)),
        Ok(AssignHit::Pruned) | Err(AlignError::NoMatch) => Ok(None),
        Err(error) => Err(error),
    }
}

fn score_of(correspondence: &Correspondence, score: Score) -> f64 {
    match score {
        Score::Hausdorff => correspondence.hausdorff(),
        Score::Rmsd => correspondence.rmsd(),
    }
}

/// A lower score wins. Scores within `1e-9` of the larger radius tie.
///
/// The secondary RMSD is a length in the same frame and uses this window.
/// A few units of roundoff at the coordinate magnitude count as a tie too.
/// A uniform scaling of both clouds keeps the same winner.
fn improves(hit: &Hit, best: &Hit, tie: Tie) -> bool {
    let tolerance = tie_tolerance(best.score, tie);
    let gap = best.score - hit.score;
    if gap > tolerance {
        return true;
    }
    if gap < -tolerance {
        return false;
    }
    let secondary = best.secondary - hit.secondary;
    if secondary > tolerance {
        return true;
    }
    if secondary < -tolerance {
        return false;
    }
    if hit.reflected != best.reflected {
        return !hit.reflected;
    }
    hit.ordinal < best.ordinal
}

fn finish(
    reference: Cloud<'_>,
    mobile: Cloud<'_>,
    config: &MatchConfig,
    cell: Option<Cell>,
    hit: Hit,
    scratch: &mut AssignScratch,
) -> Result<Match, AlignError> {
    let evaluated = hit.evaluated;
    let reflected = hit.reflected;
    let mut fit = pose_fit(&hit);
    let mut correspondence = hit.correspondence;
    let mut source = MatchSource::Search;
    match config.refine {
        Refine::None => {
            rewrite_distances(
                &reference,
                &mobile,
                &mut correspondence,
                &fit,
                cell,
                config.fit.periodic,
            );
            fit.rmsd = unweighted_rmsd(&correspondence.distances);
        }
        Refine::Once => {
            fit = refit(
                &reference,
                &mobile,
                &correspondence,
                &config.fit,
                reflected,
                cell,
            )?;
            rewrite_distances(
                &reference,
                &mobile,
                &mut correspondence,
                &fit,
                cell,
                config.fit.periodic,
            );
        }
        Refine::Alternate { rounds } => {
            fit = refit(
                &reference,
                &mobile,
                &correspondence,
                &config.fit,
                reflected,
                cell,
            )?;
            rewrite_distances(
                &reference,
                &mobile,
                &mut correspondence,
                &fit,
                cell,
                config.fit.periodic,
            );
            let mut cfg = config.fit;
            cfg.parity = if reflected {
                Parity::Improper
            } else {
                Parity::Proper
            };
            let optimal = AssignConfig::new()
                .with_method(AssignMethod::Optimal)
                .with_cost(Cost::Squared)
                .with_solver(AssignSolver::ShortestPaths);
            for _ in 0..rounds {
                let placed: Vec<Point> = mobile
                    .positions()
                    .iter()
                    .copied()
                    .map(|point| fit.apply(point))
                    .collect();
                let metric = image_cell(cell, config.fit.periodic);
                let Some(next) = assign_clouds(
                    reference.positions(),
                    &placed,
                    reference.species(),
                    mobile.species(),
                    metric,
                    &optimal,
                    Ceiling::Off,
                    scratch,
                )?
                else {
                    break;
                };
                let trial = call_fit(&reference, &mobile, &next, &cfg, cell)?;
                if trial.rmsd.total_cmp(&fit.rmsd) != Ordering::Less {
                    break;
                }
                fit = trial;
                correspondence = next;
                rewrite_distances(
                    &reference,
                    &mobile,
                    &mut correspondence,
                    &fit,
                    cell,
                    config.fit.periodic,
                );
            }
        }
    }
    if config.guard == Guard::FixedOrder && same_order(&reference, &mobile) {
        let identity = identity_correspondence(reference.len());
        let trial = call_fit(&reference, &mobile, &identity, &config.fit, cell)?;
        if trial.rmsd < fit.rmsd {
            fit = trial;
            correspondence = identity;
            rewrite_distances(
                &reference,
                &mobile,
                &mut correspondence,
                &fit,
                cell,
                config.fit.periodic,
            );
            source = MatchSource::FixedOrder;
        }
    }
    let hausdorff = correspondence.hausdorff();
    Ok(Match {
        fit,
        correspondence,
        hausdorff,
        evaluated,
        source,
    })
}

fn same_order(reference: &Cloud<'_>, mobile: &Cloud<'_>) -> bool {
    reference.len() == mobile.len() && reference.species() == mobile.species()
}

fn input_order_match(
    reference: &Cloud<'_>,
    mobile: &Cloud<'_>,
    config: &MatchConfig,
    cell: Option<Cell>,
) -> Result<Match, AlignError> {
    let identity = identity_correspondence(reference.len());
    let fit = call_fit(reference, mobile, &identity, &config.fit, cell)?;
    let mut correspondence = identity;
    rewrite_distances(
        reference,
        mobile,
        &mut correspondence,
        &fit,
        cell,
        config.fit.periodic,
    );
    let hausdorff = correspondence.hausdorff();
    Ok(Match {
        fit,
        correspondence,
        hausdorff,
        evaluated: 0,
        source: MatchSource::FixedOrder,
    })
}

fn identity_correspondence(len: usize) -> Correspondence {
    Correspondence {
        reference: (0..len).collect(),
        mobile: (0..len).collect(),
        distances: vec![0.0; len],
        total: 0.0,
    }
}

fn refit(
    reference: &Cloud<'_>,
    mobile: &Cloud<'_>,
    correspondence: &Correspondence,
    config: &FitConfig,
    reflected: bool,
    cell: Option<Cell>,
) -> Result<Fit, AlignError> {
    let mut config = *config;
    config.parity = if reflected {
        Parity::Improper
    } else {
        Parity::Proper
    };
    call_fit(reference, mobile, correspondence, &config, cell)
}

fn call_fit(
    reference: &Cloud<'_>,
    mobile: &Cloud<'_>,
    correspondence: &Correspondence,
    config: &FitConfig,
    cell: Option<Cell>,
) -> Result<Fit, AlignError> {
    let mut reference_points = Vec::with_capacity(correspondence.len());
    let mut mobile_points = Vec::with_capacity(correspondence.len());
    let mut reference_weights = Vec::new();
    let mut mobile_weights = Vec::new();
    for (&reference_index, &mobile_index) in
        correspondence.reference.iter().zip(&correspondence.mobile)
    {
        reference_points.push(reference.positions()[reference_index]);
        mobile_points.push(mobile.positions()[mobile_index]);
        if let Some(masses) = reference.masses() {
            reference_weights.push(masses[reference_index]);
        } else if let Some(masses) = mobile.masses() {
            mobile_weights.push(masses[mobile_index]);
        }
    }
    let mut left = Cloud::new(&reference_points);
    let mut right = Cloud::new(&mobile_points);
    if reference.masses().is_some() {
        left = left.with_masses(&reference_weights);
    } else if mobile.masses().is_some() {
        right = right.with_masses(&mobile_weights);
    }
    if let Some(cell) = cell
        && !matches!(config.periodic, Periodic::Ignore)
    {
        left = left.with_cell(cell);
    }
    fit::fit(left, right, config)
}

fn rewrite_distances(
    reference: &Cloud<'_>,
    mobile: &Cloud<'_>,
    correspondence: &mut Correspondence,
    fit: &Fit,
    cell: Option<Cell>,
    periodic: Periodic,
) {
    let metric = image_cell(cell, periodic);
    for (slot, (&reference_index, &mobile_index)) in correspondence
        .reference
        .iter()
        .zip(&correspondence.mobile)
        .enumerate()
    {
        let placed = fit.apply(mobile.positions()[mobile_index]);
        correspondence.distances[slot] =
            point_distance(metric, reference.positions()[reference_index], placed);
    }
    correspondence.total = correspondence.distances.iter().copied().sum();
}

fn unweighted_rmsd(distances: &[f64]) -> f64 {
    if distances.is_empty() {
        0.0
    } else {
        let squares: f64 = distances.iter().map(|distance| distance * distance).sum();
        (squares / distances.len() as f64).sqrt()
    }
}

fn pose_fit(hit: &Hit) -> Fit {
    let proper = if hit.reflected {
        neg(hit.rotation)
    } else {
        hit.rotation
    };
    let translation = sub(
        hit.reference_center,
        scale_point(row_mul(hit.mobile_center, hit.rotation), hit.scale),
    );
    Fit {
        rotation: hit.rotation,
        quaternion: quaternion_of_row(proper),
        reflected: hit.reflected,
        scale: hit.scale,
        reference_center: hit.reference_center,
        mobile_center: hit.mobile_center,
        translation,
        rmsd: 0.0,
        orientation: hit.orientation,
    }
}

fn norm(point: Point) -> f64 {
    rgsafemath_core::hypot_certified(
        point[0],
        rgsafemath_core::hypot_certified(point[1], point[2]),
    )
}

fn dot(left: Point, right: Point) -> f64 {
    left[0] * right[0] + left[1] * right[1] + left[2] * right[2]
}

fn add(left: Point, right: Point) -> Point {
    [left[0] + right[0], left[1] + right[1], left[2] + right[2]]
}

fn sub(left: Point, right: Point) -> Point {
    [left[0] - right[0], left[1] - right[1], left[2] - right[2]]
}

fn scale_point(point: Point, factor: f64) -> Point {
    [point[0] * factor, point[1] * factor, point[2] * factor]
}

fn cross(left: Point, right: Point) -> Point {
    [
        left[1] * right[2] - left[2] * right[1],
        left[2] * right[0] - left[0] * right[2],
        left[0] * right[1] - left[1] * right[0],
    ]
}

fn unit(point: Point) -> Option<Point> {
    let length = norm(point);
    (length > 0.0).then(|| scale_point(point, 1.0 / length))
}

fn unit_or_zero(point: Point) -> Point {
    unit(point).unwrap_or([0.0; 3])
}

fn noncollinear(left: Point, right: Point) -> bool {
    let left_norm = norm(left);
    let right_norm = norm(right);
    left_norm > 0.0
        && right_norm > 0.0
        && norm(cross(left, right)) > COLLINEAR * left_norm * right_norm
}

fn row_mul(point: Point, rotation: Matrix3) -> Point {
    [
        point[0] * rotation[0][0] + point[1] * rotation[1][0] + point[2] * rotation[2][0],
        point[0] * rotation[0][1] + point[1] * rotation[1][1] + point[2] * rotation[2][1],
        point[0] * rotation[0][2] + point[1] * rotation[1][2] + point[2] * rotation[2][2],
    ]
}

fn transpose(matrix: Matrix3) -> Matrix3 {
    [
        [matrix[0][0], matrix[1][0], matrix[2][0]],
        [matrix[0][1], matrix[1][1], matrix[2][1]],
        [matrix[0][2], matrix[1][2], matrix[2][2]],
    ]
}

fn neg(matrix: Matrix3) -> Matrix3 {
    matrix.map(|row| row.map(|value| -value))
}

fn rotation_between(left: Matrix3, right: Matrix3) -> Matrix3 {
    let mut rotation = [[0.0; 3]; 3];
    for row in 0..3 {
        for column in 0..3 {
            rotation[row][column] = left[0][row] * right[0][column]
                + left[1][row] * right[1][column]
                + left[2][row] * right[2][column];
        }
    }
    rotation
}

fn orthonormal(first: Point, second: Point, mirror: bool) -> Option<Matrix3> {
    let first_norm = norm(first);
    if first_norm == 0.0 {
        return None;
    }
    let e1 = scale_point(first, 1.0 / first_norm);
    let mut e2 = sub(second, scale_point(e1, dot(second, e1)));
    let second_norm = norm(e2);
    if second_norm <= COLLINEAR * norm(second).max(first_norm) {
        return None;
    }
    e2 = scale_point(e2, 1.0 / second_norm);
    let e3_raw = cross(e1, e2);
    let third_norm = norm(e3_raw);
    if third_norm == 0.0 {
        return None;
    }
    let sign = if mirror { -1.0 } else { 1.0 };
    let e3 = scale_point(e3_raw, sign / third_norm);
    Some([e1, e2, e3])
}

fn rotation_mapping_unit(source: Point, target: Point) -> Matrix3 {
    let cosine = dot(source, target);
    let axis = cross(source, target);
    let sine_sq = dot(axis, axis);
    if sine_sq <= 1e-24 {
        if cosine > 0.0 {
            return fit::IDENTITY;
        }
        return rotation_half_turn(perpendicular(source));
    }
    let column = rodrigues_column(axis, cosine, sine_sq);
    transpose(column)
}

fn perpendicular(axis: Point) -> Point {
    let helper = if axis[0].abs() < 0.9 {
        [1.0, 0.0, 0.0]
    } else {
        [0.0, 1.0, 0.0]
    };
    unit_or_zero(cross(axis, helper))
}

fn rotation_half_turn(axis: Point) -> Matrix3 {
    let column = [
        [
            2.0 * axis[0] * axis[0] - 1.0,
            2.0 * axis[0] * axis[1],
            2.0 * axis[0] * axis[2],
        ],
        [
            2.0 * axis[1] * axis[0],
            2.0 * axis[1] * axis[1] - 1.0,
            2.0 * axis[1] * axis[2],
        ],
        [
            2.0 * axis[2] * axis[0],
            2.0 * axis[2] * axis[1],
            2.0 * axis[2] * axis[2] - 1.0,
        ],
    ];
    transpose(column)
}

fn rodrigues_column(axis: Point, cosine: f64, sine_sq: f64) -> Matrix3 {
    let skew = [
        [0.0, -axis[2], axis[1]],
        [axis[2], 0.0, -axis[0]],
        [-axis[1], axis[0], 0.0],
    ];
    let square = matmul(skew, skew);
    let factor = (1.0 - cosine) / sine_sq;
    let mut rotation = fit::IDENTITY;
    for row in 0..3 {
        for column in 0..3 {
            rotation[row][column] += skew[row][column] + square[row][column] * factor;
        }
    }
    rotation
}

fn matmul(left: Matrix3, right: Matrix3) -> Matrix3 {
    let mut product = [[0.0; 3]; 3];
    for row in 0..3 {
        for column in 0..3 {
            product[row][column] = left[row][0] * right[0][column]
                + left[row][1] * right[1][column]
                + left[row][2] * right[2][column];
        }
    }
    product
}

fn quaternion_of_row(rotation: Matrix3) -> [f64; 4] {
    let matrix = transpose(rotation);
    let trace = matrix[0][0] + matrix[1][1] + matrix[2][2];
    let (w, x, y, z) = if trace > 0.0 {
        let scale = (trace + 1.0).sqrt() * 2.0;
        (
            0.25 * scale,
            (matrix[2][1] - matrix[1][2]) / scale,
            (matrix[0][2] - matrix[2][0]) / scale,
            (matrix[1][0] - matrix[0][1]) / scale,
        )
    } else if matrix[0][0] > matrix[1][1] && matrix[0][0] > matrix[2][2] {
        let scale = (1.0 + matrix[0][0] - matrix[1][1] - matrix[2][2]).sqrt() * 2.0;
        (
            (matrix[2][1] - matrix[1][2]) / scale,
            0.25 * scale,
            (matrix[0][1] + matrix[1][0]) / scale,
            (matrix[0][2] + matrix[2][0]) / scale,
        )
    } else if matrix[1][1] > matrix[2][2] {
        let scale = (1.0 + matrix[1][1] - matrix[0][0] - matrix[2][2]).sqrt() * 2.0;
        (
            (matrix[0][2] - matrix[2][0]) / scale,
            (matrix[0][1] + matrix[1][0]) / scale,
            0.25 * scale,
            (matrix[1][2] + matrix[2][1]) / scale,
        )
    } else {
        let scale = (1.0 + matrix[2][2] - matrix[0][0] - matrix[1][1]).sqrt() * 2.0;
        (
            (matrix[1][0] - matrix[0][1]) / scale,
            (matrix[0][2] + matrix[2][0]) / scale,
            (matrix[1][2] + matrix[2][1]) / scale,
            0.25 * scale,
        )
    };
    if w < 0.0 {
        [-w, -x, -y, -z]
    } else {
        [w, x, y, z]
    }
}
