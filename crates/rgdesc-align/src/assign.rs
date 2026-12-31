//! One to one assignment of atoms within species.

use std::cmp::Ordering;
use std::collections::BTreeMap;

use crate::solver::Scratch;
use crate::{AlignError, Cell, Cloud, Point};

/// The criterion of an assignment.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
#[non_exhaustive]
pub enum AssignMethod {
    /// Least total cost.
    #[default]
    Optimal,
    /// Constrained shortest distance assignment of Gunde et al. (2021).
    ///
    /// Each unassigned atom takes its nearest free partner and displaces a
    /// holder only when the new distance is strictly smaller.
    /// A public [`assign`] whose walk stops under a finite limit retries with
    /// [`AssignMethod::Optimal`], keeping the cost, the solver and the limit.
    /// The structure matcher calls the walk directly, so a stopped walk there
    /// stays [`AlignError::NoMatch`] when a feasible pairing exists.
    ShortestDistance,
}

/// The cost of a pair.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
#[non_exhaustive]
pub enum Cost {
    /// Squared distance.
    #[default]
    Squared,
    /// Distance.
    Euclidean,
}

/// The solver of an optimal assignment.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
#[non_exhaustive]
pub enum AssignSolver {
    /// Successive shortest paths, optimal at every scale.
    #[default]
    ShortestPaths,
    /// A guarded Kuhn-Munkres walk below 98 atoms.
    Crossover,
}

/// How [`identical`] pairs atoms.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
#[non_exhaustive]
pub enum IdentityRule {
    /// Any one to one pairing within the tolerance.
    ///
    /// The cells must share periodic flags. Each lattice component must differ
    /// by at most `tolerance`, including when both clouds are empty.
    #[default]
    Optimal,
    /// Pairs by index first, then the nearest free atom.
    ///
    /// The cells must share periodic flags. Each lattice component must differ
    /// by at most `0.0001`, including when both clouds are empty.
    IndexFirst,
}

/// Options of an assignment.
#[derive(Clone, Copy, Debug, PartialEq)]
#[non_exhaustive]
pub struct AssignConfig {
    /// Criterion.
    pub method: AssignMethod,
    /// Cost of a pair.
    pub cost: Cost,
    /// Solver.
    pub solver: AssignSolver,
    /// Largest allowed distance of a pair.
    pub limit: Option<f64>,
}

impl Default for AssignConfig {
    fn default() -> Self {
        Self::new()
    }
}

impl AssignConfig {
    /// The default configuration.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            method: AssignMethod::Optimal,
            cost: Cost::Squared,
            solver: AssignSolver::ShortestPaths,
            limit: None,
        }
    }

    /// Sets `method`.
    #[must_use]
    pub const fn with_method(mut self, method: AssignMethod) -> Self {
        self.method = method;
        self
    }

    /// Sets `cost`.
    #[must_use]
    pub const fn with_cost(mut self, cost: Cost) -> Self {
        self.cost = cost;
        self
    }

    /// Sets `solver`.
    #[must_use]
    pub const fn with_solver(mut self, solver: AssignSolver) -> Self {
        self.solver = solver;
        self
    }

    /// Sets `limit`.
    #[must_use]
    pub const fn with_limit(mut self, limit: Option<f64>) -> Self {
        self.limit = limit;
        self
    }
}

/// Pairs of atoms. `mobile[k]` is the partner of `reference[k]`.
#[derive(Clone, Debug, Default, PartialEq)]
#[non_exhaustive]
pub struct Correspondence {
    /// Reference atoms in ascending order.
    pub reference: Vec<usize>,
    /// Mobile atoms.
    pub mobile: Vec<usize>,
    /// Distance of each pair.
    pub distances: Vec<f64>,
    /// Total cost under the criterion used.
    pub total: f64,
}

impl Correspondence {
    /// Number of pairs.
    #[must_use]
    pub fn len(&self) -> usize {
        self.reference.len()
    }

    /// Whether there is no pair.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.reference.is_empty()
    }

    /// The largest distance of a pair.
    #[must_use]
    pub fn hausdorff(&self) -> f64 {
        self.distances.iter().copied().fold(0.0, f64::max)
    }

    /// The unweighted RMSD over the pairs.
    #[must_use]
    pub fn rmsd(&self) -> f64 {
        if self.distances.is_empty() {
            return 0.0;
        }
        let squares: f64 = self.distances.iter().map(|d| d * d).sum();
        (squares / self.distances.len() as f64).sqrt()
    }

    /// The mobile atoms in reference order when every reference atom has a partner.
    #[must_use]
    pub fn permutation(&self, reference_count: usize) -> Option<Vec<usize>> {
        (self.reference.len() == reference_count).then(|| self.mobile.clone())
    }
}

/// Stop before the solver when a lower bound already loses.
#[derive(Clone, Copy, Debug)]
pub(crate) enum Ceiling {
    /// No prune.
    Off,
    /// Prune when the nearest-neighbour Hausdorff exceeds this value.
    Hausdorff(f64),
    /// Prune when the nearest-neighbour RMSD exceeds this value.
    Rmsd(f64),
}

/// A finished assignment, or a candidate rejected by [`Ceiling`].
#[derive(Clone, Debug, PartialEq)]
pub(crate) enum AssignHit {
    /// The pairs.
    Found(Correspondence),
    /// The lower bound already exceeded the ceiling.
    Pruned,
}

/// Reused buffers for a series of assignments.
pub(crate) struct AssignScratch {
    solver: Scratch,
    costs: Vec<f64>,
    holder: Vec<Option<(usize, f64)>>,
    assigned: Vec<Option<usize>>,
    pairs: Vec<(usize, usize, f64)>,
    best_large: Vec<usize>,
    best_distance: Vec<f64>,
    best_known: Vec<bool>,
    blocks: Vec<Block>,
    /// Species-slice identity of `blocks`. A fresh scratch misses.
    block_stamp: (usize, usize, usize, usize),
    blocks_ready: bool,
}

impl AssignScratch {
    pub(crate) fn new() -> Self {
        Self {
            solver: Scratch::new(),
            costs: Vec::new(),
            holder: Vec::new(),
            assigned: Vec::new(),
            pairs: Vec::new(),
            best_large: Vec::new(),
            best_distance: Vec::new(),
            best_known: Vec::new(),
            blocks: Vec::new(),
            block_stamp: (0, 0, 0, 0),
            blocks_ready: false,
        }
    }
}

/// The cell of a pair: the reference cell, otherwise the mobile cell.
#[must_use]
pub(crate) fn shared_cell(reference: &Cloud<'_>, mobile: &Cloud<'_>) -> Option<Cell> {
    reference.cell().or_else(|| mobile.cell())
}

/// Euclidean distance, or the minimum-image distance when `cell` is set.
#[must_use]
pub(crate) fn point_distance(cell: Option<Cell>, from: Point, to: Point) -> f64 {
    if let Some(cell) = cell {
        cell.distance(from, to)
    } else {
        let dx = from[0] - to[0];
        let dy = from[1] - to[1];
        let dz = from[2] - to[2];
        (dx * dx + dy * dy + dz * dz).sqrt()
    }
}

/// Pairs the atoms of two clouds in their given pose.
///
/// # Errors
///
/// See [`AlignError`].
pub fn assign<'a, 'b>(
    reference: impl Into<Cloud<'a>>,
    mobile: impl Into<Cloud<'b>>,
    config: &AssignConfig,
) -> Result<Correspondence, AlignError> {
    let reference = reference.into();
    let mobile = mobile.into();
    let mut scratch = AssignScratch::new();
    match assign_in(&reference, &mobile, config, Ceiling::Off, &mut scratch) {
        Ok(AssignHit::Found(correspondence)) => Ok(correspondence),
        Ok(AssignHit::Pruned) => Err(AlignError::Assignment),
        Err(AlignError::NoMatch)
            if config.method == AssignMethod::ShortestDistance
                && finite_distance_limit(config.limit) =>
        {
            let fallback = config.with_method(AssignMethod::Optimal);
            match assign_in(&reference, &mobile, &fallback, Ceiling::Off, &mut scratch)? {
                AssignHit::Found(correspondence) => Ok(correspondence),
                AssignHit::Pruned => Err(AlignError::Assignment),
            }
        }
        Err(error) => Err(error),
    }
}

pub(crate) fn assign_in(
    reference: &Cloud<'_>,
    mobile: &Cloud<'_>,
    config: &AssignConfig,
    ceiling: Ceiling,
    scratch: &mut AssignScratch,
) -> Result<AssignHit, AlignError> {
    reference.validate()?;
    mobile.validate()?;
    species_pair(reference.species(), mobile.species())?;
    let limit = finite_limit(config.limit)?;
    let cell = shared_cell(reference, mobile);
    ensure_blocks(scratch, reference, mobile);
    let blocks = std::mem::take(&mut scratch.blocks);
    if let Some(hit) = prune_blocks(
        reference.positions(),
        mobile.positions(),
        &blocks,
        cell,
        limit,
        ceiling,
    )? {
        scratch.blocks = blocks;
        return Ok(hit);
    }
    scratch.pairs.clear();
    let mut failed = Ok(());
    for block in &blocks {
        if block.reference.is_empty() || block.mobile.is_empty() {
            continue;
        }
        let step = match config.method {
            AssignMethod::Optimal => optimal_block(
                reference.positions(),
                mobile.positions(),
                block,
                cell,
                limit,
                config,
                scratch,
            ),
            AssignMethod::ShortestDistance => shortest_block(
                reference.positions(),
                mobile.positions(),
                block,
                cell,
                limit,
                scratch,
            ),
        };
        if let Err(error) = step {
            failed = Err(error);
            break;
        }
    }
    scratch.blocks = blocks;
    failed?;
    scratch.pairs.sort_by_key(|pair| pair.0);
    Ok(AssignHit::Found(correspondence_from(
        &scratch.pairs,
        config.cost,
    )))
}

fn ensure_blocks(scratch: &mut AssignScratch, reference: &Cloud<'_>, mobile: &Cloud<'_>) {
    let stamp = (
        reference
            .species()
            .map(|species| species.as_ptr() as usize)
            .unwrap_or(1),
        mobile
            .species()
            .map(|species| species.as_ptr() as usize)
            .unwrap_or(1),
        reference.len(),
        mobile.len(),
    );
    if scratch.blocks_ready && scratch.block_stamp == stamp {
        return;
    }
    scratch.blocks = species_blocks(reference, mobile);
    scratch.block_stamp = stamp;
    scratch.blocks_ready = true;
}

/// Whether two clouds hold the same atoms within `tolerance`.
///
/// Both rules compare cells before an empty cloud is accepted.
/// [`IdentityRule::IndexFirst`] keeps the fixed gap of `0.0001` used by
/// readcon-ops `identical`.
/// [`IdentityRule::Optimal`] compares each lattice component with
/// `tolerance` and requires the same periodic flags.
/// Distances use the reference cell.
///
/// # Errors
///
/// See [`AlignError`].
pub fn identical<'a, 'b>(
    reference: impl Into<Cloud<'a>>,
    mobile: impl Into<Cloud<'b>>,
    tolerance: f64,
    rule: IdentityRule,
) -> Result<bool, AlignError> {
    let reference = reference.into();
    let mobile = mobile.into();
    reference.validate()?;
    mobile.validate()?;
    species_pair(reference.species(), mobile.species())?;
    if reference.len() != mobile.len() {
        return Ok(false);
    }
    if !tolerance.is_finite() {
        return Err(AlignError::NotFinite);
    }
    if tolerance < 0.0 {
        return Ok(false);
    }
    if !cells_agree(reference.cell(), mobile.cell(), tolerance, rule) {
        return Ok(false);
    }
    if reference.is_empty() {
        return Ok(true);
    }
    match rule {
        IdentityRule::Optimal => identical_optimal(&reference, &mobile, tolerance),
        IdentityRule::IndexFirst => Ok(identical_index_first(&reference, &mobile, tolerance)),
    }
}

fn identical_optimal(
    reference: &Cloud<'_>,
    mobile: &Cloud<'_>,
    tolerance: f64,
) -> Result<bool, AlignError> {
    let config = AssignConfig::new()
        .with_method(AssignMethod::Optimal)
        .with_solver(AssignSolver::ShortestPaths)
        .with_limit(Some(tolerance));
    let mut scratch = AssignScratch::new();
    match assign_in(reference, mobile, &config, Ceiling::Off, &mut scratch) {
        Ok(AssignHit::Found(correspondence)) => Ok(correspondence.len() == reference.len()),
        Ok(AssignHit::Pruned) => Err(AlignError::Assignment),
        Err(AlignError::NoMatch) => Ok(false),
        Err(error) => Err(error),
    }
}

/// readcon-ops `identical`: an in-range index pair of different species is rejected,
/// and a later rematch must be strictly inside the tolerance.
fn identical_index_first(reference: &Cloud<'_>, mobile: &Cloud<'_>, tolerance: f64) -> bool {
    let cell = shared_cell(reference, mobile);
    let reference_points = reference.positions();
    let mobile_points = mobile.positions();
    let reference_species = reference.species();
    let mobile_species = mobile.species();
    let mut mismatch = Vec::new();
    for index in 0..reference_points.len() {
        let distance = point_distance(cell, reference_points[index], mobile_points[index]);
        if distance > tolerance {
            mismatch.push(index);
        } else if species_at(reference_species, index) != species_at(mobile_species, index) {
            return false;
        }
    }
    let mut used = vec![true; reference_points.len()];
    for &index in &mismatch {
        used[index] = false;
    }
    for index in mismatch {
        let mut best: Option<usize> = None;
        let mut best_distance = f64::INFINITY;
        for (candidate, taken) in used.iter().enumerate() {
            if *taken {
                continue;
            }
            if species_at(reference_species, candidate) != species_at(mobile_species, index) {
                continue;
            }
            let distance = point_distance(cell, reference_points[candidate], mobile_points[index]);
            if distance < tolerance && distance < best_distance {
                best = Some(candidate);
                best_distance = distance;
            }
        }
        let Some(candidate) = best else {
            return false;
        };
        used[candidate] = true;
    }
    true
}

const BOX_TOLERANCE: f64 = 0.0001;

fn finite_distance_limit(limit: Option<f64>) -> bool {
    matches!(limit, Some(limit) if limit.is_finite() && limit >= 0.0)
}

fn cells_agree(
    reference: Option<Cell>,
    mobile: Option<Cell>,
    tolerance: f64,
    rule: IdentityRule,
) -> bool {
    let gap = match rule {
        IdentityRule::IndexFirst => BOX_TOLERANCE,
        IdentityRule::Optimal => tolerance,
    };
    match (reference, mobile) {
        (None, None) => true,
        (Some(reference), Some(mobile)) => {
            reference.periodic() == mobile.periodic()
                && reference
                    .vectors()
                    .as_flattened()
                    .iter()
                    .zip(mobile.vectors().as_flattened())
                    .all(|(left, right)| (left - right).abs() <= gap)
        }
        _ => false,
    }
}

fn species_at(species: Option<&[u32]>, index: usize) -> Option<u32> {
    species.map(|species| species[index])
}

fn species_pair(reference: Option<&[u32]>, mobile: Option<&[u32]>) -> Result<(), AlignError> {
    if reference.is_some() == mobile.is_some() {
        Ok(())
    } else {
        Err(AlignError::Species)
    }
}

fn finite_limit(limit: Option<f64>) -> Result<Option<f64>, AlignError> {
    match limit {
        None => Ok(None),
        Some(limit) if limit.is_nan() => Err(AlignError::NotFinite),
        Some(limit) if limit < 0.0 => Err(AlignError::Config("limit")),
        Some(limit) if limit.is_infinite() => Ok(None),
        Some(limit) => Ok(Some(limit)),
    }
}

struct Block {
    reference: Vec<usize>,
    mobile: Vec<usize>,
}

fn block_mut(blocks: &mut BTreeMap<u32, Block>, species: u32) -> &mut Block {
    blocks.entry(species).or_insert_with(|| Block {
        reference: Vec::new(),
        mobile: Vec::new(),
    })
}

fn species_blocks(reference: &Cloud<'_>, mobile: &Cloud<'_>) -> Vec<Block> {
    let mut blocks: BTreeMap<u32, Block> = BTreeMap::new();
    match (reference.species(), mobile.species()) {
        (None, None) => {
            let block = block_mut(&mut blocks, 0);
            block.reference.extend(0..reference.len());
            block.mobile.extend(0..mobile.len());
        }
        (Some(reference_species), Some(mobile_species)) => {
            for (index, species) in reference_species.iter().copied().enumerate() {
                block_mut(&mut blocks, species).reference.push(index);
            }
            for (index, species) in mobile_species.iter().copied().enumerate() {
                block_mut(&mut blocks, species).mobile.push(index);
            }
        }
        _ => {}
    }
    blocks.into_values().collect()
}

fn prune_blocks(
    reference: &[Point],
    mobile: &[Point],
    blocks: &[Block],
    cell: Option<Cell>,
    limit: Option<f64>,
    ceiling: Ceiling,
) -> Result<Option<AssignHit>, AlignError> {
    let (hausdorff_cap, rmsd_cap) = match ceiling {
        Ceiling::Off => return Ok(None),
        Ceiling::Hausdorff(value) => (Some(value), None),
        Ceiling::Rmsd(value) => (None, Some(value)),
    };
    let total_pairs: usize = blocks
        .iter()
        .map(|block| block.reference.len().min(block.mobile.len()))
        .sum();
    let mut square_sum = 0.0;
    for block in blocks {
        let (small_ref, small, large) = if block.reference.len() <= block.mobile.len() {
            (true, &block.reference, &block.mobile)
        } else {
            (false, &block.mobile, &block.reference)
        };
        if small.is_empty() || large.is_empty() {
            continue;
        }
        for &small_index in small {
            let mut nearest = f64::INFINITY;
            for &large_index in large {
                let (from, to) = if small_ref {
                    (reference[small_index], mobile[large_index])
                } else {
                    (reference[large_index], mobile[small_index])
                };
                let distance = point_distance(cell, from, to);
                if !distance.is_finite() {
                    return Err(AlignError::NotFinite);
                }
                if limit.is_some_and(|limit| distance > limit) {
                    continue;
                }
                if distance < nearest {
                    nearest = distance;
                }
            }
            if !nearest.is_finite() {
                return Ok(None);
            }
            if hausdorff_cap.is_some_and(|cap| nearest > cap) {
                return Ok(Some(AssignHit::Pruned));
            }
            square_sum += nearest * nearest;
            if let Some(cap) = rmsd_cap
                && square_sum > cap * cap * total_pairs as f64
            {
                return Ok(Some(AssignHit::Pruned));
            }
        }
    }
    Ok(None)
}

#[allow(clippy::too_many_arguments)]
fn optimal_block(
    reference: &[Point],
    mobile: &[Point],
    block: &Block,
    cell: Option<Cell>,
    limit: Option<f64>,
    config: &AssignConfig,
    scratch: &mut AssignScratch,
) -> Result<(), AlignError> {
    let rows = block.reference.len();
    let columns = block.mobile.len();
    let Some(slots) = rows.checked_mul(columns) else {
        return Err(AlignError::Overflow);
    };
    scratch.costs.clear();
    scratch.costs.reserve(slots);
    for &reference_index in &block.reference {
        for &mobile_index in &block.mobile {
            let distance = point_distance(cell, reference[reference_index], mobile[mobile_index]);
            if !distance.is_finite() {
                return Err(AlignError::NotFinite);
            }
            let forbidden = limit.is_some_and(|limit| distance > limit);
            let cost = if forbidden {
                f64::INFINITY
            } else {
                match config.cost {
                    Cost::Squared => distance * distance,
                    Cost::Euclidean => distance,
                }
            };
            scratch.costs.push(cost);
        }
    }
    let (row_pairs, column_pairs) =
        scratch
            .solver
            .solve(&scratch.costs, rows, columns, config.solver)?;
    for (&row, &column) in row_pairs.iter().zip(column_pairs) {
        let reference_index = block.reference[row];
        let mobile_index = block.mobile[column];
        let distance = point_distance(cell, reference[reference_index], mobile[mobile_index]);
        scratch
            .pairs
            .push((reference_index, mobile_index, distance));
    }
    Ok(())
}

/// Constrained shortest distance assignment.
///
/// The unassigned atom with the nearest feasible partner claims it.
/// Equal distances keep the lower atom index, then the lower partner index.
/// A claim displaces a holder only when the new distance is strictly smaller.
/// Each partner distance falls when it changes, so the loop ends.
#[allow(clippy::needless_range_loop)]
fn shortest_block(
    reference: &[Point],
    mobile: &[Point],
    block: &Block,
    cell: Option<Cell>,
    limit: Option<f64>,
    scratch: &mut AssignScratch,
) -> Result<(), AlignError> {
    let reference_is_small = block.reference.len() <= block.mobile.len();
    let (small, large) = if reference_is_small {
        (&block.reference, &block.mobile)
    } else {
        (&block.mobile, &block.reference)
    };
    let small_count = small.len();
    let large_count = large.len();
    scratch.holder.clear();
    scratch.holder.resize(large_count, None);
    scratch.assigned.clear();
    scratch.assigned.resize(small_count, None);
    let Some(slots) = small_count.checked_mul(large_count) else {
        return Err(AlignError::Overflow);
    };
    scratch.costs.clear();
    scratch.costs.reserve(slots);
    for small_pos in 0..small_count {
        for large_pos in 0..large_count {
            let (reference_index, mobile_index) = if reference_is_small {
                (small[small_pos], large[large_pos])
            } else {
                (large[large_pos], small[small_pos])
            };
            let distance = point_distance(cell, reference[reference_index], mobile[mobile_index]);
            if !distance.is_finite() {
                return Err(AlignError::NotFinite);
            }
            let stored = if limit.is_some_and(|limit| distance > limit) {
                f64::INFINITY
            } else {
                distance
            };
            scratch.costs.push(stored);
        }
    }
    scratch.best_large.clear();
    scratch.best_distance.clear();
    scratch.best_known.clear();
    scratch.best_large.resize(small_count, 0);
    scratch.best_distance.resize(small_count, f64::INFINITY);
    scratch.best_known.resize(small_count, false);
    let mut open = small_count;
    let cap = small_count
        .saturating_mul(large_count)
        .saturating_add(small_count);
    let mut steps = 0usize;
    while open > 0 {
        steps += 1;
        if steps > cap {
            return Err(AlignError::Assignment);
        }
        for small_pos in 0..small_count {
            if scratch.assigned[small_pos].is_some() || scratch.best_known[small_pos] {
                continue;
            }
            let mut row_choice: Option<(f64, usize)> = None;
            let row = small_pos * large_count;
            for large_pos in 0..large_count {
                let distance = scratch.costs[row + large_pos];
                if !distance.is_finite() {
                    continue;
                }
                if let Some((_, held)) = scratch.holder[large_pos]
                    && distance.total_cmp(&held) != Ordering::Less
                {
                    continue;
                }
                let replace = match row_choice {
                    None => true,
                    Some((best, best_at)) => match distance.total_cmp(&best) {
                        Ordering::Less => true,
                        Ordering::Greater => false,
                        Ordering::Equal => large_pos < best_at,
                    },
                };
                if replace {
                    row_choice = Some((distance, large_pos));
                }
            }
            if let Some((distance, large_pos)) = row_choice {
                scratch.best_distance[small_pos] = distance;
                scratch.best_large[small_pos] = large_pos;
                scratch.best_known[small_pos] = true;
            }
        }
        let mut choice: Option<(f64, usize, usize)> = None;
        for small_pos in 0..small_count {
            if scratch.assigned[small_pos].is_some() || !scratch.best_known[small_pos] {
                continue;
            }
            let distance = scratch.best_distance[small_pos];
            let large_pos = scratch.best_large[small_pos];
            let replace = match choice {
                None => true,
                Some((best, best_small, best_at)) => match distance.total_cmp(&best) {
                    Ordering::Less => true,
                    Ordering::Greater => false,
                    Ordering::Equal => (small_pos, large_pos) < (best_small, best_at),
                },
            };
            if replace {
                choice = Some((distance, small_pos, large_pos));
            }
        }
        let Some((distance, small_pos, large_pos)) = choice else {
            return Err(AlignError::NoMatch);
        };
        if let Some((previous, _)) = scratch.holder[large_pos] {
            scratch.assigned[previous] = None;
            scratch.best_known[previous] = false;
            open += 1;
        }
        for other in 0..small_count {
            if scratch.best_known[other] && scratch.best_large[other] == large_pos {
                scratch.best_known[other] = false;
            }
        }
        scratch.holder[large_pos] = Some((small_pos, distance));
        scratch.assigned[small_pos] = Some(large_pos);
        open -= 1;
    }
    for small_pos in 0..scratch.assigned.len() {
        let Some(large_pos) = scratch.assigned[small_pos] else {
            return Err(AlignError::Assignment);
        };
        let (reference_index, mobile_index) = if reference_is_small {
            (small[small_pos], large[large_pos])
        } else {
            (large[large_pos], small[small_pos])
        };
        let Some((_, distance)) = scratch.holder[large_pos] else {
            return Err(AlignError::Assignment);
        };
        scratch
            .pairs
            .push((reference_index, mobile_index, distance));
    }
    Ok(())
}

fn correspondence_from(pairs: &[(usize, usize, f64)], cost: Cost) -> Correspondence {
    let mut correspondence = Correspondence {
        reference: Vec::with_capacity(pairs.len()),
        mobile: Vec::with_capacity(pairs.len()),
        distances: Vec::with_capacity(pairs.len()),
        total: 0.0,
    };
    for &(reference, mobile, distance) in pairs {
        correspondence.reference.push(reference);
        correspondence.mobile.push(mobile);
        correspondence.distances.push(distance);
        correspondence.total += match cost {
            Cost::Squared => distance * distance,
            Cost::Euclidean => distance,
        };
    }
    correspondence
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_stopped_walk_is_retried_only_by_assign() {
        let reference = [[0.0, 0.0, 0.0], [0.5, 0.0, 0.0]];
        let mobile = [[0.1, 0.0, 0.0], [-0.3, 0.0, 0.0]];
        let config = AssignConfig::new()
            .with_method(AssignMethod::ShortestDistance)
            .with_limit(Some(0.45));
        let mut scratch = AssignScratch::new();
        let error = assign_in(
            &Cloud::new(&reference),
            &Cloud::new(&mobile),
            &config,
            Ceiling::Off,
            &mut scratch,
        )
        .unwrap_err();
        assert_eq!(error, AlignError::NoMatch);
        let found = assign(&reference, &mobile, &config).unwrap();
        assert_eq!(found.reference, vec![0, 1]);
        assert_eq!(found.mobile, vec![1, 0]);
        assert!((found.total - 0.25).abs() < 1e-12);
    }

    #[test]
    fn a_finished_walk_keeps_its_pairs_and_cost() {
        let reference = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]];
        let mobile = [[0.1, 0.0, 0.0], [1.2, 0.0, 0.0]];
        let config = AssignConfig::new()
            .with_method(AssignMethod::ShortestDistance)
            .with_limit(Some(1.0));
        let public = assign(&reference, &mobile, &config).unwrap();
        let mut scratch = AssignScratch::new();
        let AssignHit::Found(internal) = assign_in(
            &Cloud::new(&reference),
            &Cloud::new(&mobile),
            &config,
            Ceiling::Off,
            &mut scratch,
        )
        .unwrap() else {
            panic!("the walk was pruned");
        };
        assert_eq!(public, internal);
    }
}
