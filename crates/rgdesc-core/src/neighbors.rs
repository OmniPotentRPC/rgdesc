//! Neighbour lists and periodic boundary conditions via `linkcell` and `minimage`.

use crate::error::DescError;
use crate::system::{CellSpec, SystemView};
use crate::vec3::{cross, dot, norm, sub};
use minimage::PartialCell;
use rgsafemath_core::{blue_norm2, unit_roundoff};

/// Directed atom-image pair `(i -> j + shift)` strictly inside a cutoff radius.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct NeighborPair {
    /// Center atom index `i`.
    pub i: usize,
    /// Neighbour atom index `j`.
    pub j: usize,
    /// Integer lattice shift `[sx, sy, sz]` applied to `j`.
    pub shift: [i32; 3],
    /// Displacement vector `r_j + H * shift - r_i`.
    pub vec: [f64; 3],
    /// Euclidean distance `||vec||`.
    pub dist: f64,
}

/// Compressed sparse row (CSR) neighbour list grouped by center atom `i`.
#[derive(Debug, Clone)]
pub struct NeighborList {
    /// Length `n_atoms + 1`; neighbours of atom `i` live at `offsets[i]..offsets[i+1]`.
    pub offsets: Vec<usize>,
    /// Flat array of directed neighbour pairs.
    pub pairs: Vec<NeighborPair>,
}

impl NeighborList {
    /// Neighbours of center atom `i`.
    #[inline]
    pub fn neighbors_of(&self, i: usize) -> &[NeighborPair] {
        &self.pairs[self.offsets[i]..self.offsets[i + 1]]
    }

    /// Number of center atoms.
    #[inline]
    pub fn n_atoms(&self) -> usize {
        self.offsets.len().saturating_sub(1)
    }

    /// Build a CSR neighbour list from pre-supplied directed pairs (e.g., from `seams-core` / `linkcell`).
    pub fn from_directed_pairs(n_atoms: usize, pairs: Vec<NeighborPair>) -> Self {
        let mut counts = vec![0usize; n_atoms];
        for p in &pairs {
            counts[p.i] += 1;
        }
        let mut offsets = vec![0usize; n_atoms + 1];
        for i in 0..n_atoms {
            offsets[i + 1] = offsets[i] + counts[i];
        }
        let mut sorted = vec![
            NeighborPair {
                i: 0,
                j: 0,
                shift: [0; 3],
                vec: [0.0; 3],
                dist: 0.0,
            };
            pairs.len()
        ];
        let mut cursor = offsets[..n_atoms].to_vec();
        for p in pairs {
            let idx = cursor[p.i];
            sorted[idx] = p;
            cursor[p.i] += 1;
        }
        Self {
            offsets,
            pairs: sorted,
        }
    }
}

/// Lattice vectors of `cell`, zero for a free one, and which of them are periodic.
fn lattice(cell: &CellSpec) -> ([[f64; 3]; 3], [bool; 3]) {
    match *cell {
        CellSpec::Free => ([[0.0; 3]; 3], [false; 3]),
        CellSpec::Orthorhombic {
            lengths: [a, b, c],
            periodic,
        } => ([[a, 0.0, 0.0], [0.0, b, 0.0], [0.0, 0.0, c]], periodic),
        CellSpec::Triclinic { vectors, periodic } => (vectors, periodic),
    }
}

/// Compute minimum-image displacement vector `q - p` under `cell`.
pub fn mic_displacement(cell: &CellSpec, p: [f64; 3], q: [f64; 3]) -> Result<[f64; 3], DescError> {
    let (vectors, periodic) = lattice(cell);
    if periodic == [false; 3] {
        return Ok(sub(q, p));
    }
    let pc = PartialCell::from_ase(vectors, periodic)
        .map_err(|e| DescError::InvalidGeometry(format!("invalid cell: {e:?}")))?;
    Ok(pc.displacement_euclidean(p, q))
}

/// Build a full directed cutoff neighbour list for `sys` within strictly `dist < cutoff`.
///
/// Uses `linkcell::pairs_open` for free clusters, `linkcell::pairs_within` for
/// fully periodic cells (including periodic self-images when `cutoff > L/2`),
/// and exact periodic-axis image enumeration for mixed slab/wire boundaries.
pub fn build_neighbor_list(sys: &SystemView<'_>, cutoff: f64) -> Result<NeighborList, DescError> {
    if !cutoff.is_finite() || cutoff <= 0.0 {
        return Err(DescError::InvalidConfig(format!(
            "cutoff must be finite and positive, got {cutoff}"
        )));
    }
    let n = sys.n_atoms();
    if n == 0 {
        return Ok(NeighborList {
            offsets: vec![0],
            pairs: Vec::new(),
        });
    }

    let pos = sys.positions;
    match sys.cell {
        CellSpec::Free => {
            let raw = linkcell::pairs_open(pos, cutoff, None)
                .map_err(|e| DescError::InvalidGeometry(format!("linkcell pairs_open: {e:?}")))?;
            let mut pairs = Vec::with_capacity(raw.len() * 2);
            for p in raw {
                let d = p.dist2.sqrt();
                if d == 0.0 || d >= cutoff {
                    continue;
                }
                let vi = pos[p.i];
                let vj = pos[p.j];
                let dv = [vj[0] - vi[0], vj[1] - vi[1], vj[2] - vi[2]];
                pairs.push(NeighborPair {
                    i: p.i,
                    j: p.j,
                    shift: [0, 0, 0],
                    vec: dv,
                    dist: d,
                });
                if p.i != p.j {
                    pairs.push(NeighborPair {
                        i: p.j,
                        j: p.i,
                        shift: [0, 0, 0],
                        vec: [-dv[0], -dv[1], -dv[2]],
                        dist: d,
                    });
                }
            }
            Ok(NeighborList::from_directed_pairs(n, pairs))
        }
        CellSpec::Orthorhombic {
            lengths,
            periodic: [true, true, true],
        } => {
            let cell = linkcell::Cell::ortho(lengths[0], lengths[1], lengths[2])
                .map_err(|e| DescError::InvalidGeometry(format!("invalid ortho cell: {e:?}")))?;
            periodic_pairs(
                pos,
                Images::new(cell, lattice(&sys.cell).0),
                [true; 3],
                cutoff,
            )
        }
        CellSpec::Triclinic {
            vectors,
            periodic: [true, true, true],
        } => {
            let cell = linkcell::Cell::from_vectors(vectors[0], vectors[1], vectors[2], [0.0; 3])
                .map_err(|e| {
                DescError::InvalidGeometry(format!("invalid triclinic cell: {e:?}"))
            })?;
            periodic_pairs(pos, Images::new(cell, vectors), [true; 3], cutoff)
        }
        CellSpec::Orthorhombic { .. } | CellSpec::Triclinic { .. } => {
            let (vectors, periodic) = lattice(&sys.cell);
            build_mixed_periodic(pos, vectors, periodic, cutoff)
        }
    }
}

/// A cell as `linkcell` holds it, next to the lattice vectors of the caller.
///
/// `linkcell` stores a diagonal cell with a negative edge on the positive edge and
/// counts its shifts along that one, so those axes change sign.
struct Images {
    cell: linkcell::Cell,
    vectors: [[f64; 3]; 3],
    sign: [i32; 3],
}

impl Images {
    fn new(cell: linkcell::Cell, vectors: [[f64; 3]; 3]) -> Self {
        let stored = cell.h();
        let sign = std::array::from_fn(|k| {
            if stored[k][k] * vectors[k][k] < 0.0 {
                -1
            } else {
                1
            }
        });
        Self {
            cell,
            vectors,
            sign,
        }
    }

    /// The pair of `i` and the image of `j` that `linkcell` counts as `shift`.
    fn pair(&self, pos: &[[f64; 3]], i: usize, j: usize, shift: [i32; 3]) -> NeighborPair {
        let shift: [i32; 3] = std::array::from_fn(|k| self.sign[k] * shift[k]);
        let [a, b, c] = self.vectors;
        let vec: [f64; 3] = std::array::from_fn(|k| {
            let image = shift[0] as f64 * a[k] + shift[1] as f64 * b[k] + shift[2] as f64 * c[k];
            pos[j][k] - pos[i][k] + image
        });
        NeighborPair {
            i,
            j,
            shift,
            vec,
            dist: norm(vec),
        }
    }
}

/// Directed pairs whose image lies on the axes that `periodic` marks.
fn periodic_pairs(
    pos: &[[f64; 3]],
    images: Images,
    periodic: [bool; 3],
    cutoff: f64,
) -> Result<NeighborList, DescError> {
    let raw = linkcell::pairs_within(pos, &images.cell, cutoff, None, None, false)
        .map_err(|e| DescError::InvalidGeometry(format!("linkcell pairs_within: {e:?}")))?;
    let mut pairs = Vec::with_capacity(raw.len());
    for p in raw {
        if (0..3).any(|k| !periodic[k] && p.shift[k] != 0) {
            continue;
        }
        let pair = images.pair(pos, p.i, p.j, p.shift);
        if pair.dist > 0.0 && pair.dist < cutoff {
            pairs.push(pair);
        }
    }
    Ok(NeighborList::from_directed_pairs(pos.len(), pairs))
}

fn build_mixed_periodic(
    pos: &[[f64; 3]],
    vectors: [[f64; 3]; 3],
    periodic: [bool; 3],
    cutoff: f64,
) -> Result<NeighborList, DescError> {
    if periodic == [false, false, false] {
        let sys = SystemView::new(pos, None, CellSpec::Free, None)?;
        return build_neighbor_list(&sys, cutoff);
    }

    // Pad open axes to strictly avoid spurious self-images, then delegate to
    // linkcell::pairs_within so triclinic/slab/wire cells share the exact same
    // multi-image stencil logic without O(N^2) scans.
    let mut padded = vectors;
    let mut max_span = [0.0f64; 3];
    for ax in 0..3 {
        if !periodic[ax] {
            let mut lo = f64::INFINITY;
            let mut hi = f64::NEG_INFINITY;
            for p in pos {
                lo = lo.min(p[ax]);
                hi = hi.max(p[ax]);
            }
            max_span[ax] = (hi - lo).max(0.0);
        }
    }
    // Build orthogonal vectors for open axes orthogonal to the periodic subspace.
    let periodic_axes: Vec<usize> = (0..3).filter(|&a| periodic[a]).collect();
    for ax in 0..3 {
        if !periodic[ax] {
            let len = max_span[ax] + 4.0 * cutoff;
            let dir = match periodic_axes.as_slice() {
                [p0, p1] => {
                    let u = vectors[*p0];
                    let v = vectors[*p1];
                    let cr = cross(u, v);
                    let norm = blue_norm2(&cr);
                    let area_scale = blue_norm2(&u) * blue_norm2(&v);
                    if area_scale == 0.0 || norm <= (2.0 * unit_roundoff()).sqrt() * area_scale {
                        return Err(DescError::InvalidGeometry(
                            "degenerate periodic lattice vectors in slab".into(),
                        ));
                    }
                    [cr[0] / norm, cr[1] / norm, cr[2] / norm]
                }
                _ => {
                    let mut e = [0.0; 3];
                    e[ax] = 1.0;
                    e
                }
            };
            padded[ax] = [dir[0] * len, dir[1] * len, dir[2] * len];
        }
    }

    let cell = linkcell::Cell::from_vectors(padded[0], padded[1], padded[2], [0.0; 3])
        .map_err(|e| DescError::InvalidGeometry(format!("invalid padded mixed cell: {e:?}")))?;
    periodic_pairs(pos, Images::new(cell, vectors), periodic, cutoff)
}

/// The `count` nearest neighbours of every atom, nearest first.
///
/// Every periodic image is a neighbour of its own: in a small cell an atom meets the
/// images of another atom, and those of itself, as often as they are near enough.
/// Neighbours at equal distance are in the order of their index and then of their
/// lattice shift. A system without a periodic axis has at most `n_atoms - 1`
/// neighbours per atom. As in [`build_neighbor_list`], atoms at the same place are
/// not neighbours of each other.
pub fn nearest_neighbor_list(
    sys: &SystemView<'_>,
    count: usize,
) -> Result<NeighborList, DescError> {
    let search = GrowingSearch::new(sys)?;
    search.rows(search.even_radius(count), |row| {
        let complete = row.len() >= count;
        row.truncate(count);
        complete
    })
}

/// Search whose radius grows for the atoms that need it.
///
/// An atom far from all others then costs a wide search of its own, and the rows of
/// the other atoms stay short.
pub(crate) struct GrowingSearch<'a> {
    pos: &'a [[f64; 3]],
    images: Images,
    periodic: [bool; 3],
    /// Extent of the positions along the open axes of `images.cell`. These are unit
    /// vectors normal to the periodic ones.
    spans: [f64; 3],
}

impl<'a> GrowingSearch<'a> {
    const GROWTH: f64 = 1.25;

    pub(crate) fn new(sys: &SystemView<'a>) -> Result<Self, DescError> {
        let pos = sys.positions;
        if let Some(i) = pos.iter().position(|p| p.iter().any(|x| !x.is_finite())) {
            return Err(DescError::InvalidGeometry(format!(
                "the position of atom {i} is not finite"
            )));
        }
        let (vectors, periodic) = lattice(&sys.cell);
        let cell = linkcell::cell_for_pbc(vectors, [0.0; 3], periodic)
            .map_err(|e| DescError::InvalidGeometry(format!("invalid cell: {e:?}")))?;
        let axes = cell.h();
        let spans = std::array::from_fn(|k| {
            if periodic[k] {
                return 0.0;
            }
            let along = pos.iter().map(|p| dot(*p, axes[k]));
            let (low, high) = along.fold((f64::INFINITY, f64::NEG_INFINITY), |(low, high), x| {
                (low.min(x), high.max(x))
            });
            (high - low).max(0.0)
        });
        Ok(Self {
            pos,
            images: Images::new(cell, vectors),
            periodic,
            spans,
        })
    }

    /// Radius that gives an atom about `count` neighbours or somewhat more when the
    /// atoms fill the cell, or their extent along an open axis, evenly.
    fn even_radius(&self, count: usize) -> f64 {
        let axes = self.images.cell.h();
        // Length, area or volume of the periodic part of the cell.
        let measure = dot(axes[0], cross(axes[1], axes[2])).abs();
        // Atoms in a cube around an atom, whose half edge is `r`.
        let held = |r: f64| {
            let mut atoms = self.pos.len() as f64 / measure;
            for (span, periodic) in self.spans.iter().zip(self.periodic) {
                atoms *= if periodic {
                    2.0 * r
                } else {
                    (2.0 * r / span).min(1.0)
                };
            }
            atoms
        };
        // The sphere in the cube has 0.52 of its volume.
        let wanted = 2.4 * (count as f64 + 1.0);
        let mut radius = (0..3)
            .map(|k| {
                if self.periodic[k] {
                    norm(axes[k])
                } else {
                    self.spans[k]
                }
            })
            .fold(0.0, f64::max);
        while radius > 0.0 && held(radius / Self::GROWTH) > wanted {
            radius /= Self::GROWTH;
        }
        radius
    }

    /// One row per atom with every pair within a radius, nearest first.
    ///
    /// `accept` says whether a row reaches as far as its atom needs, and may shorten
    /// it. The radius of a refused row grows from `start` until it is accepted or
    /// holds every pair of a system without a periodic axis.
    pub(crate) fn rows(
        &self,
        start: f64,
        accept: impl Fn(&mut Vec<NeighborPair>) -> bool,
    ) -> Result<NeighborList, DescError> {
        let failed =
            |e: linkcell::Error| DescError::InvalidGeometry(format!("linkcell row search: {e:?}"));
        // The diagonal of the bounding box, with room for the rounding of a distance.
        let reach = if self.periodic == [false; 3] {
            norm(self.spans) * (1.0 + 16.0 * unit_roundoff())
        } else {
            f64::INFINITY
        };
        let mut rows = vec![Vec::new(); self.pos.len()];
        let mut waiting: Vec<usize> = (0..rows.len()).collect();
        let mut radius = start.min(reach);
        while !waiting.is_empty() && radius > 0.0 {
            let query = linkcell::PbcQuery::new(self.periodic, radius);
            let grid =
                linkcell::RowGrid::build(self.pos, &self.images.cell, &query).map_err(failed)?;
            let mut refused = Vec::new();
            for i in waiting {
                let mut row = Vec::new();
                grid.for_point(i, false, |found| {
                    let pair = self.images.pair(self.pos, i, found.j, found.shift);
                    if pair.dist > 0.0 {
                        row.push(pair);
                    }
                })
                .map_err(failed)?;
                row.sort_unstable_by(nearest_first);
                if accept(&mut row) || radius >= reach {
                    rows[i] = row;
                } else {
                    refused.push(i);
                }
            }
            waiting = refused;
            radius = (radius * Self::GROWTH).min(reach);
        }
        let mut offsets = Vec::with_capacity(rows.len() + 1);
        offsets.push(0);
        for row in &rows {
            offsets.push(offsets[offsets.len() - 1] + row.len());
        }
        Ok(NeighborList {
            offsets,
            pairs: rows.concat(),
        })
    }
}

/// Order of the neighbours of one atom: distance, index, lattice shift.
pub(crate) fn nearest_first(a: &NeighborPair, b: &NeighborPair) -> std::cmp::Ordering {
    a.dist
        .total_cmp(&b.dist)
        .then(a.j.cmp(&b.j))
        .then(a.shift.cmp(&b.shift))
}

/// Compute the median nearest-neighbour distance across all atoms in `sys`.
///
/// Used by scale-invariant SOAP (`SoapScale::AutoFromNearestNeighbor`, matching `amsel`).
pub fn median_nearest_neighbor_distance(sys: &SystemView<'_>) -> Result<f64, DescError> {
    let n = sys.n_atoms();
    if n < 2 {
        return Err(DescError::InvalidGeometry(
            "at least 2 atoms are required to estimate nearest-neighbor distance".into(),
        ));
    }
    let cell_scale = match sys.cell {
        CellSpec::Free => 0.0,
        CellSpec::Orthorhombic { lengths, .. } => {
            lengths[0].abs().max(lengths[1].abs()).max(lengths[2].abs())
        }
        CellSpec::Triclinic { vectors, .. } => blue_norm2(&vectors[0])
            .max(blue_norm2(&vectors[1]))
            .max(blue_norm2(&vectors[2])),
    };
    let pos_norms: Vec<f64> = sys.positions.iter().map(|p| blue_norm2(p)).collect();
    let mut mins = Vec::with_capacity(n);
    for i in 0..n {
        let mut best = f64::INFINITY;
        for j in 0..n {
            if i == j {
                continue;
            }
            let dv = mic_displacement(&sys.cell, sys.positions[i], sys.positions[j])?;
            let d = blue_norm2(&dv);
            let pair_scale = pos_norms[i].max(pos_norms[j]).max(cell_scale);
            let min_dist = 16.0 * unit_roundoff() * pair_scale;
            if d > min_dist && d < best {
                best = d;
            }
        }
        if best.is_finite() {
            mins.push(best);
        }
    }
    if mins.is_empty() {
        return Err(DescError::InvalidGeometry(
            "all atoms are coincident; cannot compute nearest-neighbor distance".into(),
        ));
    }
    mins.sort_by(|a, b| a.total_cmp(b));
    let mid = mins.len() / 2;
    if mins.len() % 2 == 1 {
        Ok(mins[mid])
    } else {
        Ok(0.5 * (mins[mid - 1] + mins[mid]))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every directed pair of the images up to the sixth, from a loop over all of them.
    fn image_pairs(
        pos: &[[f64; 3]],
        vectors: &[[f64; 3]; 3],
        periodic: [bool; 3],
    ) -> Vec<NeighborPair> {
        let m = periodic.map(|p| if p { 6 } else { 0 });
        let mut out = Vec::new();
        for i in 0..pos.len() {
            for j in 0..pos.len() {
                for a in -m[0]..=m[0] {
                    for b in -m[1]..=m[1] {
                        for c in -m[2]..=m[2] {
                            let vec = std::array::from_fn(|k| {
                                pos[j][k] - pos[i][k]
                                    + a as f64 * vectors[0][k]
                                    + b as f64 * vectors[1][k]
                                    + c as f64 * vectors[2][k]
                            });
                            let dist = norm(vec);
                            if dist > 0.0 {
                                let shift = [a, b, c];
                                out.push(NeighborPair {
                                    i,
                                    j,
                                    shift,
                                    vec,
                                    dist,
                                });
                            }
                        }
                    }
                }
            }
        }
        out
    }

    /// Indices and shift of every directed pair within `cutoff`.
    fn brute_force(
        pos: &[[f64; 3]],
        vectors: &[[f64; 3]; 3],
        periodic: [bool; 3],
        cutoff: f64,
    ) -> Vec<(usize, usize, [i32; 3])> {
        let mut out: Vec<_> = image_pairs(pos, vectors, periodic)
            .iter()
            .filter(|p| p.dist < cutoff)
            .map(|p| (p.i, p.j, p.shift))
            .collect();
        out.sort_unstable();
        out
    }

    /// Six atoms without any symmetry, some of them outside the cells of the tests.
    const SCATTERED: [[f64; 3]; 6] = [
        [0.4, 0.3, 0.2],
        [6.9, -0.6, 9.1],
        [3.1, -4.4, 4.7],
        [0.9, -7.8, 0.8],
        [7.6, -3.9, 5.2],
        [2.8, 1.1, -0.7],
    ];

    fn assert_nearest(pos: &[[f64; 3]], cell: CellSpec, count: usize) {
        let (vectors, periodic) = lattice(&cell);
        let sys = SystemView::new(pos, None, cell, None).unwrap();
        let list = nearest_neighbor_list(&sys, count).unwrap();
        assert_eq!(list.n_atoms(), pos.len());
        let pairs = image_pairs(pos, &vectors, periodic);
        for i in 0..pos.len() {
            let mut want: Vec<_> = pairs.iter().filter(|p| p.i == i).copied().collect();
            want.sort_by(nearest_first);
            want.truncate(count);
            let got = list.neighbors_of(i);
            assert_eq!(
                got.iter().map(|p| (p.i, p.j, p.shift)).collect::<Vec<_>>(),
                want.iter().map(|p| (p.i, p.j, p.shift)).collect::<Vec<_>>(),
                "{count} nearest of atom {i} in {cell:?}"
            );
            for (g, w) in got.iter().zip(&want) {
                assert!((g.dist - w.dist).abs() < 1e-12 * w.dist.max(1.0));
                assert_eq!(g.dist, norm(g.vec));
                assert!((0..3).all(|k| (g.vec[k] - w.vec[k]).abs() < 1e-12 * w.dist.max(1.0)));
            }
        }
    }

    #[test]
    fn the_nearest_neighbours_are_those_of_a_loop_over_all_images() {
        let vectors = [[7.3, 0.0, 0.0], [1.4, -8.1, 0.0], [0.6, -0.9, 9.7]];
        for periodic in [
            [true; 3],
            [true, true, false],
            [false, true, false],
            [false; 3],
        ] {
            for count in [0, 1, 4, 14, 40] {
                assert_nearest(&SCATTERED, CellSpec::Triclinic { vectors, periodic }, count);
                let lengths = [7.3, -8.1, 9.7];
                assert_nearest(
                    &SCATTERED,
                    CellSpec::Orthorhombic { lengths, periodic },
                    count,
                );
                // The length of an open axis has no meaning.
                let lengths = [7.3, 8.1, 0.0];
                let periodic = [periodic[0], periodic[1], false];
                assert_nearest(
                    &SCATTERED,
                    CellSpec::Orthorhombic { lengths, periodic },
                    count,
                );
            }
        }
    }

    #[test]
    fn one_atom_has_the_shells_of_its_lattice_as_nearest_neighbours() {
        let a = 3.1;
        for periodic in [[true; 3], [true, false, true]] {
            let cell = CellSpec::Orthorhombic {
                lengths: [a; 3],
                periodic,
            };
            let shells: &[(usize, f64)] = if periodic[1] {
                &[(6, 1.0), (12, 2.0), (8, 3.0), (6, 4.0)]
            } else {
                &[(4, 1.0), (4, 2.0), (4, 4.0), (8, 5.0)]
            };
            let count = shells.iter().map(|s| s.0).sum();
            let sys = SystemView::new(&[[0.2, -7.0, 91.0]], None, cell, None).unwrap();
            let list = nearest_neighbor_list(&sys, count).unwrap();
            let want = shells
                .iter()
                .flat_map(|&(atoms, squared)| std::iter::repeat_n(a * f64::sqrt(squared), atoms));
            let got = list.neighbors_of(0);
            assert_eq!(got.len(), count);
            for (pair, want) in got.iter().zip(want) {
                assert_eq!(pair.j, 0);
                assert!((pair.dist - want).abs() < 1e-14 * want, "{pair:?}");
            }
        }
    }

    #[test]
    fn a_cluster_has_all_other_atoms_as_nearest_neighbours() {
        let mut far = SCATTERED.to_vec();
        far.push([3.0e4, -2.0e5, 7.0e3]);
        let clusters: [&[[f64; 3]]; 8] = [
            &[],
            &[[1.0, 2.0, 3.0]],
            // The only pair is as long as the diagonal of the bounding box.
            &[[0.0; 3], [1.0, 2.0, 3.0]],
            &[[0.1, 0.7, -0.3], [-0.6, 0.2, 0.9], [-0.6, 0.7, 0.9]],
            // On a line, in a plane, and with atoms at the same place.
            &[[0.3; 3], [0.1; 3], [0.2; 3], [0.7; 3]],
            &[[0.0; 3], [1.0, 0.5, 0.0], [0.3, 2.0, 0.0], [4.0, 4.0, 0.0]],
            &[[1.0; 3], [1.0; 3], [1.0; 3], [1.0; 3], [1.0; 3], [1.0; 3]],
            &far,
        ];
        for pos in clusters {
            for count in [0, 1, 3, 12] {
                assert_nearest(pos, CellSpec::Free, count);
            }
        }
        assert_nearest(&[[1.0; 3], [1.0; 3], [2.5; 3]], CellSpec::Free, 5);
    }

    #[test]
    fn a_position_that_is_no_number_and_a_flat_cell_are_refused() {
        let mut pos = SCATTERED;
        pos[4][1] = f64::NAN;
        let sys = SystemView::new(&pos, None, CellSpec::Free, None).unwrap();
        let error = nearest_neighbor_list(&sys, 3).unwrap_err().to_string();
        assert!(error.contains("atom 4"), "{error}");
        let flat = CellSpec::Orthorhombic {
            lengths: [7.3, 0.0, 9.7],
            periodic: [true; 3],
        };
        let sys = SystemView::new(&SCATTERED, None, flat, None).unwrap();
        assert!(matches!(
            nearest_neighbor_list(&sys, 3),
            Err(DescError::InvalidGeometry(_))
        ));
    }

    #[test]
    fn negative_edges_list_every_neighbour_in_the_vectors_of_the_caller() {
        let pos = SCATTERED;
        let lengths = [7.3, -8.1, 9.7];
        let diagonal = [[7.3, 0.0, 0.0], [0.0, -8.1, 0.0], [0.0, 0.0, 9.7]];
        let sheared = [[7.3, 0.0, 0.0], [1.4, -8.1, 0.0], [0.6, -0.9, 9.7]];
        let all = [true; 3];
        let slab = [true, true, false];
        let wire = [false, true, false];
        let mut cells = vec![(
            CellSpec::Orthorhombic {
                lengths,
                periodic: all,
            },
            diagonal,
            all,
        )];
        for vectors in [diagonal, sheared] {
            for periodic in [all, slab, wire] {
                cells.push((CellSpec::Triclinic { vectors, periodic }, vectors, periodic));
            }
        }
        for (cell, vectors, periodic) in cells {
            let sys = SystemView::new(&pos, None, cell, None).unwrap();
            for cutoff in [2.5, 4.0, 6.5, 9.0] {
                let list = build_neighbor_list(&sys, cutoff).unwrap();
                let mut got: Vec<_> = list.pairs.iter().map(|p| (p.i, p.j, p.shift)).collect();
                got.sort_unstable();
                assert_eq!(
                    got,
                    brute_force(&pos, &vectors, periodic, cutoff),
                    "{cell:?} at cutoff {cutoff}"
                );
                for p in &list.pairs {
                    for k in 0..3 {
                        let want = pos[p.j][k] - pos[p.i][k]
                            + (0..3)
                                .map(|ax| p.shift[ax] as f64 * vectors[ax][k])
                                .sum::<f64>();
                        assert!((p.vec[k] - want).abs() < 1e-12);
                    }
                }
            }
        }
    }
}
