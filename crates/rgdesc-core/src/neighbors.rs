//! Neighbour lists and periodic boundary conditions via `linkcell` and `minimage`.

use crate::error::DescError;
use crate::system::{CellSpec, SystemView};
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

/// Compute minimum-image displacement vector `q - p` under `cell`.
pub fn mic_displacement(cell: &CellSpec, p: [f64; 3], q: [f64; 3]) -> Result<[f64; 3], DescError> {
    match *cell {
        CellSpec::Free => Ok([q[0] - p[0], q[1] - p[1], q[2] - p[2]]),
        CellSpec::Orthorhombic { lengths, periodic } => {
            if periodic == [false, false, false] {
                return Ok([q[0] - p[0], q[1] - p[1], q[2] - p[2]]);
            }
            let vectors = [
                [lengths[0], 0.0, 0.0],
                [0.0, lengths[1], 0.0],
                [0.0, 0.0, lengths[2]],
            ];
            let pc = PartialCell::from_ase(vectors, periodic)
                .map_err(|e| DescError::InvalidGeometry(format!("invalid cell: {e:?}")))?;
            Ok(pc.displacement_euclidean(p, q))
        }
        CellSpec::Triclinic { vectors, periodic } => {
            if periodic == [false, false, false] {
                return Ok([q[0] - p[0], q[1] - p[1], q[2] - p[2]]);
            }
            let pc = PartialCell::from_ase(vectors, periodic).map_err(|e| {
                DescError::InvalidGeometry(format!("invalid triclinic cell: {e:?}"))
            })?;
            Ok(pc.displacement_euclidean(p, q))
        }
    }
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
                &cell,
                [
                    [lengths[0], 0.0, 0.0],
                    [0.0, lengths[1], 0.0],
                    [0.0, 0.0, lengths[2]],
                ],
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
            periodic_pairs(pos, &cell, vectors, [true; 3], cutoff)
        }
        CellSpec::Orthorhombic { lengths, periodic } => {
            let vectors = [
                [lengths[0], 0.0, 0.0],
                [0.0, lengths[1], 0.0],
                [0.0, 0.0, lengths[2]],
            ];
            build_mixed_periodic(pos, vectors, periodic, cutoff)
        }
        CellSpec::Triclinic { vectors, periodic } => {
            build_mixed_periodic(pos, vectors, periodic, cutoff)
        }
    }
}

/// Directed pairs of `cell` whose image lies on the axes that `periodic` marks.
///
/// `vectors` are the lattice vectors of the caller, and [`NeighborPair::shift`]
/// counts them. `linkcell` stores a diagonal cell with a negative edge on the
/// positive edge and counts its shifts along that one, so those axes change sign.
fn periodic_pairs(
    pos: &[[f64; 3]],
    cell: &linkcell::Cell,
    vectors: [[f64; 3]; 3],
    periodic: [bool; 3],
    cutoff: f64,
) -> Result<NeighborList, DescError> {
    let stored = [cell.a(), cell.b(), cell.c()];
    let sign: [i32; 3] = std::array::from_fn(|k| {
        if stored[k][k] * vectors[k][k] < 0.0 {
            -1
        } else {
            1
        }
    });
    let raw = linkcell::pairs_within(pos, cell, cutoff, None, None, false)
        .map_err(|e| DescError::InvalidGeometry(format!("linkcell pairs_within: {e:?}")))?;
    let mut pairs = Vec::with_capacity(raw.len());
    for p in raw {
        if (0..3).any(|k| !periodic[k] && p.shift[k] != 0) {
            continue;
        }
        let s: [i32; 3] = std::array::from_fn(|k| sign[k] * p.shift[k]);
        // Shift vector from ASE row vectors: s0*a + s1*b + s2*c
        let sx =
            s[0] as f64 * vectors[0][0] + s[1] as f64 * vectors[1][0] + s[2] as f64 * vectors[2][0];
        let sy =
            s[0] as f64 * vectors[0][1] + s[1] as f64 * vectors[1][1] + s[2] as f64 * vectors[2][1];
        let sz =
            s[0] as f64 * vectors[0][2] + s[1] as f64 * vectors[1][2] + s[2] as f64 * vectors[2][2];
        let dv = [
            pos[p.j][0] - pos[p.i][0] + sx,
            pos[p.j][1] - pos[p.i][1] + sy,
            pos[p.j][2] - pos[p.i][2] + sz,
        ];
        let d2 = dv[0] * dv[0] + dv[1] * dv[1] + dv[2] * dv[2];
        let d = d2.sqrt();
        if d > 0.0 && d < cutoff {
            pairs.push(NeighborPair {
                i: p.i,
                j: p.j,
                shift: s,
                vec: dv,
                dist: d,
            });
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
                    let cr = [
                        u[1] * v[2] - u[2] * v[1],
                        u[2] * v[0] - u[0] * v[2],
                        u[0] * v[1] - u[1] * v[0],
                    ];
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
    periodic_pairs(pos, &cell, vectors, periodic, cutoff)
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

    /// Every directed pair within `cutoff`, from a loop over all images.
    fn brute_force(
        pos: &[[f64; 3]],
        vectors: &[[f64; 3]; 3],
        periodic: [bool; 3],
        cutoff: f64,
    ) -> Vec<(usize, usize, [i32; 3])> {
        let m = periodic.map(|p| if p { 4 } else { 0 });
        let mut out = Vec::new();
        for i in 0..pos.len() {
            for j in 0..pos.len() {
                for a in -m[0]..=m[0] {
                    for b in -m[1]..=m[1] {
                        for c in -m[2]..=m[2] {
                            let d2: f64 = (0..3)
                                .map(|k| {
                                    let d = pos[j][k] - pos[i][k]
                                        + a as f64 * vectors[0][k]
                                        + b as f64 * vectors[1][k]
                                        + c as f64 * vectors[2][k];
                                    d * d
                                })
                                .sum();
                            if (i, a, b, c) != (j, 0, 0, 0) && d2.sqrt() < cutoff {
                                out.push((i, j, [a, b, c]));
                            }
                        }
                    }
                }
            }
        }
        out.sort_unstable();
        out
    }

    #[test]
    fn negative_edges_list_every_neighbour_in_the_vectors_of_the_caller() {
        let pos = [
            [0.4, 0.3, 0.2],
            [6.9, -0.6, 9.1],
            [3.1, -4.4, 4.7],
            [0.9, -7.8, 0.8],
            [7.6, -3.9, 5.2],
            [2.8, 1.1, -0.7],
        ];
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
