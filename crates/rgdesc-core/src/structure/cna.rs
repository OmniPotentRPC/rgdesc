//! Common-neighbour analysis with one cutoff, or with one of its own for every atom.

use super::StructureClass;
use crate::error::DescError;
use crate::neighbors::{NeighborPair, build_neighbor_list, nearest_first, nearest_neighbor_list};
use crate::system::SystemView;
use crate::vec3::{norm, sub};
use std::f64::consts::SQRT_2;

/// Most bonds between common neighbours for which the longest chain is searched.
pub const CHAIN_BOND_LIMIT: usize = 12;

/// Structural class of every atom from the bonds around it, and these bonds.
///
/// The bonds of atom `i` are the entries `offsets[i]..offsets[i + 1]` of `neighbors`, `shifts`
/// and `signatures`, nearest first. With one cutoff for all atoms every bond is listed at both
/// of its atoms. With a cutoff for every atom the bonds go to its 12 or 14 nearest neighbours,
/// and these can have nearer ones and no bond to it.
///
/// A signature has the three numbers of Faken and Jónsson
/// (doi:10.1016/0927-0256(94)90109-0), who shortened that of Honeycutt and Andersen
/// (doi:10.1021/j100303a014): the common neighbours of the two atoms, the bonds between these,
/// and the bonds in the longest chain of them. A chain goes along bonds from atom to atom and
/// uses each bond once. It is searched for up to [`CHAIN_BOND_LIMIT`] bonds; the third number
/// is 0 where the second one is larger. Numbers above 255 are given as 255.
///
/// | Class | Bonds with their signature |
/// |---|---|
/// | face-centred cubic | 12 (4, 2, 1) |
/// | hexagonal close packed | 6 (4, 2, 1), 6 (4, 2, 2) |
/// | icosahedral | 12 (5, 5, 5) |
/// | body-centred cubic | 8 (6, 6, 6), 6 (4, 4, 4) |
///
/// Any other set of bonds gives [`StructureClass::Other`], also that of a simple cubic
/// crystal.
#[derive(Debug, Clone, PartialEq)]
pub struct CommonNeighbors {
    pub classes: Vec<StructureClass>,
    /// Distance below which two atoms are bonded, for the neighbourhood of every atom.
    pub cutoffs: Vec<f64>,
    pub offsets: Vec<usize>,
    pub neighbors: Vec<usize>,
    /// Lattice shift of the image that is the neighbour.
    pub shifts: Vec<[i32; 3]>,
    pub signatures: Vec<[u8; 3]>,
}

impl CommonNeighbors {
    fn new(atoms: usize) -> Self {
        let mut offsets = Vec::with_capacity(atoms + 1);
        offsets.push(0);
        Self {
            classes: Vec::with_capacity(atoms),
            cutoffs: Vec::with_capacity(atoms),
            offsets,
            neighbors: Vec::new(),
            shifts: Vec::new(),
            signatures: Vec::new(),
        }
    }

    /// Append the next atom.
    fn push(&mut self, cutoff: f64, bonds: &[NeighborPair], signatures: &[[u8; 3]]) {
        self.classes.push(class(signatures));
        self.cutoffs.push(cutoff);
        self.neighbors.extend(bonds.iter().map(|p| p.j));
        self.shifts.extend(bonds.iter().map(|p| p.shift));
        self.signatures.extend(signatures);
        self.offsets.push(self.neighbors.len());
    }
}

/// Common-neighbour analysis with the same `cutoff` for every atom.
///
/// Two atoms are bonded when they are closer than `cutoff`. For a close-packed crystal it
/// belongs between the first and the second shell of neighbours, for a body-centred one
/// between the second and the third.
pub fn common_neighbor_analysis(
    sys: &SystemView<'_>,
    cutoff: f64,
) -> Result<CommonNeighbors, DescError> {
    let mut list = build_neighbor_list(sys, cutoff)?;
    let mut all = CommonNeighbors::new(sys.n_atoms());
    for i in 0..sys.n_atoms() {
        let bonds = &mut list.pairs[list.offsets[i]..list.offsets[i + 1]];
        bonds.sort_unstable_by(nearest_first);
        all.push(cutoff, bonds, &signatures(bonds, cutoff));
    }
    Ok(all)
}

/// Common-neighbour analysis with a cutoff from the neighbours of every atom.
///
/// The method is that of Stukowski (doi:10.1088/0965-0393/20/4/045021). The 12 nearest
/// neighbours of an atom are compared with the close-packed and the icosahedral structures,
/// and the 14 nearest with the body-centred one if there is no match. These are the bonds of
/// the atom. Which of them are bonded to each other follows from a cutoff that is
/// `(1 + sqrt(2)) / 2` times
///
/// - the mean distance of the 12 neighbours (equation 6 of the paper), or
/// - the lattice constant of the body-centred crystal, for which `2 / sqrt(3)` times the mean
///   distance of the 8 nearest and the mean distance of the other 6 are averaged. Equation 7
///   of the paper prints the sum of both, which is twice the lattice constant. The cutoff then
///   is not between the second and the third shell, where its equation 5 and its text put it.
///
/// An atom of no class keeps the 12 bonds and their cutoff. With fewer than 12 neighbours it
/// has no bond and the cutoff 0.
pub fn adaptive_common_neighbor_analysis(
    sys: &SystemView<'_>,
) -> Result<CommonNeighbors, DescError> {
    let list = nearest_neighbor_list(sys, 14)?;
    let mut all = CommonNeighbors::new(sys.n_atoms());
    for i in 0..sys.n_atoms() {
        let nearest = list.neighbors_of(i);
        let Some(twelve) = nearest.get(..12) else {
            all.push(0.0, &[], &[]);
            continue;
        };
        let cutoff = 0.5 * (1.0 + SQRT_2) * mean_distance(twelve);
        let of_twelve = signatures(twelve, cutoff);
        if class(&of_twelve) == StructureClass::Other && nearest.len() == 14 {
            let (first, second) = nearest.split_at(8);
            let from_first = 2.0 / 3.0_f64.sqrt() * mean_distance(first);
            let lattice_constant = 0.5 * (from_first + mean_distance(second));
            let cutoff = 0.5 * (1.0 + SQRT_2) * lattice_constant;
            let of_fourteen = signatures(nearest, cutoff);
            if class(&of_fourteen) != StructureClass::Other {
                all.push(cutoff, nearest, &of_fourteen);
                continue;
            }
        }
        all.push(cutoff, twelve, &of_twelve);
    }
    Ok(all)
}

fn mean_distance(neighbors: &[NeighborPair]) -> f64 {
    neighbors.iter().map(|p| p.dist).sum::<f64>() / neighbors.len() as f64
}

fn class(signatures: &[[u8; 3]]) -> StructureClass {
    let count = |signature| signatures.iter().filter(|&&s| s == signature).count();
    match signatures.len() {
        12 => match (count([4, 2, 1]), count([4, 2, 2]), count([5, 5, 5])) {
            (12, 0, 0) => StructureClass::Fcc,
            (6, 6, 0) => StructureClass::Hcp,
            (0, 0, 12) => StructureClass::Icosahedral,
            _ => StructureClass::Other,
        },
        14 if count([6, 6, 6]) == 8 && count([4, 4, 4]) == 6 => StructureClass::Bcc,
        _ => StructureClass::Other,
    }
}

/// Signature of the bond from one atom to each of its `neighbors`.
fn signatures(neighbors: &[NeighborPair], cutoff: f64) -> Vec<[u8; 3]> {
    let count = neighbors.len();
    let mut bonded = vec![false; count * count];
    for a in 0..count {
        for b in 0..a {
            let distance = norm(sub(neighbors[a].vec, neighbors[b].vec));
            // As in a neighbour list, atoms at the same place have no bond.
            let bond = distance > 0.0 && distance < cutoff;
            bonded[a * count + b] = bond;
            bonded[b * count + a] = bond;
        }
    }
    let (mut common, mut bonds) = (Vec::new(), Vec::new());
    (0..count)
        .map(|k| {
            common.clear();
            common.extend((0..count).filter(|&a| bonded[k * count + a]));
            bonds.clear();
            for (place, &a) in common.iter().enumerate() {
                let partners = common[..place].iter();
                let partners = partners.filter(|&&b| bonded[a * count + b]);
                bonds.extend(partners.map(|&b| [a, b]));
            }
            [common.len(), bonds.len(), longest_chain(&bonds)]
                .map(|count| u8::try_from(count).unwrap_or(u8::MAX))
        })
        .collect()
}

/// Number of bonds in the longest chain, or 0 for more than [`CHAIN_BOND_LIMIT`] bonds.
fn longest_chain(bonds: &[[usize; 2]]) -> usize {
    if bonds.len() > CHAIN_BOND_LIMIT {
        return 0;
    }
    // One bit for every atom at the end of a bond.
    let mut atoms = Vec::new();
    let ends: Vec<[u32; 2]> = bonds
        .iter()
        .map(|bond| {
            bond.map(|atom| {
                let place = atoms.iter().position(|&known| known == atom);
                1 << place.unwrap_or_else(|| {
                    atoms.push(atom);
                    atoms.len() - 1
                })
            })
        })
        .collect();
    // Atoms at which a chain of exactly the bonds in `used` can end.
    let mut last = vec![0; 1 << bonds.len()];
    last[0] = u32::MAX;
    let mut longest = 0;
    for used in 0..last.len() {
        if last[used] == 0 {
            continue;
        }
        longest = longest.max(used.count_ones());
        for (k, &[a, b]) in ends.iter().enumerate() {
            if used >> k & 1 == 0 {
                let to_b = if last[used] & a == 0 { 0 } else { b };
                let to_a = if last[used] & b == 0 { 0 } else { a };
                last[used | 1 << k] |= to_a | to_b;
            }
        }
    }
    longest as usize
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::structure::testing::{Crystal, Random, icosahedron};
    use crate::system::CellSpec;

    /// Class of every atom with the signatures of its bonds in ascending order.
    fn sorted(all: &CommonNeighbors) -> Vec<(StructureClass, Vec<[u8; 3]>)> {
        (0..all.classes.len())
            .map(|i| {
                let mut bonds = all.signatures[all.offsets[i]..all.offsets[i + 1]].to_vec();
                bonds.sort_unstable();
                (all.classes[i], bonds)
            })
            .collect()
    }

    #[test]
    fn a_perfect_crystal_has_the_signatures_of_its_structure() {
        let middle = 0.5 * (1.0 + SQRT_2);
        let lattice_constant = 2.0 / 3.0_f64.sqrt();
        for (class, cutoff, bonds) in [
            (StructureClass::Fcc, middle, [(12, [4, 2, 1]), (0, [0; 3])]),
            (
                StructureClass::Hcp,
                middle,
                [(6, [4, 2, 1]), (6, [4, 2, 2])],
            ),
            (
                StructureClass::Bcc,
                middle * lattice_constant,
                [(6, [4, 4, 4]), (8, [6, 6, 6])],
            ),
        ] {
            let want: Vec<[u8; 3]> = bonds
                .iter()
                .flat_map(|&(count, signature)| std::iter::repeat_n(signature, count))
                .collect();
            // The small cells are thinner than the cutoff, so an atom is its own neighbour.
            for cells in [[1, 1, 1], [1, 2, 1], [4, 3, 5]] {
                for scale in [1.0, 2.6e-4, 4.1e6] {
                    let crystal = Crystal::new(class, cells).scaled(scale);
                    let sys = crystal.view();
                    let adaptive = adaptive_common_neighbor_analysis(&sys).unwrap();
                    let fixed = common_neighbor_analysis(&sys, scale * cutoff).unwrap();
                    for all in [&adaptive, &fixed] {
                        assert_eq!(all.classes.len(), sys.n_atoms());
                        for (got, bonds) in sorted(all) {
                            assert_eq!((got, &bonds), (class, &want), "{cells:?} {scale}");
                        }
                        // Half of equation 7 is equation 5, and equation 6 is equation 4.
                        for got in &all.cutoffs {
                            assert!((got / (scale * cutoff) - 1.0).abs() < 1e-14);
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn a_simple_cubic_crystal_and_atoms_with_few_neighbours_have_no_class() {
        let crystal = Crystal::new(StructureClass::SimpleCubic, [3; 3]);
        for all in [
            common_neighbor_analysis(&crystal.view(), 1.2).unwrap(),
            common_neighbor_analysis(&crystal.view(), 1.5).unwrap(),
            adaptive_common_neighbor_analysis(&crystal.view()).unwrap(),
        ] {
            assert!(all.classes.iter().all(|&c| c == StructureClass::Other));
        }
        let twelve: Vec<_> = (0..12).map(|k| [f64::from(k), 0.0, 0.0]).collect();
        let sys = SystemView::new(&twelve, None, CellSpec::Free, None).unwrap();
        let all = adaptive_common_neighbor_analysis(&sys).unwrap();
        assert_eq!(all.classes, [StructureClass::Other; 12]);
        assert_eq!(all.cutoffs, [0.0; 12]);
        assert_eq!(all.offsets, [0; 13]);
        let nothing = SystemView::new(&[], None, CellSpec::Free, None).unwrap();
        for all in [
            common_neighbor_analysis(&nothing, 1.0).unwrap(),
            adaptive_common_neighbor_analysis(&nothing).unwrap(),
        ] {
            assert_eq!(all, CommonNeighbors::new(0));
        }
    }

    /// Length of the longest chain from a walk over all of them.
    fn longest_walk(bonds: &[[usize; 2]]) -> usize {
        fn walk(bonds: &[[usize; 2]], used: &mut Vec<bool>, at: usize) -> usize {
            let mut longest = 0;
            for k in 0..bonds.len() {
                if !used[k] && bonds[k].contains(&at) {
                    used[k] = true;
                    let next = bonds[k][0] + bonds[k][1] - at;
                    longest = longest.max(1 + walk(bonds, used, next));
                    used[k] = false;
                }
            }
            longest
        }
        let starts = bonds.as_flattened().iter();
        let walks = starts.map(|&at| walk(bonds, &mut vec![false; bonds.len()], at));
        walks.max().unwrap_or(0)
    }

    #[test]
    fn a_nearest_neighbour_can_have_nearer_ones() {
        let mut positions = icosahedron();
        positions.extend([[0.0; 3], [9.0, 0.0, 0.0]]);
        let sys = SystemView::new(&positions, None, CellSpec::Free, None).unwrap();
        let found = adaptive_common_neighbor_analysis(&sys).unwrap();
        // The last atom has bonds to 12 atoms, and none of these has one to it.
        assert_eq!(found.offsets[14] - found.offsets[13], 12);
        assert!(!found.neighbors[..found.offsets[13]].contains(&13));
    }

    #[test]
    fn the_longest_chain_is_that_of_a_walk_over_all_chains() {
        let mut random = Random::new(9);
        let mut seen = [0; CHAIN_BOND_LIMIT + 1];
        for round in 0..600 {
            let mut pairs: Vec<[usize; 2]> =
                (0..7).flat_map(|a| (0..a).map(move |b| [a, b])).collect();
            random.shuffle(&mut pairs);
            pairs.truncate(round % 11);
            let want = longest_walk(&pairs);
            assert_eq!(longest_chain(&pairs), want, "{pairs:?}");
            seen[want] += 1;
        }
        assert!(seen[..10].iter().all(|&count| count > 0), "{seen:?}");
    }

    #[test]
    fn a_chain_is_searched_up_to_the_limit() {
        // Two atoms near the centre of an octahedron, whose twelve edges are one chain.
        let mut pos = vec![[0.0, 0.0, 0.1], [0.0, 0.0, -0.1]];
        for k in 0..3 {
            for end in [-1.0, 1.0] {
                let mut p = [0.0; 3];
                p[k] = end;
                pos.push(p);
            }
        }
        for (end, want) in [(1.0, [6, 12, 12]), (0.7, [6, 13, 0])] {
            pos[2][0] = -end;
            pos[3][0] = end;
            let sys = SystemView::new(&pos, None, CellSpec::Free, None).unwrap();
            let all = common_neighbor_analysis(&sys, 1.5).unwrap();
            assert_eq!((all.neighbors[0], all.signatures[0]), (1, want));
        }
    }

    #[test]
    fn large_numbers_are_given_as_255() {
        // Every pair has the other 24 atoms as common neighbours, with 276 bonds between them.
        let mut random = Random::new(15);
        let pos = [(); 26].map(|_| [0; 3].map(|_| 0.5 * random.uniform()));
        let sys = SystemView::new(&pos, None, CellSpec::Free, None).unwrap();
        let all = common_neighbor_analysis(&sys, 1.0).unwrap();
        assert_eq!(all.signatures, [[24, 255, 0]; 26 * 25]);
    }

    #[test]
    fn atoms_at_the_same_place_are_not_bonded() {
        let pos = [[0.0; 3], [1.0, 0.0, 0.0], [0.5, 0.8, 0.0], [0.5, 0.8, 0.0]];
        let sys = SystemView::new(&pos, None, CellSpec::Free, None).unwrap();
        let all = common_neighbor_analysis(&sys, 1.1).unwrap();
        assert_eq!(all.neighbors[..3], [2, 3, 1]);
        assert_eq!(all.signatures[..3], [[1, 0, 0], [1, 0, 0], [2, 0, 0]]);
        assert_eq!(all.offsets, [0, 3, 6, 8, 10]);
    }

    #[test]
    fn signatures_are_those_of_a_loop_over_all_atoms_and_images() {
        let mut random = Random::new(21);
        let vectors = [[4.1, 0.0, 0.0], [0.7, 3.6, 0.0], [-0.4, 0.9, 4.4]];
        for (periodic, atoms) in [([true; 3], 9), ([true, false, true], 14), ([false; 3], 25)] {
            let pos: Vec<[f64; 3]> = (0..atoms)
                .map(|_| [0; 3].map(|_| 4.0 * random.uniform()))
                .collect();
            let cell = CellSpec::Triclinic { vectors, periodic };
            let sys = SystemView::new(&pos, None, cell, None).unwrap();
            for cutoff in [1.7, 2.3] {
                let all = common_neighbor_analysis(&sys, cutoff).unwrap();
                let reach = periodic.map(|p| if p { -3..=3 } else { 0..=0 });
                let mut images = Vec::new();
                for (j, p) in pos.iter().enumerate() {
                    for a in reach[0].clone() {
                        for b in reach[1].clone() {
                            for c in reach[2].clone() {
                                let shift = [a, b, c];
                                let place = [0, 1, 2].map(|k| {
                                    let image = |l: usize| f64::from(shift[l]) * vectors[l][k];
                                    p[k] + image(0) + image(1) + image(2)
                                });
                                images.push((j, shift, place));
                            }
                        }
                    }
                }
                let near = |p: [f64; 3]| {
                    let bonded = move |q: [f64; 3]| (1e-9..cutoff).contains(&norm(sub(p, q)));
                    images.iter().filter(move |image| bonded(image.2))
                };
                let mut bonds = 0;
                for i in 0..atoms {
                    let mut want: Vec<_> = near(pos[i])
                        .map(|&(j, shift, place)| {
                            let common: Vec<_> = near(pos[i])
                                .filter(|c| near(place).any(|d| c.0 == d.0 && c.1 == d.1))
                                .collect();
                            let mut pairs = Vec::new();
                            for (a, p) in common.iter().enumerate() {
                                for (b, q) in common[..a].iter().enumerate() {
                                    if near(p.2).any(|d| q.0 == d.0 && q.1 == d.1) {
                                        pairs.push([a, b]);
                                    }
                                }
                            }
                            let chain = if pairs.len() > CHAIN_BOND_LIMIT {
                                0
                            } else {
                                longest_walk(&pairs)
                            };
                            let counts = [common.len(), pairs.len(), chain];
                            (j, shift, counts.map(|count| count as u8))
                        })
                        .collect();
                    want.sort_unstable();
                    let mut got: Vec<_> = (all.offsets[i]..all.offsets[i + 1])
                        .map(|k| (all.neighbors[k], all.shifts[k], all.signatures[k]))
                        .collect();
                    got.sort_unstable();
                    assert_eq!(got, want, "atom {i} at cutoff {cutoff}");
                    bonds += got.len();
                }
                assert!(bonds > 2 * atoms, "{bonds}");
            }
        }
    }
}
