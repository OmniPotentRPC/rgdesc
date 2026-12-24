//! Rings of three, four and five atoms in a cluster.

use crate::error::DescError;
use crate::neighbors::build_neighbor_list;
use crate::system::SystemView;

/// Rings of three, four and five bonded atoms in which no other two atoms are bonded.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RingCensus {
    /// Number of triangles, squares and pentagons.
    pub counts: [usize; 3],
    /// The number of them that go through every atom.
    pub atoms: Vec<[u32; 3]>,
}

/// Count the rings of three, four and five atoms, each of them once.
///
/// Two atoms are bonded when they are closer than `cutoff`. Without a bond across it, a ring
/// of at most five atoms is a shortest-path ring of Franzblau (doi:10.1103/PhysRevB.44.4925):
/// no way between two of its atoms is shorter than the one along the ring.
///
/// A periodic system is refused, because a ring through images of an atom is not one of its
/// bonded atoms.
pub fn ring_census(sys: &SystemView<'_>, cutoff: f64) -> Result<RingCensus, DescError> {
    if sys.cell.is_periodic() {
        return Err(DescError::Unsupported(
            "a ring census needs a system without a periodic axis".into(),
        ));
    }
    let list = build_neighbor_list(sys, cutoff)?;
    let bonded: Vec<Vec<usize>> = (0..list.n_atoms())
        .map(|i| {
            let mut row: Vec<_> = list.neighbors_of(i).iter().map(|p| p.j).collect();
            row.sort_unstable();
            row
        })
        .collect();
    let bond = |a: usize, b: usize| bonded[a].binary_search(&b).is_ok();
    let mut census = RingCensus {
        counts: [0; 3],
        atoms: vec![[0; 3]; bonded.len()],
    };
    let mut add = |ring: &[usize]| {
        census.counts[ring.len() - 3] += 1;
        for &atom in ring {
            census.atoms[atom][ring.len() - 3] += 1;
        }
    };
    // `a` is the lowest atom of a ring, and `b < e` are its neighbours in the ring.
    for a in 0..bonded.len() {
        let above = |atom: usize| {
            let row = &bonded[atom];
            &row[row.partition_point(|&other| other <= a)..]
        };
        for (place, &e) in above(a).iter().enumerate() {
            for &b in &above(a)[..place] {
                if bond(b, e) {
                    add(&[a, b, e]);
                    continue;
                }
                for &c in above(b).iter().filter(|&&c| !bond(a, c)) {
                    if bond(c, e) {
                        add(&[a, b, c, e]);
                        continue;
                    }
                    for &d in above(e) {
                        if bond(c, d) && !bond(a, d) && !bond(b, d) {
                            add(&[a, b, c, d, e]);
                        }
                    }
                }
            }
        }
    }
    Ok(census)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::structure::testing::{Random, cuboctahedron, icosahedron};
    use crate::system::CellSpec;
    use crate::vec3::{norm, sub};

    fn census(pos: &[[f64; 3]], cutoff: f64) -> RingCensus {
        let sys = SystemView::new(pos, None, CellSpec::Free, None).unwrap();
        ring_census(&sys, cutoff).unwrap()
    }

    #[test]
    fn rings_of_polyhedra_are_their_faces_and_their_belts() {
        // Every edge of the icosahedron is longer than the way to its centre. The centre makes
        // a triangle with each of its 30 edges, next to 20 faces. A ring of five surrounds
        // each corner, and any smaller belt has a bond across it.
        let shell = icosahedron();
        let with_centre: Vec<_> = std::iter::once([0.0; 3]).chain(shell.clone()).collect();
        assert_eq!(census(&shell, 1.2).counts, [20, 0, 12]);
        let all = census(&with_centre, 1.2);
        assert_eq!(all.counts, [50, 0, 12]);
        assert_eq!(all.atoms[0], [30, 0, 0]);
        assert!(all.atoms[1..].iter().all(|&rings| rings == [10, 0, 5]));
        // The cuboctahedron has 8 triangles and 6 squares, and 24 edges.
        let shell = cuboctahedron();
        let with_centre: Vec<_> = std::iter::once([0.0; 3]).chain(shell.clone()).collect();
        assert_eq!(census(&shell, 1.2).counts[..2], [8, 6]);
        let all = census(&with_centre, 1.2);
        assert_eq!(all.counts, [32, 6, 0]);
        assert_eq!(all.atoms[0], [24, 0, 0]);
        assert!(all.atoms[1..].iter().all(|&rings| rings == [6, 2, 0]));
    }

    #[test]
    fn rings_are_those_among_all_sets_of_atoms() {
        let mut random = Random::new(13);
        let mut total = [0; 3];
        for _ in 0..100 {
            // Atoms that keep a distance make as many large rings as small ones.
            let mut pos: Vec<[f64; 3]> = Vec::new();
            while pos.len() < 14 {
                let p = [2.4, 2.4, 1.5].map(|edge| edge * random.uniform());
                if pos.iter().all(|&q| norm(sub(p, q)) > 0.8) {
                    pos.push(p);
                }
            }
            let mut want = RingCensus {
                counts: [0; 3],
                atoms: vec![[0; 3]; pos.len()],
            };
            for set in 0..1_u32 << pos.len() {
                let size = set.count_ones() as usize;
                if !(3..=5).contains(&size) {
                    continue;
                }
                let atoms: Vec<usize> = (0..pos.len()).filter(|k| set >> k & 1 == 1).collect();
                let bonds = |a: usize| {
                    let near = |&&b: &&usize| b != a && norm(sub(pos[a], pos[b])) < 1.2;
                    atoms.iter().filter(near).count()
                };
                // With two bonds at each of five or fewer atoms, there is one ring.
                if atoms.iter().all(|&a| bonds(a) == 2) {
                    want.counts[size - 3] += 1;
                    for a in atoms {
                        want.atoms[a][size - 3] += 1;
                    }
                }
            }
            assert_eq!(census(&pos, 1.2), want);
            for k in 0..3 {
                total[k] += want.counts[k];
            }
        }
        assert!(total.iter().all(|&count| count > 100), "{total:?}");
    }

    #[test]
    fn a_periodic_system_is_refused_and_an_open_cell_is_not() {
        let pos = icosahedron();
        for periodic in [[false; 3], [false, true, false]] {
            let cell = CellSpec::Orthorhombic {
                lengths: [9.0; 3],
                periodic,
            };
            let sys = SystemView::new(&pos, None, cell, None).unwrap();
            match ring_census(&sys, 1.2) {
                Ok(all) => assert_eq!((all.counts, periodic[1]), ([20, 0, 12], false)),
                Err(error) => assert!(periodic[1], "{error}"),
            }
        }
    }
}
