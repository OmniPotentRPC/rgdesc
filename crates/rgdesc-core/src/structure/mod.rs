//! Structural class of every atom of a cluster or a periodic cell.
//!
//! - [`common_neighbor_analysis`] and [`adaptive_common_neighbor_analysis`] classify an atom by
//!   the bonds around it, and give the signature of every bond.
//! - [`polyhedral_template_matching`] compares the neighbours of an atom with ideal structures.
//!   It also gives the orientation and the distance of the nearest neighbours, and it holds for
//!   larger displacements of the atoms.
//! - [`ring_census`] counts the rings of three, four and five atoms of a cluster.
//!
//! Neighbours are images: in a small cell, an atom can be a neighbour of itself or of another
//! atom several times.

mod cna;
mod fit;
mod hull;
mod ptm;
mod rings;
mod templates;
#[cfg(test)]
mod testing;

pub use cna::{
    CHAIN_BOND_LIMIT, CommonNeighbors, adaptive_common_neighbor_analysis, common_neighbor_analysis,
};
pub use ptm::{TemplateMatch, polyhedral_template_matching};
pub use rings::{RingCensus, ring_census};

/// Structural class of an atom. The numbers are those of the C interface.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u32)]
pub enum StructureClass {
    /// Face-centred cubic.
    Fcc = 0,
    /// Hexagonal close packed.
    Hcp = 1,
    /// Body-centred cubic.
    Bcc = 2,
    /// Centre of an icosahedron.
    Icosahedral = 3,
    /// Simple cubic.
    SimpleCubic = 4,
    /// None of these.
    Other = 5,
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::system::{CellSpec, SystemView};
    use std::f64::consts::SQRT_2;

    #[test]
    fn a_position_that_is_not_finite_is_refused() {
        for bad in [f64::NAN, f64::INFINITY] {
            let mut pos = testing::icosahedron();
            pos[7][1] = bad;
            for periodic in [[false; 3], [true; 3]] {
                let cell = CellSpec::Orthorhombic {
                    lengths: [9.0; 3],
                    periodic,
                };
                let sys = SystemView::new(&pos, None, cell, None).unwrap();
                assert!(common_neighbor_analysis(&sys, 1.2).is_err());
                assert!(adaptive_common_neighbor_analysis(&sys).is_err());
                assert!(polyhedral_template_matching(&sys, 0.1).is_err());
                assert!(ring_census(&sys, 1.2).is_err());
            }
        }
    }

    /// Displacements of 6 % of the nearest distance: the bonds lose more atoms with one cutoff
    /// than with a cutoff for every atom, and the closest template keeps nearly all of them.
    #[test]
    fn the_closest_template_holds_for_larger_displacements() {
        for class in [
            StructureClass::Fcc,
            StructureClass::Hcp,
            StructureClass::Bcc,
        ] {
            let crystal = testing::Crystal::new(class, [8; 3]);
            let crystal = crystal.displaced(&mut testing::Random::new(5), 0.06);
            let sys = crystal.view();
            let share = |classes: Vec<StructureClass>| {
                let same = classes.iter().filter(|&&c| c == class).count();
                same as f64 / classes.len() as f64
            };
            // Half way between two shells: the first and the second, for bcc the second and the
            // third.
            let shell = match class {
                StructureClass::Bcc => 2.0 / 3.0_f64.sqrt(),
                _ => 1.0,
            };
            let cutoff = 0.5 * (1.0 + SQRT_2) * shell;
            let fixed = share(common_neighbor_analysis(&sys, cutoff).unwrap().classes);
            let adaptive = share(adaptive_common_neighbor_analysis(&sys).unwrap().classes);
            let matches = polyhedral_template_matching(&sys, f64::INFINITY).unwrap();
            let template = share(matches.iter().map(|m| m.class).collect());
            let shares = format!("{class:?}: {fixed} {adaptive} {template}");
            assert!(fixed + 0.02 < adaptive, "{shares}");
            assert!(adaptive + 0.05 < template, "{shares}");
            assert!(template > 0.95, "{shares}");
        }
    }
}
