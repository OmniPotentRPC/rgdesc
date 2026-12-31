//! Polyhedral template matching.

use super::StructureClass;
use super::fit::{Fit, compose};
use super::hull::{MAX_VERTICES, Sphere};
use super::templates::Catalogue;
use crate::error::DescError;
use crate::neighbors::nearest_neighbor_list;
use crate::system::SystemView;

/// The template that is closest to the neighbours of an atom.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TemplateMatch {
    /// Class of the template, or [`StructureClass::Other`] when `rmsd` is above the limit.
    pub class: StructureClass,
    /// Root of the mean squared distance between the atoms and the points of the template, in
    /// units of the mean distance of the neighbours in the template. Infinite when no template
    /// has a hull like that of the neighbours.
    pub rmsd: f64,
    /// Unit quaternion `[w, x, y, z]` of the rotation from the template to the atoms: the one
    /// with the smallest angle among those that differ by a symmetry of the template.
    pub quaternion: [f64; 4],
    /// Distance of the nearest neighbours in the template that is scaled to the atoms.
    pub nearest_distance: f64,
}

/// Compare the neighbours of every atom with the ideal structures.
///
/// The templates are simple cubic (6 nearest neighbours), face-centred cubic, hexagonal close
/// packed and icosahedral (12), and body-centred cubic (14). Larsen, Schmidt and Schiøtz
/// (doi:10.1088/0965-0393/24/5/055007) introduced the method: the convex hull of the
/// neighbours says which neighbour takes the place of which point of a template, and the
/// template with the smallest `rmsd` gives the class. Each number of neighbours is taken
/// from the nearest ones of the atom. An atom outside the hull of its neighbours, as at a
/// surface, matches no template.
///
/// Above `rmsd_max` the class is [`StructureClass::Other`], and the other numbers stay those
/// of the closest template. The limit can be infinite.
///
/// The cubic templates have the axes of the unit cell along the coordinates. The layers of the
/// hexagonal one are normal to `z`, with a neighbour along `x`. The icosahedron has its corners
/// in the directions `(0, ±1, ±(1 + sqrt(5)) / 2)` and their cyclic permutations. In a
/// hexagonal crystal the atoms of every other layer have neighbours that are turned by 60
/// degrees about the normal of the layers, and so are their rotations.
pub fn polyhedral_template_matching(
    sys: &SystemView<'_>,
    rmsd_max: f64,
) -> Result<Vec<TemplateMatch>, DescError> {
    if rmsd_max.is_nan() || rmsd_max < 0.0 {
        return Err(DescError::InvalidConfig(format!(
            "rmsd_max must not be negative, got {rmsd_max}"
        )));
    }
    let list = nearest_neighbor_list(sys, MAX_VERTICES)?;
    let catalogue = Catalogue::get();
    let matched = (0..list.n_atoms()).map(|i| {
        let neighbors: Vec<_> = list.neighbors_of(i).iter().map(|p| p.vec).collect();
        let mut closest = closest(&neighbors, catalogue);
        if closest.rmsd > rmsd_max {
            closest.class = StructureClass::Other;
        }
        closest
    });
    Ok(matched.collect())
}

/// The closest template for `neighbors`, nearest first.
fn closest(neighbors: &[[f64; 3]], catalogue: &Catalogue) -> TemplateMatch {
    let mut best = TemplateMatch {
        class: StructureClass::Other,
        rmsd: f64::INFINITY,
        quaternion: [1.0, 0.0, 0.0, 0.0],
        nearest_distance: f64::NAN,
    };
    for count in [6, 12, MAX_VERTICES] {
        let Some(sphere) = neighbors.get(..count).and_then(Sphere::hull) else {
            continue;
        };
        let (code, walks) = sphere.code();
        for placement in catalogue.placements(&code) {
            let template = &catalogue.templates[placement.template];
            // Walks with the same code meet the corresponding points in the same order.
            let mut pairs = [([0.0; 3], [0.0; 3]); MAX_VERTICES];
            for (pair, (&w, &v)) in pairs.iter_mut().zip(placement.order.iter().zip(&walks[0])) {
                *pair = (template.points[w as usize], neighbors[v as usize]);
            }
            let fit = Fit::new(&pairs[..count]);
            let rmsd = fit.residual / template.mean_distance;
            if rmsd < best.rmsd {
                let turns = template.rotations.iter();
                let turned = turns.map(|&turn| compose(fit.rotation, turn));
                let smallest = turned.max_by(|a, b| a[0].abs().total_cmp(&b[0].abs()));
                best = TemplateMatch {
                    class: template.class,
                    rmsd,
                    quaternion: smallest
                        .map_or(fit.rotation, |q| q.map(|x| x * 1.0_f64.copysign(q[0]))),
                    nearest_distance: fit.unit,
                };
            }
        }
    }
    best
}

#[cfg(test)]
#[allow(clippy::disallowed_methods)]
mod tests {
    use super::*;
    use crate::structure::fit::Quaternion;
    use crate::structure::testing::{Crystal, Random, icosahedron};
    use crate::system::CellSpec;

    const CRYSTALS: [StructureClass; 4] = [
        StructureClass::SimpleCubic,
        StructureClass::Fcc,
        StructureClass::Hcp,
        StructureClass::Bcc,
    ];

    fn template(class: StructureClass) -> &'static crate::structure::templates::Template {
        let templates = &Catalogue::get().templates;
        templates.iter().find(|t| t.class == class).unwrap()
    }

    /// Angle in radians between two rotations of a crystal that has the symmetry `turns`.
    fn angle(a: Quaternion, b: Quaternion, turns: &[Quaternion]) -> f64 {
        let cosine = |turn: &Quaternion| {
            let b = compose(b, *turn);
            (0..4).map(|k| a[k] * b[k]).sum::<f64>().abs()
        };
        2.0 * turns.iter().map(cosine).fold(0.0, f64::max).min(1.0).acos()
    }

    /// Rotations of a crystal: those of the template, and for the two kinds of layers of the
    /// hexagonal one a sixth of a turn as well.
    fn symmetry(class: StructureClass) -> Vec<Quaternion> {
        let mut turns = template(class).rotations.clone();
        if class == StructureClass::Hcp {
            let sixth = [0.75_f64.sqrt(), 0.0, 0.0, 0.5];
            turns.extend(turns.clone().into_iter().map(|turn| compose(sixth, turn)));
        }
        turns
    }

    #[test]
    fn a_perfect_crystal_is_found_in_every_orientation_size_and_place() {
        let mut random = Random::new(31);
        for class in CRYSTALS {
            for (cells, scale, origin) in [
                ([1, 1, 1], 1.0, [0.0; 3]),
                ([2, 1, 3], 2.6e-4, [0.0; 3]),
                ([4, 4, 4], 2.5, [0.3, 0.7, 1.1]),
                ([4, 4, 4], 2.5, [5000.3, 1000.7, -2000.1]),
                ([3, 4, 5], 7.0e3, [0.3, 0.7, 1.1]),
            ] {
                let rotation = random.rotation();
                let crystal = Crystal::new(class, cells);
                let crystal = crystal.scaled(scale).turned(rotation).moved(origin);
                // Rounding of the coordinates in units of the nearest distance.
                let far = origin.iter().fold(0.0, |a: f64, x| a.max(x.abs())) / scale;
                let rounding = 1e-14 * (10.0 + far);
                let all = polyhedral_template_matching(&crystal.view(), f64::INFINITY).unwrap();
                assert_eq!(all.len(), crystal.positions.len());
                for found in all {
                    assert_eq!(found.class, class, "{found:?} {cells:?} {scale} {origin:?}");
                    assert!(found.rmsd < rounding, "{found:?}");
                    assert!((found.nearest_distance / scale - 1.0).abs() < rounding);
                    let turned = angle(found.quaternion, rotation, &symmetry(class));
                    // The arc cosine of a number next to one has half of its digits.
                    assert!(turned < 1e-7 + 10.0 * rounding, "{class:?} {turned}");
                }
            }
        }
    }

    #[test]
    fn a_small_displacement_changes_neither_class_nor_orientation() {
        let mut random = Random::new(37);
        for class in CRYSTALS {
            let rotation = random.rotation();
            let crystal = Crystal::new(class, [5; 3]).turned(rotation);
            let crystal = crystal.displaced(&mut random, 0.04);
            for found in polyhedral_template_matching(&crystal.view(), f64::INFINITY).unwrap() {
                assert_eq!(found.class, class);
                assert!((0.005..0.12).contains(&found.rmsd), "{found:?}");
                assert!((found.nearest_distance - 1.0).abs() < 0.08, "{found:?}");
                assert!(angle(found.quaternion, rotation, &symmetry(class)) < 0.15);
            }
        }
    }

    #[test]
    fn the_quaternion_has_the_smallest_angle_of_its_kind() {
        let mut random = Random::new(41);
        for class in CRYSTALS {
            for _ in 0..20 {
                let crystal = Crystal::new(class, [1; 3]).turned(random.rotation());
                let all = polyhedral_template_matching(&crystal.view(), 0.1).unwrap();
                let q = all[0].quaternion;
                assert!((q.iter().map(|x| x * x).sum::<f64>() - 1.0).abs() < 1e-14);
                for &turn in &template(class).rotations {
                    assert!(q[0] >= compose(q, turn)[0].abs() - 1e-14);
                }
            }
        }
    }

    #[test]
    fn only_the_centre_of_an_icosahedron_has_a_class() {
        let pos: Vec<_> = std::iter::once([0.0; 3]).chain(icosahedron()).collect();
        let sys = SystemView::new(&pos, None, CellSpec::Free, None).unwrap();
        let all = polyhedral_template_matching(&sys, f64::INFINITY).unwrap();
        assert_eq!(all[0].class, StructureClass::Icosahedral);
        assert!(all[0].rmsd < 1e-14);
        for corner in &all[1..] {
            assert_eq!(corner.class, StructureClass::Other);
            assert_eq!(corner.rmsd, f64::INFINITY);
            assert_eq!(corner.quaternion, [1.0, 0.0, 0.0, 0.0]);
            assert!(corner.nearest_distance.is_nan());
        }
    }

    #[test]
    fn the_limit_takes_the_class_and_leaves_the_numbers() {
        let mut random = Random::new(43);
        let crystal = Crystal::new(StructureClass::Fcc, [4; 3]).displaced(&mut random, 0.03);
        let sys = crystal.view();
        let all = polyhedral_template_matching(&sys, f64::INFINITY).unwrap();
        assert!(all.iter().all(|found| found.class == StructureClass::Fcc));
        let mut sizes: Vec<f64> = all.iter().map(|found| found.rmsd).collect();
        sizes.sort_by(f64::total_cmp);
        let limit = sizes[sizes.len() / 2];
        let limited = polyhedral_template_matching(&sys, limit).unwrap();
        for (free, found) in all.iter().zip(&limited) {
            let mut want = *free;
            if free.rmsd > limit {
                want.class = StructureClass::Other;
            }
            assert_eq!(*found, want);
        }
        let inside = limited.iter().filter(|m| m.class == StructureClass::Fcc);
        assert_eq!(inside.count(), 129);
        for limit in [-1e-9, f64::NAN, f64::NEG_INFINITY] {
            assert!(matches!(
                polyhedral_template_matching(&sys, limit),
                Err(DescError::InvalidConfig(_))
            ));
        }
    }

    #[test]
    fn the_order_of_the_atoms_changes_nothing() {
        let mut random = Random::new(47);
        for class in CRYSTALS {
            let crystal = Crystal::new(class, [4; 3]).displaced(&mut random, 0.08);
            let mut order: Vec<usize> = (0..crystal.positions.len()).collect();
            random.shuffle(&mut order);
            let mut other = crystal.clone();
            other.positions = order.iter().map(|&i| crystal.positions[i]).collect();
            let one = polyhedral_template_matching(&crystal.view(), 0.2).unwrap();
            let two = polyhedral_template_matching(&other.view(), 0.2).unwrap();
            let mut matched = 0;
            for (found, &i) in two.iter().zip(&order) {
                let want = &one[i];
                assert_eq!(found.class, want.class);
                if want.rmsd == f64::INFINITY {
                    assert_eq!(found.rmsd, want.rmsd);
                    continue;
                }
                assert!((found.rmsd - want.rmsd).abs() < 1e-13);
                assert!((found.nearest_distance - want.nearest_distance).abs() < 1e-13);
                assert!(angle(found.quaternion, want.quaternion, &[[1.0, 0.0, 0.0, 0.0]]) < 1e-6);
                matched += 1;
            }
            assert!(matched > one.len() / 2, "{class:?} {matched}");
        }
    }
}
