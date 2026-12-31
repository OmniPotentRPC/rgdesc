//! Neighbours of an atom in the ideal structures, and every triangulation of their hulls.

use super::StructureClass;
use super::fit::{Quaternion, best_rotation, rotate};
use super::hull::{Code, Sphere, Walk};
use crate::vec3::{cross, dot, norm, sub};
use rgsafemath_core::{hypot_certified, sincospi_certified};
use std::collections::HashMap;
use std::sync::OnceLock;

/// Distances of the templates agree up to rounding or differ by much more than this.
const SAME: f64 = 1e-9;

pub(super) struct Template {
    pub(super) class: StructureClass,
    /// Neighbours of an atom at the origin, the nearest at a distance of one.
    pub(super) points: Vec<[f64; 3]>,
    pub(super) mean_distance: f64,
    /// The rotations that turn the points into each other.
    pub(super) rotations: Vec<Quaternion>,
}

/// Points of a template in the order of a walk over one of its triangulations.
#[derive(PartialEq)]
pub(super) struct Placement {
    pub(super) template: usize,
    pub(super) order: Walk,
}

/// The templates, and the placements for the code of a triangulated hull.
pub(super) struct Catalogue {
    pub(super) templates: Vec<Template>,
    placements: HashMap<Code, Vec<Placement>>,
}

impl Catalogue {
    pub(super) fn get() -> &'static Self {
        static CATALOGUE: OnceLock<Catalogue> = OnceLock::new();
        CATALOGUE.get_or_init(Self::new)
    }

    /// Placements of the templates that a hull with this code can have. Those that differ by
    /// a rotation of the template are listed once.
    pub(super) fn placements(&self, code: &Code) -> &[Placement] {
        self.placements.get(code).map_or(&[], Vec::as_slice)
    }

    fn new() -> Self {
        let mut templates = Vec::new();
        let mut placements: HashMap<Code, Vec<Placement>> = HashMap::new();
        for class in [
            StructureClass::SimpleCubic,
            StructureClass::Fcc,
            StructureClass::Hcp,
            StructureClass::Icosahedral,
            StructureClass::Bcc,
        ] {
            let points = points(class);
            let symmetry = rotations(&points);
            for sphere in triangulations(&points) {
                let (code, walks) = sphere.code();
                let known = placements.entry(code).or_default();
                for walk in walks {
                    // The first of the orders that a rotation turns into each other.
                    let turned = symmetry
                        .iter()
                        .map(|(_, image)| walk.map(|v| image[v as usize]));
                    let placement = Placement {
                        template: templates.len(),
                        order: turned.fold(walk, Ord::min),
                    };
                    if !known.contains(&placement) {
                        known.push(placement);
                    }
                }
            }
            templates.push(Template {
                class,
                mean_distance: points.iter().map(|&p| norm(p)).sum::<f64>() / points.len() as f64,
                points,
                rotations: symmetry.into_iter().map(|(rotation, _)| rotation).collect(),
            });
        }
        Self {
            templates,
            placements,
        }
    }
}

fn points(class: StructureClass) -> Vec<[f64; 3]> {
    // Every choice of signs for the coordinates that are not zero.
    let signs = |p: [f64; 3]| {
        let mut all = vec![p];
        for k in (0..3).filter(|&k| p[k] != 0.0) {
            for i in 0..all.len() {
                let mut q = all[i];
                q[k] = -q[k];
                all.push(q);
            }
        }
        all
    };
    let turns = |[x, y, z]: [f64; 3]| [[x, y, z], [z, x, y], [y, z, x]].into_iter();
    match class {
        StructureClass::SimpleCubic => turns([1.0, 0.0, 0.0]).flat_map(signs).collect(),
        StructureClass::Fcc => {
            let half = 0.5_f64.sqrt();
            turns([half, half, 0.0]).flat_map(signs).collect()
        }
        StructureClass::Hcp => {
            // Six neighbours in the layer of the atom, and three each in the same places of
            // the layers above and below.
            let turned = |[x, y, z]: [f64; 3], sixths: usize| {
                let (sine, cosine) = sincospi_certified(sixths as f64 / 3.0);
                [cosine * x - sine * y, sine * x + cosine * y, z]
            };
            let height = (2.0_f64 / 3.0).sqrt();
            let beside = [0.5, 0.5 / 3.0_f64.sqrt()];
            let mut all: Vec<_> = (0..6).map(|k| turned([1.0, 0.0, 0.0], k)).collect();
            for z in [height, -height] {
                all.extend([0, 2, 4].map(|k| turned([beside[0], beside[1], z], k)));
            }
            all
        }
        StructureClass::Icosahedral => {
            let golden = 0.5 * (1.0 + 5.0_f64.sqrt());
            let radius = hypot_certified(golden, 1.0);
            let corner = [0.0, 1.0 / radius, golden / radius];
            turns(corner).flat_map(signs).collect()
        }
        StructureClass::Bcc => {
            let third = 3.0_f64.sqrt().recip();
            let mut all = signs([third; 3]);
            all.extend(turns([2.0 * third, 0.0, 0.0]).flat_map(signs));
            all
        }
        StructureClass::Other => Vec::new(),
    }
}

/// The rotations that turn `points` into each other, with the image of every point.
fn rotations(points: &[[f64; 3]]) -> Vec<(Quaternion, Vec<u8>)> {
    let mut all = Vec::new();
    // The images of two points that are not on one line with the origin fix a rotation.
    let first = points[0];
    let Some(second) = points.iter().position(|&p| norm(cross(first, p)) > SAME) else {
        return all;
    };
    let from = [first, points[second], cross(first, points[second])];
    for (i, &a) in points.iter().enumerate() {
        for (j, &b) in points.iter().enumerate() {
            let rotation = best_rotation(from.into_iter().zip([a, b, cross(a, b)]));
            let image: Option<Vec<u8>> = points
                .iter()
                .map(|&p| {
                    let turned = rotate(rotation, p);
                    let place = |&q: &[f64; 3]| norm(sub(q, turned)) < SAME;
                    points.iter().position(place).map(|k| k as u8)
                })
                .collect();
            if let Some(image) = image
                && [image[0], image[second]] == [i as u8, j as u8]
            {
                all.push((rotation, image));
            }
        }
    }
    all
}

/// Every way to cut the faces of the hull of `points` into triangles.
fn triangulations(points: &[[f64; 3]]) -> impl Iterator<Item = Sphere> {
    // The faces of the templates have three or four corners.
    let mut triangles = Vec::new();
    let mut quadrangles = Vec::new();
    if let Some(sphere) = Sphere::hull(points) {
        for [a, b, c] in sphere.faces() {
            // The quadrangle that is cut from `a` to `c`, if `[a, b, c]` is a half of one.
            let quadrangle = [[a, b, c], [b, c, a], [c, a, b]]
                .into_iter()
                .find_map(|[a, b, c]| {
                    let d = sphere.after(a, c);
                    let [p, q, r, s] = [a, b, c, d].map(|v| points[v as usize]);
                    let volume = dot(sub(q, p), cross(sub(r, p), sub(s, p)));
                    (volume.abs() < SAME).then_some([a, b, c, d])
                });
            match quadrangle {
                None => triangles.push([a, b, c]),
                // The other half gives the same corners from `c` on.
                Some(corners) if corners[0] < corners[2] => quadrangles.push(corners),
                Some(_) => {}
            }
        }
    }
    let count = points.len();
    (0..1_u32 << quadrangles.len()).filter_map(move |choice| {
        let mut faces = triangles.clone();
        for (k, &[a, b, c, d]) in quadrangles.iter().enumerate() {
            faces.extend(if choice >> k & 1 == 0 {
                [[a, b, c], [a, c, d]]
            } else {
                [[a, b, d], [b, c, d]]
            });
        }
        Sphere::new(count, &faces)
    })
}

#[cfg(test)]
#[allow(clippy::disallowed_methods)]
mod tests {
    use super::*;
    use crate::structure::fit::compose;
    use crate::structure::hull::MAX_VERTICES;

    #[test]
    fn a_template_has_the_shells_and_the_symmetry_of_its_structure() {
        let catalogue = Catalogue::get();
        for (class, shells, rotations) in [
            (StructureClass::SimpleCubic, &[(6, 1.0)][..], 24),
            (StructureClass::Fcc, &[(12, 1.0)], 24),
            (StructureClass::Hcp, &[(12, 1.0)], 6),
            (StructureClass::Icosahedral, &[(12, 1.0)], 60),
            (
                StructureClass::Bcc,
                &[(8, 1.0), (6, 2.0 / 3.0_f64.sqrt())],
                24,
            ),
        ] {
            let template = catalogue
                .templates
                .iter()
                .find(|t| t.class == class)
                .unwrap();
            let want: Vec<f64> = shells
                .iter()
                .flat_map(|&(count, radius)| std::iter::repeat_n(radius, count))
                .collect();
            assert_eq!(template.points.len(), want.len());
            assert!(template.points.len() <= MAX_VERTICES);
            for (&p, want) in template.points.iter().zip(&want) {
                assert!((norm(p) - want).abs() < 1e-15, "{class:?} {p:?}");
            }
            let mean = want.iter().sum::<f64>() / want.len() as f64;
            assert!((template.mean_distance - mean).abs() < 1e-15);
            for k in 0..3 {
                assert!(template.points.iter().map(|p| p[k]).sum::<f64>().abs() < 1e-14);
            }
            // The rotations are different ones and form a group.
            let angle = |a: Quaternion, b: Quaternion| {
                (0..4)
                    .map(|k| a[k] * b[k])
                    .sum::<f64>()
                    .abs()
                    .min(1.0)
                    .acos()
            };
            assert_eq!(template.rotations.len(), rotations, "{class:?}");
            for (k, &a) in template.rotations.iter().enumerate() {
                assert!(template.rotations[..k].iter().all(|&b| angle(a, b) > 0.1));
                for &b in &template.rotations {
                    let both = compose(a, b);
                    assert!(template.rotations.iter().any(|&c| angle(both, c) < 1e-7));
                }
            }
        }
    }

    #[test]
    fn every_diagonal_of_every_quadrangle_is_tried() {
        for (class, count) in [
            (StructureClass::SimpleCubic, 1),
            (StructureClass::Fcc, 1 << 6),
            (StructureClass::Hcp, 1 << 6),
            (StructureClass::Icosahedral, 1),
            (StructureClass::Bcc, 1 << 12),
        ] {
            assert_eq!(triangulations(&points(class)).count(), count, "{class:?}");
        }
    }
}
