//! Rotation and scale between a template and the neighbours of an atom.

use crate::vec3::cross;
use rgdesc_align::{Center, FitConfig, Periodic, Scale, TieRule};

/// A rotation as a unit quaternion `[w, x, y, z]`.
pub(super) type Quaternion = [f64; 4];

/// The rotation `second` after the rotation `first`.
pub(super) fn compose(second: Quaternion, first: Quaternion) -> Quaternion {
    let [a, b, c, d] = second;
    let [w, x, y, z] = first;
    [
        a * w - b * x - c * y - d * z,
        a * x + b * w + c * z - d * y,
        a * y - b * z + c * w + d * x,
        a * z + b * y - c * x + d * w,
    ]
}

pub(super) fn rotate(rotation: Quaternion, p: [f64; 3]) -> [f64; 3] {
    let [w, axis @ ..] = rotation;
    let turn = cross(axis, p).map(|t| 2.0 * t);
    let rest = cross(axis, turn);
    [0, 1, 2].map(|k| p[k] + w * turn[k] + rest[k])
}

/// The rotation `Q` with the largest sum of `Q w . v` over the pairs `(w, v)`.
///
/// `v` is the reference and `w` is mobile. The rotation is about the origin.
/// It is the quaternion [`rgdesc_align::fit`] returns for that pair of clouds.
pub(super) fn best_rotation(pairs: impl Iterator<Item = ([f64; 3], [f64; 3])>) -> Quaternion {
    let pairs: Vec<_> = pairs.collect();
    if pairs.is_empty() {
        return [1.0, 0.0, 0.0, 0.0];
    }
    let reference: Vec<_> = pairs.iter().map(|pair| pair.1).collect();
    let mobile: Vec<_> = pairs.iter().map(|pair| pair.0).collect();
    let config = FitConfig::new()
        .with_center(Center::Origin)
        .with_periodic(Periodic::Ignore)
        .with_scale(Scale::Fixed)
        .with_tie(TieRule::Arbitrary);
    match rgdesc_align::fit(&reference, &mobile, &config) {
        Ok(fit) => fit.quaternion,
        Err(_) => [1.0, 0.0, 0.0, 0.0],
    }
}

fn conjugate(quaternion: Quaternion) -> Quaternion {
    let [w, x, y, z] = quaternion;
    [w, -x, -y, -z]
}

/// A template turned and scaled so that it lies on the neighbours of an atom.
#[derive(Debug, Clone, Copy)]
pub(super) struct Fit {
    pub(super) rotation: Quaternion,
    /// Length of one unit of the template among the neighbours.
    pub(super) unit: f64,
    /// Root of the mean squared distance in units of the template.
    pub(super) residual: f64,
}

impl Fit {
    /// `pairs` holds a point `w` of the template and the neighbour `v` in its place. The atom
    /// is at the origin of both and belongs to the fit. The sum of the `w` is zero.
    ///
    /// Rotation and scale give the smallest mean of `|s (v - c) - Q w|^2` over the atom and
    /// its neighbours, where `c` is the centre of these points.
    pub(super) fn new(pairs: &[([f64; 3], [f64; 3])]) -> Self {
        // The template and the neighbours, each with the atom at the origin.
        let mut template = Vec::with_capacity(pairs.len() + 1);
        let mut neighbours = Vec::with_capacity(pairs.len() + 1);
        for &(point, neighbour) in pairs {
            template.push(point);
            neighbours.push(neighbour);
        }
        template.push([0.0; 3]);
        neighbours.push([0.0; 3]);
        let config = FitConfig::new()
            .with_scale(Scale::LeastSquares)
            .with_periodic(Periodic::Ignore);
        let Ok(fit) = rgdesc_align::fit(&template, &neighbours, &config) else {
            // A failed fit is not a perfect one. Template matching keeps the
            // smallest residual, so zero would win every comparison.
            return Self {
                rotation: [1.0, 0.0, 0.0, 0.0],
                unit: f64::NAN,
                residual: f64::INFINITY,
            };
        };
        // `fit` maps the neighbours onto the template. `rotate` uses the
        // conjugate, the inverse rotation, to map the template onto the
        // neighbours. One unit of the template is the reciprocal of the scale.
        Self {
            rotation: conjugate(fit.quaternion),
            unit: 1.0 / fit.scale,
            residual: fit.rmsd,
        }
    }
}

#[cfg(test)]
#[allow(clippy::disallowed_methods)]
mod tests {
    use super::*;
    use crate::structure::testing::Random;
    use crate::vec3::dot;

    type Pairs = Vec<([f64; 3], [f64; 3])>;

    /// A random template and its points after a rotation, a scale and random displacements.
    fn pairs(random: &mut Random, noise: f64) -> (Quaternion, f64, Pairs) {
        let rotation = random.rotation();
        let unit = 0.5 + 3.0 * random.uniform();
        let mut template: Vec<_> = (0..11).map(|_| [0; 3].map(|_| random.normal())).collect();
        let sum = [0, 1, 2].map(|k| -template.iter().map(|w| w[k]).sum::<f64>());
        template.push(sum);
        let pairs = template
            .into_iter()
            .map(|w| {
                let v = rotate(rotation, w).map(|x| unit * (x + noise * random.normal()));
                (w, v)
            })
            .collect();
        (rotation, unit, pairs)
    }

    #[test]
    fn a_composed_rotation_is_one_after_the_other() {
        let mut random = Random::new(1);
        let (a, b) = (random.rotation(), random.rotation());
        let p = [0.3, -1.2, 0.7];
        let once = rotate(compose(a, b), p);
        let twice = rotate(a, rotate(b, p));
        for k in 0..3 {
            assert!((once[k] - twice[k]).abs() < 1e-15);
        }
        // A quarter turn about z takes x to y.
        let quarter = [0.5_f64.sqrt(), 0.0, 0.0, 0.5_f64.sqrt()];
        let y = rotate(quarter, [1.0, 0.0, 0.0]);
        assert!((y[1] - 1.0).abs() < 1e-15 && y[0].abs() < 1e-15 && y[2] == 0.0);
    }

    #[test]
    fn a_turned_and_scaled_template_is_recovered() {
        let mut random = Random::new(2);
        for _ in 0..200 {
            let (rotation, unit, pairs) = pairs(&mut random, 0.0);
            let fit = Fit::new(&pairs);
            let same: f64 = (0..4).map(|k| fit.rotation[k] * rotation[k]).sum();
            assert!((same.abs() - 1.0).abs() < 1e-14, "{same}");
            assert!((fit.unit / unit - 1.0).abs() < 1e-14);
            assert!(fit.residual < 1e-14, "{}", fit.residual);
        }
    }

    #[test]
    fn no_other_rotation_scale_or_shift_is_closer() {
        let mut random = Random::new(4);
        for _ in 0..50 {
            let (_, _, pairs) = pairs(&mut random, 0.2);
            let fit = Fit::new(&pairs);
            let points = (pairs.len() + 1) as f64;
            let residual = |rotation: Quaternion, scale: f64, shift: [f64; 3]| {
                let square = |w: [f64; 3], v: [f64; 3]| {
                    let w = rotate(rotation, w);
                    let miss = [0, 1, 2].map(|k| scale * v[k] - shift[k] - w[k]);
                    dot(miss, miss)
                };
                let all = pairs.iter().map(|&(w, v)| square(w, v)).sum::<f64>();
                ((all + square([0.0; 3], [0.0; 3])) / points).sqrt()
            };
            let scale = 1.0 / fit.unit;
            let shift =
                [0, 1, 2].map(|k| scale * pairs.iter().map(|(_, v)| v[k]).sum::<f64>() / points);
            let least = residual(fit.rotation, scale, shift);
            assert!((least - fit.residual).abs() < 1e-14);
            for _ in 0..100 {
                for size in [1e-3, 1e-1, 1.0] {
                    let mut near = [1.0; 4];
                    for x in &mut near[1..] {
                        *x = size * random.normal();
                    }
                    let length = near.iter().map(|x| x * x).sum::<f64>().sqrt();
                    let rotation = compose(near.map(|x| x / length), fit.rotation);
                    let scale = scale * (size * random.normal()).exp();
                    let shift = shift.map(|x| x + size * random.normal());
                    assert!(residual(rotation, scale, shift) > least);
                }
            }
        }
    }

    #[test]
    fn a_non_finite_neighbour_is_not_a_perfect_fit() {
        let failed = Fit::new(&[([1.0, 0.0, 0.0], [f64::NAN, 0.0, 0.0])]);
        assert!(failed.residual.is_infinite());
        assert!(failed.unit.is_nan());
        let kept = Fit::new(&[([1.0, 0.0, 0.0], [2.0, 0.0, 0.0])]);
        assert!(kept.residual.is_finite());
        assert!(kept.unit.is_finite());
        // `closest` copies `unit` only when this comparison succeeds.
        let chosen = if failed.residual < kept.residual {
            failed
        } else {
            kept
        };
        assert!(chosen.residual.is_finite());
        assert!(chosen.unit.is_finite());
    }

    #[test]
    fn an_empty_neighbourhood_stays_finite() {
        let fit = Fit::new(&[]);
        assert!(fit.residual.is_finite(), "{}", fit.residual);
        assert!(fit.unit.is_finite(), "{}", fit.unit);
    }
}
