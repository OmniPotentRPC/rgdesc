//! Rotation and scale between a template and the neighbours of an atom.

use crate::vec3::{cross, dot};
use rgsafemath_core::hypot_certified;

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
/// It is the eigenvector to the largest eigenvalue of a symmetric matrix of the products
/// of the coordinates (Horn, doi:10.1364/JOSAA.4.000629), here from Jacobi rotations.
pub(super) fn best_rotation(pairs: impl Iterator<Item = ([f64; 3], [f64; 3])>) -> Quaternion {
    let mut s = [[0.0; 3]; 3];
    for (w, v) in pairs {
        for a in 0..3 {
            for b in 0..3 {
                s[a][b] += w[a] * v[b];
            }
        }
    }
    let [[xx, xy, xz], [yx, yy, yz], [zx, zy, zz]] = s;
    let mut m = [
        [xx + yy + zz, yz - zy, zx - xz, xy - yx],
        [yz - zy, xx - yy - zz, xy + yx, zx + xz],
        [zx - xz, xy + yx, yy - xx - zz, yz + zy],
        [xy - yx, zx + xz, yz + zy, zz - xx - yy],
    ];
    let largest = m
        .as_flattened()
        .iter()
        .fold(0.0, |a: f64, b| a.max(b.abs()));
    let negligible = f64::EPSILON * largest;
    // Row `k` becomes the eigenvector to the eigenvalue `m[k][k]`.
    let mut vectors = [0, 1, 2, 3].map(|k| [0, 1, 2, 3].map(|l| f64::from(k == l)));
    loop {
        let mut diagonal = true;
        for p in 0..3 {
            for q in p + 1..4 {
                if m[p][q].abs() > negligible {
                    diagonal = false;
                    let slope = (m[q][q] - m[p][p]) / (2.0 * m[p][q]);
                    let tangent = slope.signum() / (slope.abs() + hypot_certified(slope, 1.0));
                    let cosine = 1.0 / hypot_certified(tangent, 1.0);
                    let sine = tangent * cosine;
                    let turn = |a: f64, b: f64| (cosine * a - sine * b, sine * a + cosine * b);
                    for row in &mut m {
                        (row[p], row[q]) = turn(row[p], row[q]);
                    }
                    for rows in [&mut m, &mut vectors] {
                        for k in 0..4 {
                            (rows[p][k], rows[q][k]) = turn(rows[p][k], rows[q][k]);
                        }
                    }
                }
            }
        }
        if diagonal {
            break;
        }
    }
    let best = (1..4).fold(0, |best, k| if m[k][k] > m[best][best] { k } else { best });
    let q = vectors[best];
    let length = q.iter().map(|x| x * x).sum::<f64>().sqrt();
    q.map(|x| x / length)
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
        let points = (pairs.len() + 1) as f64;
        let mut centre = [0.0; 3];
        for (_, v) in pairs {
            centre = [0, 1, 2].map(|k| centre[k] + v[k] / points);
        }
        let rotation = best_rotation(pairs.iter().copied());
        // The atom itself is at `-c`, and its place in the template at the origin.
        let mut size = dot(centre, centre);
        let mut overlap = 0.0;
        for &(w, v) in pairs {
            let v = [0, 1, 2].map(|k| v[k] - centre[k]);
            size += dot(v, v);
            overlap += dot(v, rotate(rotation, w));
        }
        let scale = overlap / size;
        let mut squares = scale * scale * dot(centre, centre);
        for &(w, v) in pairs {
            let w = rotate(rotation, w);
            let miss = [0, 1, 2].map(|k| scale * (v[k] - centre[k]) - w[k]);
            squares += dot(miss, miss);
        }
        Self {
            rotation,
            unit: 1.0 / scale,
            residual: (squares / points).sqrt(),
        }
    }
}

#[cfg(test)]
#[allow(clippy::disallowed_methods)]
mod tests {
    use super::*;
    use crate::structure::testing::Random;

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
}
