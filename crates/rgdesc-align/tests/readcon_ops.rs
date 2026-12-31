// BSD 3-Clause License
//
// Copyright (c) 2026, Rohit Goswami
//
// Redistribution and use in source and binary forms, with or without
// modification, are permitted provided that the following conditions are met:
//
// 1. Redistributions of source code must retain the above copyright notice, this
//    list of conditions and the following disclaimer.
//
// 2. Redistributions in binary form must reproduce the above copyright notice,
//    this list of conditions and the following disclaimer in the documentation
//    and/or other materials provided with the distribution.
//
// 3. Neither the name of the copyright holder nor the names of its
//    contributors may be used to endorse or promote products derived from
//    this software without specific prior written permission.
//
// THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
// AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
// IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
// DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
// FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
// DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
// SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
// CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
// OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
// OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.

//! Alignment cases carried from the readcon-ops alignment tests.
//!
//! The rank rule, the unweighted RMSD and a proper rotation match that path.
//! A local generator replaces the normal samples. The stated tolerances stay.

use rgdesc_align::{
    AlignError, Cell, Cloud, Fit, FitConfig, Orientation, Periodic, Placement, Point, Residual,
    TieRule, align_into, axis_angle, fit,
};
use rgsafemath_core::acos_certified;

struct Rng(u64);

impl Rng {
    fn new(seed: u64) -> Self {
        Self(seed)
    }

    fn f64(&mut self) -> f64 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1);
        let bits = self.0 >> 11;
        (bits as f64) / ((1_u64 << 53) as f64)
    }

    fn range(&mut self, start: f64, end: f64) -> f64 {
        start + (end - start) * self.f64()
    }

    fn unit_cube(&mut self) -> Point {
        [
            self.range(-1.0, 1.0),
            self.range(-1.0, 1.0),
            self.range(-1.0, 1.0),
        ]
    }
}

fn readcon() -> FitConfig {
    FitConfig::new()
        .with_tie(TieRule::READCON)
        .with_residual(Residual::Unweighted)
        .with_periodic(Periodic::Ignore)
}

fn chiral(seed: u64) -> Vec<Point> {
    let mut rng = Rng::new(seed);
    let mut points: Vec<Point> = (0..8).map(|_| rng.unit_cube()).collect();
    points[0] = [0.0, 0.0, 0.0];
    points[1] = [1.4, 0.2, 0.0];
    points[2] = [0.3, 1.1, 0.4];
    points
}

fn rotate(points: &[Point], axis: Point, center: Point, angle: f64) -> Vec<Point> {
    let matrix = axis_angle(axis, angle).expect("axis");
    points
        .iter()
        .map(|point| {
            let shifted = [
                point[0] - center[0],
                point[1] - center[1],
                point[2] - center[2],
            ];
            let turned: Point = std::array::from_fn(|col| {
                shifted[0] * matrix[0][col]
                    + shifted[1] * matrix[1][col]
                    + shifted[2] * matrix[2][col]
            });
            [
                turned[0] + center[0],
                turned[1] + center[1],
                turned[2] + center[2],
            ]
        })
        .collect()
}

fn motion(
    reference: &[Point],
    mobile: &[Point],
    masses: Option<&[f64]>,
    cell: Option<Cell>,
) -> Fit {
    let mut reference_cloud = Cloud::new(reference);
    let mut mobile_cloud = Cloud::new(mobile);
    if let Some(masses) = masses {
        reference_cloud = reference_cloud.with_masses(masses);
        mobile_cloud = mobile_cloud.with_masses(masses);
    }
    let mut config = readcon();
    if let Some(cell) = cell {
        reference_cloud = reference_cloud.with_cell(cell);
        config = config.with_periodic(Periodic::Translate(Placement::Shift));
    }
    fit(reference_cloud, mobile_cloud, &config).expect("fit")
}

fn placed(
    reference: &[Point],
    mobile: &[Point],
    masses: Option<&[f64]>,
    cell: Option<Cell>,
) -> (Fit, Vec<Point>) {
    let mut reference_cloud = Cloud::new(reference);
    let mut mobile_cloud = Cloud::new(mobile);
    if let Some(masses) = masses {
        reference_cloud = reference_cloud.with_masses(masses);
        mobile_cloud = mobile_cloud.with_masses(masses);
    }
    let mut config = readcon();
    if let Some(cell) = cell {
        reference_cloud = reference_cloud.with_cell(cell);
        config = config.with_periodic(Periodic::Translate(Placement::Shift));
    }
    let mut out = vec![[0.0; 3]; mobile.len()];
    let fit = align_into(reference_cloud, mobile_cloud, &config, &mut out).expect("align");
    (fit, out)
}

fn plain_rmsd(left: &[Point], right: &[Point]) -> f64 {
    let squares: f64 = left
        .iter()
        .zip(right)
        .map(|(a, b)| (a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2) + (a[2] - b[2]).powi(2))
        .sum();
    (squares / left.len() as f64).sqrt()
}

fn det(matrix: &[[f64; 3]; 3]) -> f64 {
    matrix[0][0] * (matrix[1][1] * matrix[2][2] - matrix[1][2] * matrix[2][1])
        - matrix[0][1] * (matrix[1][0] * matrix[2][2] - matrix[1][2] * matrix[2][0])
        + matrix[0][2] * (matrix[1][0] * matrix[2][1] - matrix[1][1] * matrix[2][0])
}

fn mean(points: &[Point]) -> Point {
    let scale = 1.0 / points.len() as f64;
    points.iter().fold([0.0; 3], |sum, point| {
        [
            sum[0] + point[0] * scale,
            sum[1] + point[1] * scale,
            sum[2] + point[2] * scale,
        ]
    })
}

#[test]
fn a_random_rotation_recovers_the_rmsd() {
    for seed in 0..30 {
        let mut rng = Rng::new(1_000 + seed);
        let points = chiral(seed);
        let axis = rng.unit_cube();
        let angle = rng.range(-std::f64::consts::PI, std::f64::consts::PI);
        let center = rng.unit_cube();
        let shift = rng.unit_cube();
        let moved = rotate(&points, axis, center, angle)
            .into_iter()
            .map(|point| {
                [
                    point[0] + shift[0],
                    point[1] + shift[1],
                    point[2] + shift[2],
                ]
            })
            .collect::<Vec<_>>();
        let (aligned, placed) = placed(&points, &moved, None, None);
        assert!(aligned.rmsd < 1e-12, "seed {seed} rmsd {}", aligned.rmsd);
        assert!(plain_rmsd(&placed, &points) < 1e-12);
        assert!(matches!(aligned.orientation, Orientation::Determined));
        assert!((det(&aligned.rotation) - 1.0).abs() < 1e-9);
    }
}

#[test]
fn a_mass_weighted_rigid_motion_recovers_the_rmsd() {
    for seed in 0..8 {
        let mut rng = Rng::new(100 + seed);
        let points = chiral(seed);
        let shift = rng.unit_cube();
        let moved = rotate(&points, rng.unit_cube(), rng.unit_cube(), 0.8)
            .into_iter()
            .map(|point| {
                [
                    point[0] + shift[0],
                    point[1] + shift[1],
                    point[2] + shift[2],
                ]
            })
            .collect::<Vec<_>>();
        let masses: Vec<f64> = (0..points.len()).map(|_| rng.range(0.2, 50.0)).collect();
        let aligned = motion(&points, &moved, Some(&masses), None);
        assert!(aligned.rmsd < 1e-12, "seed {seed} {}", aligned.rmsd);
    }
}

#[test]
fn masses_change_a_nonrigid_superposition() {
    let reference = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]];
    let mobile = [[0.2, -0.1, 0.0], [1.3, 0.4, 0.2], [-0.3, 0.7, 0.5]];
    let uniform = motion(&reference, &mobile, None, None);
    let masses = [1.0, 1.0, 80.0];
    let (weighted, placed) = placed(&reference, &mobile, Some(&masses), None);
    let gap = uniform
        .rotation
        .as_flattened()
        .iter()
        .zip(weighted.rotation.as_flattened())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0, f64::max);
    assert!(gap > 1e-6);
    let total = masses.iter().sum::<f64>();
    let weighted_mean = |points: &[Point]| {
        let mut sum = [0.0; 3];
        for (point, mass) in points.iter().zip(masses) {
            for axis in 0..3 {
                sum[axis] += mass / total * point[axis];
            }
        }
        sum
    };
    let left = weighted_mean(&placed);
    let right = weighted_mean(&reference);
    for axis in 0..3 {
        assert!((left[axis] - right[axis]).abs() < 1e-10);
    }
}

#[test]
fn an_antiparallel_bond_is_aligned() {
    let reference = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]];
    let mobile = [[0.0, 0.0, 0.0], [-1.0, 0.0, 0.0]];
    let aligned = motion(&reference, &mobile, None, None);
    assert!(aligned.rmsd < 1e-12);
    let Orientation::Axis(axis) = aligned.orientation else {
        panic!("expected a free axis, got {:?}", aligned.orientation);
    };
    assert!((axis[0].abs() - 1.0).abs() < 1e-8);
    let trace = aligned.rotation[0][0] + aligned.rotation[1][1] + aligned.rotation[2][2];
    let cosine = ((trace - 1.0) / 2.0).clamp(-1.0, 1.0);
    let angle = acos_certified(cosine);
    assert!((angle - std::f64::consts::PI).abs() < 1e-8);
}

#[test]
fn an_antiparallel_line_along_a_tilted_axis() {
    let base = [[-1.0, 0.0, 0.0], [0.0, 0.0, 0.0], [2.0, 0.0, 0.0]];
    let tilted = rotate(&base, [0.2, 0.7, 0.4], [0.0, 0.0, 0.0], 0.9);
    let centroid = mean(&tilted);
    let flipped: Vec<Point> = tilted
        .iter()
        .map(|point| {
            [
                2.0 * centroid[0] - point[0],
                2.0 * centroid[1] - point[1],
                2.0 * centroid[2] - point[2],
            ]
        })
        .map(|point| [point[0] + 0.4, point[1] - 0.2, point[2] + 0.3])
        .collect();
    let aligned = motion(&tilted, &flipped, None, None);
    assert!(aligned.rmsd < 1e-12);
    let Orientation::Axis(axis) = aligned.orientation else {
        panic!("{:?}", aligned.orientation);
    };
    let mut direction = [
        tilted[2][0] - tilted[0][0],
        tilted[2][1] - tilted[0][1],
        tilted[2][2] - tilted[0][2],
    ];
    let length =
        (direction[0] * direction[0] + direction[1] * direction[1] + direction[2] * direction[2])
            .sqrt();
    direction = direction.map(|component| component / length);
    let dot = direction[0] * axis[0] + direction[1] * axis[1] + direction[2] * axis[2];
    assert!((dot.abs() - 1.0).abs() < 1e-8, "dot {dot}");
}

#[test]
fn collinear_noise_does_not_pick_a_spin() {
    let mut rng = Rng::new(4);
    let line = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.5, 0.0, 0.0]];
    let flipped: Vec<Point> = [[0.0, 0.0, 0.0], [-1.0, 0.0, 0.0], [-2.5, 0.0, 0.0]]
        .into_iter()
        .map(|point| {
            let noise = rng.unit_cube();
            [
                point[0] + 1e-10 * noise[0],
                point[1] + 1e-10 * noise[1],
                point[2] + 1e-10 * noise[2],
            ]
        })
        .collect();
    let aligned = motion(&line, &flipped, None, None);
    let Orientation::Axis(axis) = aligned.orientation else {
        panic!("{:?}", aligned.orientation);
    };
    assert!(aligned.rmsd < 1e-8);
    assert!((axis[0].abs() - 1.0).abs() < 1e-6);
}

#[test]
fn a_planar_triangle_has_a_defined_rotation() {
    let reference = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.2, 0.8, 0.0]];
    let mobile = rotate(&reference, [0.0, 1.0, 1.0], [0.1, 0.0, 0.2], 1.1);
    let aligned = motion(&reference, &mobile, None, None);
    assert!(aligned.rmsd < 1e-12);
    assert!(matches!(aligned.orientation, Orientation::Determined));
    assert!((det(&aligned.rotation) - 1.0).abs() < 1e-9);
}

#[test]
fn the_determinant_sign_guard_rejects_a_reflection() {
    let mut rng = Rng::new(2);
    let points: Vec<Point> = (0..6).map(|_| rng.unit_cube()).collect();
    let mirrored: Vec<Point> = points
        .iter()
        .map(|point| [point[0] + 1.0, point[1] - 2.0, -point[2] + 0.5])
        .collect();
    let aligned = motion(&points, &mirrored, None, None);
    assert!((det(&aligned.rotation) - 1.0).abs() < 1e-9);
    assert!(matches!(aligned.orientation, Orientation::Determined));
    assert!(!aligned.reflected);
}

#[test]
fn coincident_atoms_are_translated_only() {
    let aligned = motion(
        &[[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]],
        &[[1.0, 1.0, 1.0], [1.0, 1.0, 1.0]],
        None,
        None,
    );
    assert!(aligned.rmsd < 1e-12);
    assert!(matches!(aligned.orientation, Orientation::Undetermined));
}

#[test]
fn a_single_atom_and_an_empty_frame() {
    let one = motion(&[[0.0, 0.0, 0.0]], &[[1.5, -0.2, 0.4]], None, None);
    assert!(one.rmsd < 1e-12);
    assert!(matches!(one.orientation, Orientation::Undetermined));
    let empty = motion(&[], &[], None, None);
    assert_eq!(empty.rmsd, 0.0);
}

#[test]
fn periodic_frames_do_not_rotate() {
    let cell = Cell::orthorhombic([40.0, 40.0, 40.0], [true, true, true]).unwrap();
    for seed in 0..10 {
        let mut rng = Rng::new(200 + seed);
        let points = chiral(seed);
        let rotated = rotate(&points, rng.unit_cube(), mean(&points), rng.range(0.4, 2.0));
        let shift = rng.unit_cube().map(|component| 0.3 * component);
        let moved: Vec<Point> = rotated
            .iter()
            .map(|point| {
                [
                    point[0] + shift[0],
                    point[1] + shift[1],
                    point[2] + shift[2],
                ]
            })
            .collect();
        let (aligned, placed) = placed(&points, &moved, None, Some(cell));
        assert!(matches!(aligned.orientation, Orientation::Fixed));
        let placed_mean = mean(&placed);
        let moved_mean = mean(&moved);
        for (left, right) in placed.iter().zip(&moved) {
            for axis in 0..3 {
                let delta = (left[axis] - placed_mean[axis]) - (right[axis] - moved_mean[axis]);
                assert!(delta.abs() < 1e-10, "seed {seed} {delta}");
            }
        }
        assert!(aligned.rmsd > 0.1);
    }
}

#[test]
fn the_periodic_mean_uses_the_minimum_image() {
    let cell = Cell::orthorhombic([10.0, 10.0, 10.0], [true, true, false]).unwrap();
    let reference = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]];
    let mobile = [[9.5, 0.0, 0.0], [0.5, 0.0, 0.0]];
    let (aligned, placed) = placed(&reference, &mobile, None, Some(cell));
    assert!(matches!(aligned.orientation, Orientation::Fixed));
    let mut mean_image = [0.0; 3];
    for (left, right) in placed.iter().zip(reference) {
        let mut delta = [left[0] - right[0], left[1] - right[1], left[2] - right[2]];
        delta[0] -= 10.0 * (delta[0] / 10.0).round();
        for axis in 0..3 {
            mean_image[axis] += delta[axis] / 2.0;
        }
    }
    for axis in 0..3 {
        assert!(mean_image[axis].abs() < 1e-12, "{mean_image:?}");
    }
}

#[test]
fn an_open_direction_is_not_wrapped() {
    let cell = Cell::orthorhombic([10.0, 10.0, 30.0], [true, true, false]).unwrap();
    let (_, placed) = placed(&[[0.0, 0.0, 0.0]], &[[0.0, 0.0, 20.0]], None, Some(cell));
    assert!((placed[0][0]).abs() < 1e-12);
    assert!((placed[0][1]).abs() < 1e-12);
    assert!((placed[0][2]).abs() < 1e-12, "z {}", placed[0][2]);
}

#[test]
fn masses_must_be_finite_and_match_the_frame() {
    let reference = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]];
    let mobile = [[0.2, 0.2, 0.2], [1.2, 0.2, 0.2], [0.2, 1.2, 0.2]];
    let config = readcon();
    let refuse = |masses: &[f64]| {
        fit(
            Cloud::new(&reference).with_masses(masses),
            Cloud::new(&mobile).with_masses(masses),
            &config,
        )
        .unwrap_err()
    };
    assert!(matches!(refuse(&[1.0, 1.0]), AlignError::Mass { .. }));
    assert_eq!(refuse(&[1.0, -1.0, 1.0]), AlignError::Mass { index: 1 });
    assert_eq!(refuse(&[1.0, f64::NAN, 1.0]), AlignError::Mass { index: 1 });
    assert!(matches!(
        fit(
            Cloud::new(&reference),
            Cloud::new(&[[0.0, 0.0, 0.0]]),
            &config
        ),
        Err(AlignError::Shape { .. })
    ));
}

#[test]
fn nonfinite_coordinates_are_rejected() {
    let bad = [[0.0, 0.0, 0.0], [1.0, f64::INFINITY, 0.0]];
    let good = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]];
    assert_eq!(
        fit(Cloud::new(&good), Cloud::new(&bad), &readcon()),
        Err(AlignError::NotFinite)
    );
}

#[test]
fn the_rotation_matrix_matches_a_right_angle() {
    let matrix = axis_angle([0.0, 0.0, 1.0], std::f64::consts::FRAC_PI_2).unwrap();
    let image = [matrix[0][0], matrix[0][1], matrix[0][2]];
    assert!((image[0]).abs() < 1e-12);
    assert!((image[1] - 1.0).abs() < 1e-12);
    assert!((image[2]).abs() < 1e-12);
}
