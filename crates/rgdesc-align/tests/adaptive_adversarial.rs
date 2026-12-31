//! Clouds that separate a wrong Horn gap from the spectrum.
//!
//! The signed singular triple `(1, 1/2, -1/2)` has a zero gap.
//! An infinite tolerance ties every eigenvalue.
//! A tiny negative singular value can change the handedness.

use rgdesc_align::{
    Cloud, FitConfig, Orientation, PairMode, Parity, Point, RotationSolver, Scale, TieRule,
    aligned_rmsd, fit, rmsd_matrix,
};

#[test]
fn adaptive_matches_the_spectrum_on_tied_and_mirrored_clouds() {
    let mut checked = 0_u32;
    for case in cases() {
        for config in configs() {
            checked += 1;
            agree(
                &case.name,
                &case.reference,
                &case.mobile,
                &case.masses,
                config,
            );
        }
    }
    assert!(checked >= 200, "checked {checked}");
}

fn agree(name: &str, reference: &[Point], mobile: &[Point], masses: &[f64], config: FitConfig) {
    let spectrum = config.with_solver(RotationSolver::Spectrum);
    let adaptive = config.with_solver(RotationSolver::Adaptive);
    let left = fit(cloud(reference, masses), cloud(mobile, masses), &spectrum).unwrap();
    let right = fit(cloud(reference, masses), cloud(mobile, masses), &adaptive).unwrap();
    let rotation = matrix_gap(&left.rotation, &right.rotation);
    assert!(
        rotation <= 1.0e-8,
        "{name} {:?} rotation {rotation:e}",
        config.tie
    );
    assert_eq!(
        left.reflected, right.reflected,
        "{name} reflected {} {}",
        left.reflected, right.reflected
    );
    assert!(
        orientation_agrees(left.orientation, right.orientation),
        "{name} {:?} {:?}",
        left.orientation,
        right.orientation
    );
    let residual_limit = if name.starts_with("planar") || name.starts_with("slack") {
        1.0e-11
    } else {
        1.0e-12
    };
    assert!(
        relative(left.rmsd, right.rmsd) <= residual_limit,
        "{name} fit rmsd {:e}",
        relative(left.rmsd, right.rmsd)
    );
    let left_aligned =
        aligned_rmsd(cloud(reference, masses), cloud(mobile, masses), &spectrum).unwrap();
    let right_aligned =
        aligned_rmsd(cloud(reference, masses), cloud(mobile, masses), &adaptive).unwrap();
    assert!(
        relative(left_aligned, right_aligned) <= residual_limit,
        "{name} aligned {left_aligned:e} {right_aligned:e}"
    );
    assert!(
        relative(right.rmsd, right_aligned) <= 1.0e-12,
        "{name} shortcut {:e} {right_aligned:e}",
        right.rmsd
    );
    let frames = [cloud(reference, masses), cloud(mobile, masses)];
    let left_matrix = rmsd_matrix(&frames, PairMode::Aligned, &spectrum).unwrap();
    let right_matrix = rmsd_matrix(&frames, PairMode::Aligned, &adaptive).unwrap();
    for (a, b) in left_matrix.iter().zip(&right_matrix) {
        assert!(relative(*a, *b) <= residual_limit, "{name} matrix");
    }
}

fn configs() -> Vec<FitConfig> {
    let mut out = Vec::new();
    for parity in [Parity::Proper, Parity::Improper, Parity::Either] {
        for tie in [
            TieRule::NearestIdentity,
            TieRule::Arbitrary,
            TieRule::Tolerance(0.0),
            TieRule::Tolerance(f64::INFINITY),
            TieRule::Rank {
                point: 1.0e-12,
                axis: 1.0e-8,
            },
        ] {
            for scale in [Scale::Fixed, Scale::LeastSquares] {
                out.push(
                    FitConfig::new()
                        .with_parity(parity)
                        .with_tie(tie)
                        .with_scale(scale),
                );
            }
        }
    }
    out
}

struct Case {
    name: String,
    reference: Vec<Point>,
    mobile: Vec<Point>,
    masses: Vec<f64>,
}

fn cases() -> Vec<Case> {
    let mut out = Vec::new();
    for (label, triple, turn) in [
        ("cancel", [1.0, 0.5, -0.5], [1.0, 1.0, 1.0, 1.0]),
        ("cancel_z", [1.0, 0.5, -0.5], [1.0, 0.0, 0.0, 1.0]),
        ("inside", [1.0, 0.4, -0.4 + 1.0e-4], [2.0, -1.0, 0.5, 0.25]),
        ("outside", [1.0, 0.4, -0.4 + 2.0e-3], [0.3, 1.7, -0.4, 0.8]),
        ("positive", [1.0, 0.3, 0.1], [1.0, 2.0, 3.0, 4.0]),
        ("tiny_neg", [1.0, 1.0, -2.0e-14], [1.0, 0.2, -0.4, 0.7]),
        ("mirror_heavy", [1.0, 0.2, -0.8], [0.0, 1.0, 1.0, 0.0]),
    ] {
        let (reference, mobile, masses) = singular(triple, turn, 1.0, [1.0, 1.0, 1.0]);
        out.push(Case {
            name: label.to_string(),
            reference,
            mobile,
            masses,
        });
    }
    let (reference, mobile, masses) = singular(
        [1.0, 0.3, 0.1],
        [1.0, 0.2, -0.4, 0.7],
        1.0e-8,
        [1.0, 2.0, 0.5],
    );
    out.push(Case {
        name: "small_least".to_string(),
        reference,
        mobile,
        masses,
    });
    let body = singular([1.0, 0.4, 0.2], [1.0, 0.0, 0.0, 1.0], 1.0, [1.0, 1.0, 1.0]).1;
    let mut mirrored = body.clone();
    for point in &mut mirrored {
        point[2] = -point[2];
    }
    out.push(Case {
        name: "mirrored".to_string(),
        reference: body,
        mobile: mirrored,
        masses: vec![1.0; 6],
    });
    out.push(planar_case("planar_exact", 6, 0.0));
    out.push(planar_case("planar_noise", 12, 1.0e-6));
    out.push(planar_case("planar_wide", 24, 0.0));
    out.push(slack_case("slack_pos", 1.0));
    out.push(slack_case("slack_neg", -1.0));
    out
}

fn planar_case(name: &str, count: usize, out_of_plane: f64) -> Case {
    let reference = ring(count, out_of_plane);
    let rotation = quaternion_matrix([1.0, 0.08, -0.03, 0.11]);
    let mobile = reference
        .iter()
        .enumerate()
        .map(|(index, point)| {
            let mut shifted = *point;
            shifted[0] += 1.0e-4 * ((index % 5) as f64 - 2.0);
            shifted[1] += 1.0e-4 * ((index % 3) as f64 - 1.0);
            mul(&shifted, &rotation)
        })
        .collect();
    Case {
        name: name.to_string(),
        reference,
        mobile,
        masses: vec![1.0; count],
    }
}

fn slack_case(name: &str, sign: f64) -> Case {
    let (reference, mobile, masses) = singular(
        [1.0, 1.0, sign * 1.0e-15],
        [1.0, 0.2, -0.1, 0.4],
        1.0,
        [1.0, 1.0, 1.0],
    );
    Case {
        name: name.to_string(),
        reference,
        mobile,
        masses,
    }
}

fn ring(count: usize, out_of_plane: f64) -> Vec<Point> {
    (0..count)
        .map(|index| {
            let along = index as f64 - (count as f64 - 1.0) / 2.0;
            let across = if index % 2 == 0 { 1.0 } else { -0.65 };
            let height = out_of_plane * ((index % 3) as f64 - 1.0);
            [along, across + 0.02 * along, height]
        })
        .collect()
}

fn singular(
    triple: [f64; 3],
    turn: [f64; 4],
    scale: f64,
    weights: [f64; 3],
) -> (Vec<Point>, Vec<Point>, Vec<f64>) {
    let rotation = quaternion_matrix(turn);
    let mut reference = Vec::new();
    let mut mobile = Vec::new();
    let mut masses = Vec::new();
    for axis in 0..3 {
        let mut basis = [0.0; 3];
        basis[axis] = 1.0;
        let turned = mul(&basis, &rotation);
        for sign in [1.0_f64, -1.0] {
            mobile.push(scale_point(sign * scale, turned));
            let mut stretched = basis;
            stretched[axis] = triple[axis];
            reference.push(scale_point(sign * scale, mul(&stretched, &rotation)));
            masses.push(weights[axis]);
        }
    }
    (reference, mobile, masses)
}

fn cloud<'a>(points: &'a [Point], masses: &'a [f64]) -> Cloud<'a> {
    Cloud::new(points).with_masses(masses)
}

fn quaternion_matrix(q: [f64; 4]) -> [[f64; 3]; 3] {
    let square = q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3] + 0.0_f64;
    let length = square.sqrt();
    let (w, x, y, z) = (q[0] / length, q[1] / length, q[2] / length, q[3] / length);
    [
        [
            w * w + x * x - y * y - z * z,
            2.0 * (x * y - w * z),
            2.0 * (x * z + w * y),
        ],
        [
            2.0 * (x * y + w * z),
            w * w - x * x + y * y - z * z,
            2.0 * (y * z - w * x),
        ],
        [
            2.0 * (x * z - w * y),
            2.0 * (y * z + w * x),
            w * w - x * x - y * y + z * z,
        ],
    ]
}

fn mul(point: &Point, matrix: &[[f64; 3]; 3]) -> Point {
    [
        point[0] * matrix[0][0] + point[1] * matrix[1][0] + point[2] * matrix[2][0],
        point[0] * matrix[0][1] + point[1] * matrix[1][1] + point[2] * matrix[2][1],
        point[0] * matrix[0][2] + point[1] * matrix[1][2] + point[2] * matrix[2][2],
    ]
}

fn scale_point(factor: f64, point: Point) -> Point {
    [point[0] * factor, point[1] * factor, point[2] * factor]
}

fn matrix_gap(left: &[[f64; 3]; 3], right: &[[f64; 3]; 3]) -> f64 {
    let mut worst = 0.0_f64;
    for (row_l, row_r) in left.iter().zip(right) {
        for (a, b) in row_l.iter().zip(row_r) {
            worst = worst.max((a - b).abs());
        }
    }
    worst
}

fn relative(left: f64, right: f64) -> f64 {
    let scale = left.abs().max(right.abs());
    if scale == 0.0 {
        return 0.0;
    }
    (left - right).abs() / scale
}

fn orientation_agrees(left: Orientation, right: Orientation) -> bool {
    match (left, right) {
        (Orientation::Determined, Orientation::Determined)
        | (Orientation::Undetermined, Orientation::Undetermined)
        | (Orientation::Fixed, Orientation::Fixed) => true,
        (Orientation::Axis(a), Orientation::Axis(b)) => {
            let dot = a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
            let la = (a[0] * a[0] + a[1] * a[1] + a[2] * a[2]).sqrt();
            let lb = (b[0] * b[0] + b[1] * b[1] + b[2] * b[2]).sqrt();
            la > 0.0 && lb > 0.0 && (dot / (la * lb)).abs() > 1.0 - 1.0e-6
        }
        _ => false,
    }
}
