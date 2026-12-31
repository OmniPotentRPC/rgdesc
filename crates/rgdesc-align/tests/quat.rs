//! Right-handed quaternions and fits at extreme magnitude.

use rgdesc_align::{
    AlignError, Cell, Center, Cloud, Fit, FitConfig, Orientation, Periodic, Placement, Point,
    RotationSolver, TieRule, axis_angle, covariance, fit, fit_batch, quaternion_from_spectrum,
    quaternion_to_matrix, rotation_from_covariance, spectrum,
};

fn shape() -> [Point; 4] {
    [
        [1.0, 0.0, 0.0],
        [0.0, 2.0, 0.0],
        [0.0, 0.0, 3.0],
        [1.0, 1.0, -1.0],
    ]
}

fn ignore(solver: RotationSolver) -> FitConfig {
    FitConfig::new()
        .with_periodic(Periodic::Ignore)
        .with_solver(solver)
}

fn preimage(points: &[Point], rotation: &[[f64; 3]; 3]) -> Vec<Point> {
    points
        .iter()
        .copied()
        .map(|point| {
            std::array::from_fn(|row| {
                point[0] * rotation[row][0]
                    + point[1] * rotation[row][1]
                    + point[2] * rotation[row][2]
            })
        })
        .collect()
}

fn matrix_gap(left: &[[f64; 3]; 3], right: &[[f64; 3]; 3]) -> f64 {
    left.as_flattened()
        .iter()
        .zip(right.as_flattened())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0, f64::max)
}

fn quaternion_gap(left: &[f64; 4], right: &[f64; 4]) -> f64 {
    left.iter()
        .zip(right)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0, f64::max)
}

fn nonnegative(mut quaternion: [f64; 4]) -> [f64; 4] {
    if quaternion[0] < 0.0 {
        quaternion = quaternion.map(|component| -component);
    }
    quaternion
}

fn two(exponent: i32) -> f64 {
    f64::from_bits(((exponent + 1023) as u64) << 52)
}

fn rescaled_error(reference: &[Point], mobile: &[Point], fitted: &Fit, exponent: i32) -> f64 {
    let unit = two(exponent);
    let mut peak = 0.0_f64;
    for (want, point) in reference.iter().zip(mobile) {
        let placed = fitted.apply(*point);
        for axis in 0..3 {
            peak = peak.max((placed[axis] - want[axis]).abs() / unit);
        }
    }
    peak
}

#[test]
fn a_quarter_turn_about_z_is_the_right_handed_quaternion() {
    let half = 0.5_f64.sqrt();
    let quaternion = [half, 0.0, 0.0, half];
    let matrix = axis_angle([0.0, 0.0, 1.0], std::f64::consts::FRAC_PI_2).unwrap();
    assert!(matrix_gap(&quaternion_to_matrix(quaternion), &matrix) < 1.0e-12);

    let reference = shape();
    let mobile = preimage(&reference, &matrix);
    for solver in [RotationSolver::Spectrum, RotationSolver::Adaptive] {
        let config = ignore(solver);
        let fitted = fit(Cloud::new(&reference), Cloud::new(&mobile), &config).unwrap();
        assert!(
            quaternion_gap(&fitted.quaternion, &quaternion) < 1.0e-10,
            "{solver:?} {:?}",
            fitted.quaternion
        );
        assert!(matrix_gap(&fitted.rotation, &matrix) < 1.0e-10);
        let horn = covariance(Cloud::new(&reference), Cloud::new(&mobile), &config).unwrap();
        let pairs = spectrum(&horn).unwrap();
        let from_vectors = nonnegative(pairs.vectors[0]);
        let from_spectrum = quaternion_from_spectrum(&pairs.values, &pairs.vectors, 0.0).unwrap();
        let from_covariance = rotation_from_covariance(&horn).unwrap();
        assert!(quaternion_gap(&from_vectors, &quaternion) < 1.0e-10);
        assert!(quaternion_gap(&from_spectrum, &quaternion) < 1.0e-10);
        assert!(quaternion_gap(&from_covariance, &quaternion) < 1.0e-10);
        assert!(matrix_gap(&quaternion_to_matrix(from_spectrum), &matrix) < 1.0e-10);
    }
}

#[test]
fn a_general_axis_and_angle_agree_under_both_solvers() {
    let axis = [0.0, 3.0 / 5.0, 4.0 / 5.0];
    let angle = 2.0 * std::f64::consts::FRAC_PI_3;
    let cosine = 0.5;
    let sine = 0.75_f64.sqrt();
    let quaternion = [cosine, sine * axis[0], sine * axis[1], sine * axis[2]];
    let matrix = axis_angle(axis, angle).unwrap();
    assert!(
        matrix_gap(&quaternion_to_matrix(quaternion), &matrix) < 1.0e-12,
        "{:?}",
        quaternion_to_matrix(quaternion)
    );

    let reference = shape();
    let mobile = preimage(&reference, &matrix);
    for solver in [RotationSolver::Spectrum, RotationSolver::Adaptive] {
        let config = ignore(solver);
        let fitted = fit(Cloud::new(&reference), Cloud::new(&mobile), &config).unwrap();
        assert!(
            quaternion_gap(&fitted.quaternion, &quaternion) < 1.0e-10,
            "{solver:?} {:?}",
            fitted.quaternion
        );
        assert!(
            matrix_gap(&fitted.rotation, &matrix) < 1.0e-10,
            "{solver:?}"
        );
        let horn = covariance(Cloud::new(&reference), Cloud::new(&mobile), &config).unwrap();
        let pairs = spectrum(&horn).unwrap();
        let from_spectrum = quaternion_from_spectrum(&pairs.values, &pairs.vectors, 0.0).unwrap();
        let from_covariance = rotation_from_covariance(&horn).unwrap();
        assert!(quaternion_gap(&from_spectrum, &quaternion) < 1.0e-10);
        assert!(quaternion_gap(&from_covariance, &quaternion) < 1.0e-10);
        assert!(matrix_gap(&quaternion_to_matrix(pairs.vectors[0]), &matrix) < 1.0e-10);
    }
}

fn rigid_at(exponent: i32, solver: RotationSolver) -> f64 {
    let matrix = axis_angle([0.0, 0.0, 1.0], std::f64::consts::FRAC_PI_2).unwrap();
    let reference = shape().map(|point| point.map(|component| component * two(exponent)));
    let mobile = preimage(&reference, &matrix);
    let config = ignore(solver);
    let fitted = fit(Cloud::new(&reference), Cloud::new(&mobile), &config)
        .unwrap_or_else(|error| panic!("2^{exponent} {solver:?}: {error:?}"));
    let half = 0.5_f64.sqrt();
    let quaternion = [half, 0.0, 0.0, half];
    let rotation_gap = quaternion_gap(&fitted.quaternion, &quaternion);
    assert!(
        rotation_gap < 1.0e-8,
        "2^{exponent} quaternion {rotation_gap:e} {:?}",
        fitted.quaternion
    );
    let error = rescaled_error(&reference, &mobile, &fitted, exponent);
    let stored = fitted.rmsd / two(exponent);
    assert!(stored < 1.0e-6, "2^{exponent} stored rmsd/scale {stored:e}");
    error
}

#[test]
fn scaled_clouds_from_2_pow_minus_1000_to_2_pow_1000_stay_accurate() {
    let mut worst = 0.0;
    let mut at = 0;
    for exponent in -1000..=1000 {
        let error = rigid_at(exponent, RotationSolver::Spectrum);
        if error > worst {
            worst = error;
            at = exponent;
        }
    }
    for exponent in [-1022, 900, 1020, 1022] {
        let error = rigid_at(exponent, RotationSolver::Spectrum);
        if error > worst {
            worst = error;
            at = exponent;
        }
        let adaptive = rigid_at(exponent, RotationSolver::Adaptive);
        if adaptive > worst {
            worst = adaptive;
            at = exponent;
        }
    }
    println!("worst rescaled placement error {worst:.3e} at 2^{at}");
    assert!(worst < 1.0e-8, "2^{at} error {worst:e}");
}

#[test]
fn an_ordinary_cloud_keeps_one_tiny_component() {
    let matrix = axis_angle([0.0, 0.0, 1.0], std::f64::consts::FRAC_PI_2).unwrap();
    let mut reference = shape();
    reference[0][2] = 1.0e-200;
    let mobile = preimage(&reference, &matrix);
    let config = ignore(RotationSolver::Spectrum);
    let fitted = fit(Cloud::new(&reference), Cloud::new(&mobile), &config).unwrap();
    let half = 0.5_f64.sqrt();
    let gap = quaternion_gap(&fitted.quaternion, &[half, 0.0, 0.0, half]);
    let error = rescaled_error(&reference, &mobile, &fitted, 0);
    println!("tiny component quaternion gap {gap:.3e} rescaled error {error:.3e}");
    assert!(gap < 1.0e-8, "{gap:e} {:?}", fitted.quaternion);
    assert!(error < 1.0e-8, "{error:e}");
    assert!(fitted.rmsd < 1.0e-8, "{}", fitted.rmsd);
    assert!(
        fitted
            .reference_center
            .iter()
            .all(|value| value.abs() < 10.0)
    );
}

#[test]
fn fixed_pivots_track_the_same_scale_as_the_points() {
    let matrix = axis_angle([0.0, 0.0, 1.0], std::f64::consts::FRAC_PI_2).unwrap();
    let mut worst = 0.0;
    let mut at = 0;
    for exponent in (-1000..=1000).step_by(25) {
        let error = fixed_at(exponent, &matrix);
        if error > worst {
            worst = error;
            at = exponent;
        }
    }
    for exponent in [-1022, -1000, 900, 1000, 1020, 1022] {
        let error = fixed_at(exponent, &matrix);
        if error > worst {
            worst = error;
            at = exponent;
        }
    }
    println!("worst fixed-pivot rescaled error {worst:.3e} at 2^{at}");
    assert!(worst < 1.0e-8, "2^{at} error {worst:e}");
}

fn fixed_at(exponent: i32, matrix: &[[f64; 3]; 3]) -> f64 {
    let unit = two(exponent);
    let pivot = [0.5 * unit, -0.25 * unit, 0.125 * unit];
    let reference = shape().map(|point| {
        [
            pivot[0] + point[0] * unit,
            pivot[1] + point[1] * unit,
            pivot[2] + point[2] * unit,
        ]
    });
    let mobile: Vec<Point> = reference
        .iter()
        .copied()
        .map(|point| {
            let delta = [
                point[0] - pivot[0],
                point[1] - pivot[1],
                point[2] - pivot[2],
            ];
            let turned: Point = std::array::from_fn(|row| {
                delta[0] * matrix[row][0] + delta[1] * matrix[row][1] + delta[2] * matrix[row][2]
            });
            [
                pivot[0] + turned[0],
                pivot[1] + turned[1],
                pivot[2] + turned[2],
            ]
        })
        .collect();
    let config = ignore(RotationSolver::Spectrum).with_center(Center::Fixed {
        reference: pivot,
        mobile: pivot,
    });
    let fitted = fit(Cloud::new(&reference), Cloud::new(&mobile), &config)
        .unwrap_or_else(|error| panic!("fixed 2^{exponent}: {error:?}"));
    let half = 0.5_f64.sqrt();
    assert!(
        quaternion_gap(&fitted.quaternion, &[half, 0.0, 0.0, half]) < 1.0e-8,
        "fixed 2^{exponent} {:?}",
        fitted.quaternion
    );
    rescaled_error(&reference, &mobile, &fitted, exponent)
}

#[test]
fn batches_use_the_same_scale_as_a_single_fit() {
    let matrix = axis_angle([0.0, 0.0, 1.0], std::f64::consts::FRAC_PI_2).unwrap();
    for exponent in [-1000, -800, 800, 900, 1000, 1020] {
        let reference = shape().map(|point| point.map(|component| component * two(exponent)));
        let mobile = preimage(&reference, &matrix);
        let config = ignore(RotationSolver::Spectrum);
        let one = fit(Cloud::new(&reference), Cloud::new(&mobile), &config).unwrap();
        let many = fit_batch(Cloud::new(&reference), &[Cloud::new(&mobile)], &config)
            .unwrap_or_else(|error| panic!("batch 2^{exponent}: {error:?}"));
        let error = rescaled_error(&reference, &mobile, &many[0], exponent);
        assert!(
            quaternion_gap(&one.quaternion, &many[0].quaternion) < 1.0e-12,
            "batch 2^{exponent}"
        );
        assert!(error < 1.0e-8, "batch 2^{exponent} {error:e}");
    }

    let exponent = 1022;
    let wide: Vec<Point> = (0..8)
        .map(|index| {
            [
                f64::from(index & 1) * two(exponent),
                f64::from((index >> 1) & 1) * two(exponent),
                f64::from((index >> 2) & 1) * two(exponent),
            ]
        })
        .collect();
    let mobile = preimage(&wide, &matrix);
    let config = ignore(RotationSolver::Adaptive);
    let many = fit_batch(Cloud::new(&wide), &[Cloud::new(&mobile)], &config)
        .unwrap_or_else(|error| panic!("wide batch: {error:?}"));
    let error = rescaled_error(&wide, &mobile, &many[0], exponent);
    println!("wide batch rescaled error {error:.3e}");
    assert!(error < 1.0e-8, "{error:e}");
}

fn wrapped_center(exponent: i32, periodic: [bool; 3]) -> f64 {
    let length = two(exponent);
    let reference = [[0.0, 0.0, 0.0]];
    let mobile = [[length * 0.9375, 0.0, 0.0]];
    let cell = Cell::orthorhombic([length, length, length], periodic)
        .unwrap_or_else(|error| panic!("cell 2^{exponent}: {error:?}"));
    let config = FitConfig::new().with_periodic(Periodic::Translate(Placement::Shift));
    let fitted = fit(
        Cloud::new(&reference).with_cell(cell),
        Cloud::new(&mobile),
        &config,
    )
    .unwrap_or_else(|error| panic!("fit cell 2^{exponent}: {error:?}"));
    let got = fitted.reference_center[0] / length;
    let error = (got - 0.0625).abs();
    assert!(error < 1.0e-8, "cell 2^{exponent} center/scale {got:.6e}");
    error
}

#[test]
fn a_cell_is_scaled_with_the_coordinates() {
    let mut worst = 0.0;
    let mut at = 0;
    let mut note = |exponent: i32, error: f64| {
        if error > worst {
            worst = error;
            at = exponent;
        }
    };
    // A cubic determinant stays finite and above the cell floor from about
    // 2^-19 to 2^340. The upper end is outside the unscaled band.
    for exponent in [0, 201, 300, 340] {
        note(exponent, wrapped_center(exponent, [true, true, true]));
    }
    // One periodic axis stays valid further out, including a scale upward.
    for exponent in [-500, -300, 300, 500] {
        note(exponent, wrapped_center(exponent, [true, false, false]));
    }
    println!("worst cell rescaled center error {worst:.3e} at 2^{at}");
}

#[test]
fn a_result_past_the_finite_range_is_overflow() {
    let huge = f64::MAX;
    let reference = [[huge, huge, huge], [-huge, -huge, -huge]];
    let mobile = [[0.0; 3], [0.0; 3]];
    let result = fit(
        Cloud::new(&reference),
        Cloud::new(&mobile),
        &ignore(RotationSolver::Spectrum),
    );
    assert_eq!(result.unwrap_err(), AlignError::Overflow);
}

#[test]
fn a_long_cloud_scales_through_the_heap_path() {
    let matrix = axis_angle([1.0, 2.0, 3.0], 0.7).unwrap();
    for exponent in [-1000, 900, 1020] {
        let reference: Vec<Point> = (0..40)
            .map(|index| {
                let point = [
                    f64::from(index % 5),
                    f64::from(index % 3),
                    f64::from(index % 7),
                ];
                point.map(|component| component * two(exponent))
            })
            .collect();
        let mobile = preimage(&reference, &matrix);
        let fitted = fit(
            Cloud::new(&reference),
            Cloud::new(&mobile),
            &ignore(RotationSolver::Spectrum),
        )
        .unwrap_or_else(|error| panic!("heap 2^{exponent}: {error:?}"));
        let error = rescaled_error(&reference, &mobile, &fitted, exponent);
        println!("heap 2^{exponent} rescaled error {error:.3e}");
        assert!(error < 1.0e-8, "heap 2^{exponent} {error:e}");
        assert!(matrix_gap(&fitted.rotation, &matrix) < 1.0e-8);
    }
}

#[test]
fn a_wrapped_rotation_scales_the_cell_with_the_points() {
    let length = two(300);
    let matrix = axis_angle([0.0, 0.0, 1.0], std::f64::consts::FRAC_PI_2).unwrap();
    let reference = shape().map(|point| point.map(|component| component * length * 0.125));
    let mobile: Vec<Point> = preimage(&reference, &matrix)
        .into_iter()
        .map(|point| [point[0] + length * 0.75, point[1], point[2]])
        .collect();
    let cell = Cell::orthorhombic([length, length, length], [true, true, true]).unwrap();
    let config = FitConfig::new()
        .with_periodic(Periodic::Rotate)
        .with_solver(RotationSolver::Spectrum);
    let fitted = fit(
        Cloud::new(&reference).with_cell(cell),
        Cloud::new(&mobile),
        &config,
    )
    .unwrap_or_else(|error| panic!("wrapped rotation: {error:?}"));
    let half = 0.5_f64.sqrt();
    let gap = quaternion_gap(&fitted.quaternion, &[half, 0.0, 0.0, half]);
    println!(
        "wrapped rotation quaternion gap {gap:.3e} rmsd/scale {:.3e}",
        fitted.rmsd / length
    );
    assert!(gap < 1.0e-8, "{gap:e} {:?}", fitted.quaternion);
    assert!(fitted.rmsd / length < 1.0e-6, "{}", fitted.rmsd);
}

#[test]
fn an_ignored_cell_does_not_reject_a_large_free_fit() {
    let factor = two(201);
    let reference = shape().map(|point| point.map(|value| value * factor));
    let turn = axis_angle([0.0, 0.0, 1.0], std::f64::consts::FRAC_PI_2).unwrap();
    let mobile: Vec<Point> = reference
        .iter()
        .map(|point| {
            std::array::from_fn(|column| {
                point[0] * turn[0][column] + point[1] * turn[1][column] + point[2] * turn[2][column]
            })
        })
        .collect();
    let cell = Cell::orthorhombic([10.0, 10.0, 10.0], [true, true, true]).unwrap();
    for solver in [RotationSolver::Spectrum, RotationSolver::Adaptive] {
        let config = ignore(solver);
        let bare = fit(Cloud::new(&reference), Cloud::new(&mobile), &config).unwrap();
        let with_cell = fit(
            Cloud::new(&reference).with_cell(cell),
            Cloud::new(&mobile).with_cell(cell),
            &config,
        )
        .unwrap_or_else(|error| panic!("{solver:?} {error:?}"));
        let gap = quaternion_gap(&bare.quaternion, &with_cell.quaternion);
        assert!(gap < 1.0e-8, "{solver:?} {gap:e}");
        assert!((bare.rmsd - with_cell.rmsd).abs() < 1.0e-6 * factor);
    }
}

#[test]
fn a_huge_weight_keeps_a_finite_axis() {
    let reference = [
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.2, 0.3, 0.0],
    ];
    let masses = [1.0e200; 4];
    let config = FitConfig::new().with_tie(TieRule::Rank {
        point: 0.0,
        axis: 1.0,
    });
    let fitted = fit(
        Cloud::new(&reference).with_masses(&masses),
        Cloud::new(&reference).with_masses(&masses),
        &config,
    )
    .unwrap();
    let plain = fit(Cloud::new(&reference), Cloud::new(&reference), &config).unwrap();
    let (Orientation::Axis(heavy), Orientation::Axis(light)) =
        (fitted.orientation, plain.orientation)
    else {
        panic!(
            "expected two axes, got {:?} and {:?}",
            fitted.orientation, plain.orientation
        );
    };
    assert!(
        heavy.iter().all(|component| component.is_finite()),
        "{heavy:?}"
    );
    let same = heavy
        .iter()
        .zip(light)
        .map(|(left, right)| (left - right).abs())
        .fold(0.0, f64::max);
    let opposite = heavy
        .iter()
        .zip(light)
        .map(|(left, right)| (left + right).abs())
        .fold(0.0, f64::max);
    assert!(
        same.min(opposite) < 1.0e-8,
        "heavy {heavy:?} light {light:?}"
    );
    assert!(fitted.rmsd < 1.0e-6, "{}", fitted.rmsd);
}

#[test]
fn quaternion_to_matrix_normalises_a_scaled_quaternion() {
    let half = 0.5_f64.sqrt();
    let unit = quaternion_to_matrix([half, 0.0, 0.0, half]);
    let scaled = quaternion_to_matrix([3.0 * half, 0.0, 0.0, 3.0 * half]);
    let huge = quaternion_to_matrix([1.0e200 * half, 0.0, 0.0, 1.0e200 * half]);
    let tiny = quaternion_to_matrix([1.0e-200 * half, 0.0, 0.0, 1.0e-200 * half]);
    assert!(matrix_gap(&unit, &scaled) < 1.0e-12);
    assert!(matrix_gap(&unit, &huge) < 1.0e-12);
    assert!(matrix_gap(&unit, &tiny) < 1.0e-12);
    let zero = quaternion_to_matrix([0.0; 4]);
    assert!(zero.as_flattened().iter().all(|value| value.is_nan()));
    let broken = quaternion_to_matrix([f64::NAN, 0.0, 0.0, 1.0]);
    assert!(broken.as_flattened().iter().any(|value| value.is_nan()));
}
