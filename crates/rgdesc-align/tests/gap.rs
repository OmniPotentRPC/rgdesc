//! Adaptive gap, tie width, eigenvalue residual and intermediate scales.

use rgdesc_align::{
    AlignError, Center, Cloud, Fit, FitConfig, Orientation, PairMode, Parity, Periodic, Point,
    RotationSolver, Summation, TieRule, align_into, aligned_rmsd, axis_angle, covariance, fit,
    fit_batch, quaternion_from_spectrum, rmsd, rmsd_batch, rmsd_matrix, spectrum,
};

fn shape() -> [Point; 4] {
    [
        [1.0, 0.0, 0.0],
        [0.0, 2.0, 0.0],
        [0.0, 0.0, 3.0],
        [1.0, 1.0, -1.0],
    ]
}

fn base() -> FitConfig {
    FitConfig::new().with_periodic(Periodic::Ignore)
}

fn matrix_gap(left: &[[f64; 3]; 3], right: &[[f64; 3]; 3]) -> f64 {
    left.as_flattened()
        .iter()
        .zip(right.as_flattened())
        .map(|(left, right)| (left - right).abs())
        .fold(0.0_f64, f64::max)
}

fn quaternion_gap(left: [f64; 4], right: [f64; 4]) -> f64 {
    left.iter()
        .zip(right)
        .map(|(left, right)| (left - right).abs())
        .fold(0.0_f64, f64::max)
}

fn kind(orientation: Orientation) -> &'static str {
    match orientation {
        Orientation::Determined => "determined",
        Orientation::Axis(_) => "axis",
        Orientation::Undetermined => "undetermined",
        Orientation::Fixed => "fixed",
        _ => "other",
    }
}

fn solvers_agree(reference: &[Point], mobile: &[Point], config: FitConfig) -> (Fit, Fit) {
    let left = fit(
        Cloud::new(reference),
        Cloud::new(mobile),
        &config.with_solver(RotationSolver::Spectrum),
    )
    .unwrap_or_else(|error| panic!("spectrum {error:?}"));
    let right = fit(
        Cloud::new(reference),
        Cloud::new(mobile),
        &config.with_solver(RotationSolver::Adaptive),
    )
    .unwrap_or_else(|error| panic!("adaptive {error:?}"));
    let rotation = matrix_gap(&left.rotation, &right.rotation);
    let quaternion = quaternion_gap(left.quaternion, right.quaternion);
    assert!(
        rotation < 1.0e-8 && quaternion < 1.0e-8,
        "rotation {rotation:e} quaternion {quaternion:e}"
    );
    assert_eq!(left.reflected, right.reflected);
    assert_eq!(kind(left.orientation), kind(right.orientation));
    (left, right)
}

fn ties() -> [TieRule; 6] {
    [
        TieRule::NearestIdentity,
        TieRule::Arbitrary,
        TieRule::Tolerance(0.0),
        TieRule::Tolerance(1.0e-3),
        TieRule::Tolerance(f64::INFINITY),
        TieRule::READCON,
    ]
}

fn parities() -> [Parity; 3] {
    [Parity::Proper, Parity::Improper, Parity::Either]
}

#[test]
fn a_negative_determinant_with_canceling_singular_values_stays_with_the_spectrum() {
    let reference = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    let mobile = [[1.0, 0.0, 0.0], [0.0, 0.5, 0.0], [0.0, 0.0, -0.5]];
    let origin = base().with_center(Center::Origin);
    for parity in parities() {
        for tie in ties() {
            solvers_agree(
                &reference,
                &mobile,
                origin.with_parity(parity).with_tie(tie),
            );
        }
    }
    let near = [[1.0, 0.0, 0.0], [0.0, 0.5, 0.0], [0.0, 0.0, -0.499]];
    for parity in parities() {
        solvers_agree(
            &reference,
            &near,
            origin
                .with_parity(parity)
                .with_tie(TieRule::NearestIdentity),
        );
    }
}

#[test]
fn mirrored_clouds_agree_under_every_parity() {
    let reference = shape();
    let mobile: Vec<Point> = reference
        .iter()
        .map(|point| [point[0], point[1], -point[2]])
        .collect();
    for parity in parities() {
        for tie in [
            TieRule::NearestIdentity,
            TieRule::Tolerance(f64::INFINITY),
            TieRule::Arbitrary,
        ] {
            let (left, right) = solvers_agree(
                &reference,
                &mobile,
                base().with_parity(parity).with_tie(tie),
            );
            if parity == Parity::Either && tie != TieRule::Tolerance(f64::INFINITY) {
                assert!(left.reflected && right.reflected);
            }
        }
    }
}

#[test]
fn independent_random_clouds_agree_under_every_parity() {
    let mut state = 0x6A70_0001_u64;
    let mut next = || {
        state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
        ((state >> 11) as f64) / ((1_u64 << 53) as f64)
    };
    for _seed in 0..24 {
        let reference: Vec<Point> = (0..7)
            .map(|_| [next() * 4.0 - 2.0, next() * 4.0 - 2.0, next() * 4.0 - 2.0])
            .collect();
        let mobile: Vec<Point> = (0..7)
            .map(|_| [next() * 4.0 - 2.0, next() * 4.0 - 2.0, next() * 4.0 - 2.0])
            .collect();
        for parity in parities() {
            for tie in [
                TieRule::NearestIdentity,
                TieRule::Tolerance(0.0),
                TieRule::Tolerance(f64::INFINITY),
            ] {
                solvers_agree(
                    &reference,
                    &mobile,
                    base().with_parity(parity).with_tie(tie),
                );
            }
        }
    }
}

#[test]
fn an_infinite_tolerance_ties_every_eigenvalue() {
    let reference = shape();
    let turn = axis_angle([0.0, 0.0, 1.0], std::f64::consts::FRAC_PI_2).unwrap();
    let mobile: Vec<Point> = reference
        .iter()
        .map(|point| {
            [
                point[0] * turn[0][0] + point[1] * turn[1][0] + point[2] * turn[2][0],
                point[0] * turn[0][1] + point[1] * turn[1][1] + point[2] * turn[2][1],
                point[0] * turn[0][2] + point[1] * turn[1][2] + point[2] * turn[2][2],
            ]
        })
        .collect();
    let config = base().with_tie(TieRule::Tolerance(f64::INFINITY));
    let (spectrum_fit, adaptive_fit) = solvers_agree(&reference, &mobile, config);
    let matrix = covariance(Cloud::new(&reference), Cloud::new(&mobile), &config).unwrap();
    let pairs = spectrum(&matrix).unwrap();
    let tied = quaternion_from_spectrum(&pairs.values, &pairs.vectors, f64::INFINITY).unwrap();
    let top = quaternion_from_spectrum(&pairs.values, &pairs.vectors, 0.0).unwrap();
    assert!(quaternion_gap(tied, top) > 1.0e-3);
    assert!(quaternion_gap(spectrum_fit.quaternion, tied) < 1.0e-8);
    assert!(quaternion_gap(adaptive_fit.quaternion, tied) < 1.0e-8);
}

#[test]
fn intermediate_scales_match_the_unit_fit() {
    let reference = shape();
    let turn = axis_angle([0.0, 0.0, 1.0], std::f64::consts::FRAC_PI_2).unwrap();
    let mobile: Vec<Point> = reference
        .iter()
        .map(|point| {
            std::array::from_fn(|column| {
                point[0] * turn[0][column] + point[1] * turn[1][column] + point[2] * turn[2][column]
            })
        })
        .collect();
    let mut exponents = vec![-450, -400, -300, -201, -200, 0, 200, 201, 300, 400, 500];
    let mut value = -450;
    while value <= 500 {
        exponents.push(value);
        value += 50;
    }
    exponents.sort_unstable();
    exponents.dedup();
    for exponent in exponents {
        let factor = f64::from_bits(((exponent + 1023) as u64) << 52);
        let grown_reference: Vec<Point> = reference
            .iter()
            .map(|point| point.map(|entry| entry * factor))
            .collect();
        let grown_mobile: Vec<Point> = mobile
            .iter()
            .map(|point| point.map(|entry| entry * factor))
            .collect();
        for tie in ties() {
            for solver in [RotationSolver::Spectrum, RotationSolver::Adaptive] {
                let config = base().with_tie(tie).with_solver(solver);
                let unit = fit(Cloud::new(&reference), Cloud::new(&mobile), &config).unwrap();
                let grown = fit(
                    Cloud::new(&grown_reference),
                    Cloud::new(&grown_mobile),
                    &config,
                )
                .unwrap_or_else(|error| panic!("exp {exponent} {solver:?} {error:?}"));
                if matches!(tie, TieRule::Rank { .. }) && exponent <= -50 {
                    assert!(
                        quaternion_gap(grown.quaternion, [1.0, 0.0, 0.0, 0.0]) < 1.0e-8,
                        "exp {exponent} {solver:?} kept a rotation"
                    );
                    assert!(matches!(grown.orientation, Orientation::Undetermined));
                    continue;
                }
                let rotation = matrix_gap(&unit.rotation, &grown.rotation);
                let quaternion = quaternion_gap(unit.quaternion, grown.quaternion);
                let rmsd = (unit.rmsd - grown.rmsd / factor).abs();
                assert!(
                    rotation < 1.0e-8 && quaternion < 1.0e-8 && rmsd < 1.0e-6,
                    "exp {exponent} {tie:?} {solver:?} rotation {rotation:e} quaternion {quaternion:e} rmsd {rmsd:e}"
                );
            }
        }
    }
}

#[test]
fn the_rank_threshold_stays_absolute_when_coordinates_are_scaled() {
    let reference = shape();
    let turn = axis_angle([0.0, 0.0, 1.0], std::f64::consts::FRAC_PI_2).unwrap();
    let mobile: Vec<Point> = reference
        .iter()
        .map(|point| {
            [
                point[0] * turn[0][0] + point[1] * turn[1][0] + point[2] * turn[2][0],
                point[0] * turn[0][1] + point[1] * turn[1][1] + point[2] * turn[2][1],
                point[0] * turn[0][2] + point[1] * turn[1][2] + point[2] * turn[2][2],
            ]
        })
        .collect();
    let config = base().with_tie(TieRule::READCON);
    let unit = fit(Cloud::new(&reference), Cloud::new(&mobile), &config).unwrap();
    for exponent in [-400, -250, 250, 400] {
        let factor = f64::from_bits(((exponent + 1023) as u64) << 52);
        let grown_reference: Vec<Point> = reference
            .iter()
            .map(|point| point.map(|entry| entry * factor))
            .collect();
        let grown_mobile: Vec<Point> = mobile
            .iter()
            .map(|point| point.map(|entry| entry * factor))
            .collect();
        for solver in [RotationSolver::Spectrum, RotationSolver::Adaptive] {
            let fitted = fit(
                Cloud::new(&grown_reference),
                Cloud::new(&grown_mobile),
                &config.with_solver(solver),
            )
            .unwrap();
            if exponent < 0 {
                assert!(quaternion_gap(fitted.quaternion, [1.0, 0.0, 0.0, 0.0]) < 1.0e-8);
                assert!(matches!(fitted.orientation, Orientation::Undetermined));
            } else {
                let gap = quaternion_gap(fitted.quaternion, unit.quaternion);
                assert!(gap < 1.0e-8, "exp {exponent} gap {gap:e}");
                assert_eq!(kind(fitted.orientation), kind(unit.orientation));
            }
        }
    }
}

#[test]
fn the_eigenvalue_residual_stays_within_one_part_in_a_billion() {
    let mut state = 0xE16E_u64;
    let mut next = || {
        state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
        ((state >> 11) as f64) / ((1_u64 << 53) as f64)
    };
    for summation in [Summation::Compensated, Summation::Exact] {
        for _seed in 0..16 {
            let reference: Vec<Point> = (0..12)
                .map(|_| [next() * 2.0 - 1.0, next() * 2.0 - 1.0, next() * 2.0 - 1.0])
                .collect();
            let mobile: Vec<Point> = (0..12)
                .map(|_| [next() * 2.0 - 1.0, next() * 2.0 - 1.0, next() * 2.0 - 1.0])
                .collect();
            let config = base()
                .with_solver(RotationSolver::Adaptive)
                .with_summation(summation);
            let placed = fit(Cloud::new(&reference), Cloud::new(&mobile), &config).unwrap();
            let fast = aligned_rmsd(Cloud::new(&reference), Cloud::new(&mobile), &config).unwrap();
            let scale = placed.rmsd.abs().max(fast.abs()).max(1.0e-12);
            let relative = (placed.rmsd - fast).abs() / scale;
            assert!(relative < 1.0e-9, "{summation:?} relative {relative:e}");
        }
    }
}

#[test]
fn non_finite_coordinates_are_rejected_on_every_shape_check() {
    let good = shape();
    let mut bad = shape();
    for poison in [f64::NAN, f64::INFINITY] {
        bad[1][1] = poison;
        for solver in [RotationSolver::Spectrum, RotationSolver::Adaptive] {
            let config = base().with_solver(solver);
            assert_eq!(
                fit(Cloud::new(&good), Cloud::new(&bad), &config),
                Err(AlignError::NotFinite)
            );
            assert_eq!(
                rmsd(Cloud::new(&good), Cloud::new(&bad), &config),
                Err(AlignError::NotFinite)
            );
            assert_eq!(
                covariance(Cloud::new(&good), Cloud::new(&bad), &config),
                Err(AlignError::NotFinite)
            );
            assert_eq!(
                aligned_rmsd(Cloud::new(&good), Cloud::new(&bad), &config),
                Err(AlignError::NotFinite)
            );
            let mut out = [[0.0; 3]; 4];
            assert_eq!(
                align_into(Cloud::new(&good), Cloud::new(&bad), &config, &mut out),
                Err(AlignError::NotFinite)
            );
            assert_eq!(
                fit_batch(Cloud::new(&good), &[Cloud::new(&bad)], &config),
                Err(AlignError::NotFinite)
            );
            assert_eq!(
                rmsd_batch(
                    Cloud::new(&good),
                    &[Cloud::new(&bad)],
                    PairMode::Direct,
                    &config
                ),
                Err(AlignError::NotFinite)
            );
            assert_eq!(
                rmsd_matrix(
                    &[Cloud::new(&good), Cloud::new(&bad)],
                    PairMode::Aligned,
                    &config
                ),
                Err(AlignError::NotFinite)
            );
        }
    }
}
