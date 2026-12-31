//! One check for every fit option.

use rgdesc_align::{
    AlignError, Cell, Center, Cloud, Degenerate, FitConfig, Motion, Orientation, PairMode, Parity,
    Periodic, Placement, Point, Residual, RotationSolver, Scale, TieRule, align_into, aligned_rmsd,
    axis_angle, fit, fit_batch, quaternion_from_spectrum, rmsd, rmsd_batch, rmsd_matrix,
    rmsd_upper,
};

fn free() -> FitConfig {
    FitConfig::new().with_periodic(Periodic::Ignore)
}

fn triangle() -> [Point; 3] {
    [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.2, 0.8, 0.0]]
}

fn turn(points: &[Point], angle: f64) -> Vec<Point> {
    let matrix = axis_angle([0.0, 0.0, 1.0], angle).unwrap();
    points
        .iter()
        .map(|point| {
            std::array::from_fn(|col| {
                point[0] * matrix[0][col] + point[1] * matrix[1][col] + point[2] * matrix[2][col]
            })
        })
        .collect()
}

#[test]
fn the_origin_and_a_fixed_pivot_are_honoured() {
    let reference = triangle();
    let mobile = turn(&reference, 0.4)
        .into_iter()
        .map(|point| [point[0] + 3.0, point[1] - 1.0, point[2] + 0.5])
        .collect::<Vec<_>>();
    let centred = fit(Cloud::new(&reference), Cloud::new(&mobile), &free()).unwrap();
    assert!(centred.rmsd < 1e-12);
    let origin = free().with_center(Center::Origin);
    let fixed_origin = fit(Cloud::new(&reference), Cloud::new(&mobile), &origin).unwrap();
    assert!(fixed_origin.rmsd > 0.1);
    let pivots = free().with_center(Center::Fixed {
        reference: centred.reference_center,
        mobile: centred.mobile_center,
    });
    let again = fit(Cloud::new(&reference), Cloud::new(&mobile), &pivots).unwrap();
    assert!((again.rmsd - centred.rmsd).abs() < 1e-12);
}

#[test]
fn translation_only_leaves_the_relative_vectors() {
    let reference = triangle();
    let mobile = turn(&reference, 0.6);
    let config = free().with_motion(Motion::TranslationOnly);
    let mut placed = vec![[0.0; 3]; 3];
    let fit = align_into(
        Cloud::new(&reference),
        Cloud::new(&mobile),
        &config,
        &mut placed,
    )
    .unwrap();
    assert!(matches!(fit.orientation, Orientation::Fixed));
    let reference_span = [
        reference[1][0] - reference[0][0],
        reference[1][1] - reference[0][1],
    ];
    let placed_span = [placed[1][0] - placed[0][0], placed[1][1] - placed[0][1]];
    let mobile_span = [mobile[1][0] - mobile[0][0], mobile[1][1] - mobile[0][1]];
    assert!((placed_span[0] - mobile_span[0]).abs() < 1e-12);
    assert!((placed_span[1] - mobile_span[1]).abs() < 1e-12);
    assert!((placed_span[0] - reference_span[0]).abs() > 0.1);
}

#[test]
fn tolerance_and_arbitrary_agree_on_a_separated_rotation() {
    let reference = triangle();
    let mobile = turn(&reference, 0.8);
    let tolerance = free().with_tie(TieRule::Tolerance(0.0));
    let arbitrary = free().with_tie(TieRule::Arbitrary);
    let nearest = free();
    let a = fit(Cloud::new(&reference), Cloud::new(&mobile), &tolerance).unwrap();
    let b = fit(Cloud::new(&reference), Cloud::new(&mobile), &arbitrary).unwrap();
    let c = fit(Cloud::new(&reference), Cloud::new(&mobile), &nearest).unwrap();
    assert!(a.rmsd < 1e-12 && b.rmsd < 1e-12 && c.rmsd < 1e-12);
    for (left, right) in a.quaternion.iter().zip(b.quaternion) {
        assert!((left - right).abs() < 1e-8);
    }
}

#[test]
fn either_keeps_a_proper_map_on_a_tie_and_an_improper_map_when_it_wins() {
    let reference = triangle();
    let mobile = turn(&reference, 0.5);
    let either = free().with_parity(Parity::Either);
    let proper = fit(Cloud::new(&reference), Cloud::new(&mobile), &either).unwrap();
    assert!(!proper.reflected);
    assert!(proper.rmsd < 1e-12);
    let chiral = [
        [0.0, 0.0, 0.0],
        [1.2, 0.1, 0.0],
        [0.2, 1.0, 0.1],
        [0.3, 0.2, 0.9],
    ];
    let mirrored: Vec<Point> = chiral
        .iter()
        .map(|point| [point[0], point[1], -point[2]])
        .collect();
    let improper = free().with_parity(Parity::Improper);
    let reflected = fit(Cloud::new(&chiral), Cloud::new(&mirrored), &improper).unwrap();
    assert!(reflected.reflected);
    let proper_only = fit(Cloud::new(&chiral), Cloud::new(&mirrored), &free()).unwrap();
    assert!(reflected.rmsd < proper_only.rmsd);
    let chosen = fit(Cloud::new(&chiral), Cloud::new(&mirrored), &either).unwrap();
    assert!(chosen.reflected);
}

#[test]
fn least_squares_and_symmetric_scales_undo_a_dilation() {
    let reference = triangle();
    let mobile: Vec<Point> = reference
        .iter()
        .map(|point| point.map(|value| 2.0 * value))
        .collect();
    let least = free().with_scale(Scale::LeastSquares);
    let symmetric = free().with_scale(Scale::Symmetric);
    let fixed = fit(Cloud::new(&reference), Cloud::new(&mobile), &free()).unwrap();
    let least = fit(Cloud::new(&reference), Cloud::new(&mobile), &least).unwrap();
    let symmetric = fit(Cloud::new(&reference), Cloud::new(&mobile), &symmetric).unwrap();
    assert!((least.scale - 0.5).abs() < 1e-12);
    assert!((symmetric.scale - 0.5).abs() < 1e-12);
    assert!(least.rmsd < 1e-12 && symmetric.rmsd < 1e-12);
    assert!((fixed.scale - 1.0).abs() < 1e-15);
    assert!(fixed.rmsd > 0.1);
}

#[test]
fn nearest_image_snaps_and_ignore_still_rotates() {
    let cell = Cell::orthorhombic([10.0, 10.0, 10.0], [true, true, false]).unwrap();
    let reference = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]];
    let mobile = [[9.5, 0.0, 0.0], [0.5, 0.0, 0.0]];
    let snap = FitConfig::new().with_periodic(Periodic::Translate(Placement::NearestImage));
    let mut out = [[0.0; 3]; 2];
    let snapped = align_into(
        Cloud::new(&reference).with_cell(cell),
        Cloud::new(&mobile).with_cell(cell),
        &snap,
        &mut out,
    )
    .unwrap();
    assert!(matches!(snapped.orientation, Orientation::Fixed));
    assert!((out[0][0]).abs() < 1e-12, "{out:?}");
    assert!((out[1][0] - 1.0).abs() < 1e-12);
    let reference = triangle();
    let mobile = turn(&reference, 0.9);
    let ignore = FitConfig::new().with_periodic(Periodic::Ignore);
    let fitted = fit(
        Cloud::new(&reference).with_cell(cell),
        Cloud::new(&mobile).with_cell(cell),
        &ignore,
    )
    .unwrap();
    assert!(fitted.rmsd < 1e-12);
    assert!(matches!(fitted.orientation, Orientation::Determined));
}

#[test]
fn a_shared_lattice_vector_unwraps_before_the_rotation() {
    let cell = Cell::orthorhombic([10.0, 10.0, 10.0], [true, true, true]).unwrap();
    let reference = triangle();
    let mobile: Vec<Point> = turn(&reference, 0.4)
        .into_iter()
        .map(|point| [point[0] + 10.0, point[1], point[2]])
        .collect();
    let config = FitConfig::new().with_periodic(Periodic::Rotate);
    let mut out = vec![[0.0; 3]; 3];
    let fit = align_into(
        Cloud::new(&reference).with_cell(cell),
        Cloud::new(&mobile).with_cell(cell),
        &config,
        &mut out,
    )
    .unwrap();
    assert!(fit.rmsd < 1e-10, "{}", fit.rmsd);
    for (placed, reference) in out.iter().zip(reference) {
        for axis in 0..3 {
            assert!((placed[axis] - reference[axis]).abs() < 1e-8);
        }
    }
}

#[test]
fn weighted_and_unweighted_residuals_differ_when_the_masses_do() {
    let reference = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]];
    let mobile = [[0.2, 0.0, 0.0], [1.0, 0.3, 0.0], [0.1, 1.4, 0.2]];
    let masses = [1.0, 1.0, 40.0];
    let weighted = free();
    let plain = free().with_residual(Residual::Unweighted);
    let left = rmsd(
        Cloud::new(&reference).with_masses(&masses),
        Cloud::new(&mobile).with_masses(&masses),
        &weighted,
    )
    .unwrap();
    let right = rmsd(
        Cloud::new(&reference).with_masses(&masses),
        Cloud::new(&mobile).with_masses(&masses),
        &plain,
    )
    .unwrap();
    assert!((left - right).abs() > 1e-6);
    let equal = [1.0, 1.0, 1.0];
    let left = rmsd(
        Cloud::new(&reference).with_masses(&equal),
        Cloud::new(&mobile).with_masses(&equal),
        &weighted,
    )
    .unwrap();
    let right = rmsd(
        Cloud::new(&reference).with_masses(&equal),
        Cloud::new(&mobile).with_masses(&equal),
        &plain,
    )
    .unwrap();
    assert!((left - right).abs() < 1e-12);
}

#[test]
fn the_adaptive_solver_matches_the_spectrum_when_the_gap_is_wide() {
    let reference = triangle();
    let mobile = turn(&reference, 1.1);
    let spectrum = free().with_solver(RotationSolver::Spectrum);
    let adaptive = free().with_solver(RotationSolver::Adaptive);
    let left = fit(Cloud::new(&reference), Cloud::new(&mobile), &spectrum).unwrap();
    let right = fit(Cloud::new(&reference), Cloud::new(&mobile), &adaptive).unwrap();
    assert!(left.rmsd < 1e-12 && right.rmsd < 1e-12);
    for (a, b) in left
        .rotation
        .as_flattened()
        .iter()
        .zip(right.rotation.as_flattened())
    {
        assert!((a - b).abs() < 1e-8, "{a} {b}");
    }
    let fast = aligned_rmsd(Cloud::new(&reference), Cloud::new(&mobile), &adaptive).unwrap();
    assert!((fast - right.rmsd).abs() < 1e-12);
}

#[test]
fn empty_and_zero_mass_follow_the_degenerate_option() {
    let identity = free();
    let reject = free().with_degenerate(Degenerate::Reject);
    assert_eq!(
        fit(Cloud::new(&[]), Cloud::new(&[]), &identity)
            .unwrap()
            .rmsd,
        0.0
    );
    assert_eq!(
        fit(Cloud::new(&[]), Cloud::new(&[]), &reject),
        Err(AlignError::Empty)
    );
    let masses = [0.0, 0.0];
    let points = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]];
    let kept = fit(
        Cloud::new(&points).with_masses(&masses),
        Cloud::new(&points).with_masses(&masses),
        &identity,
    )
    .unwrap();
    assert_eq!(kept.rmsd, 0.0);
    assert_eq!(kept.reference_center, [0.0; 3]);
    assert_eq!(
        fit(
            Cloud::new(&points).with_masses(&masses),
            Cloud::new(&points).with_masses(&masses),
            &reject,
        ),
        Err(AlignError::ZeroMass)
    );
}

#[test]
fn species_and_unequal_masses_are_refused() {
    let points = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]];
    let species = [1, 2];
    assert_eq!(
        fit(
            Cloud::new(&points).with_species(&species),
            Cloud::new(&points),
            &free(),
        ),
        Err(AlignError::Species)
    );
    assert!(
        fit(
            Cloud::new(&points).with_species(&species),
            Cloud::new(&points).with_species(&[8, 9]),
            &free(),
        )
        .is_ok()
    );
    assert_eq!(
        fit(
            Cloud::new(&points).with_masses(&[1.0, 2.0]),
            Cloud::new(&points).with_masses(&[1.0, 2.5]),
            &free(),
        ),
        Err(AlignError::Config("the mass tables differ"))
    );
}

#[test]
fn a_negative_tie_counts_as_zero_and_a_zero_axis_is_refused() {
    let values = [3.0, 1.0, 0.0, -1.0];
    let vectors = [
        [0.0, 1.0, 0.0, 0.0],
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ];
    let strict = quaternion_from_spectrum(&values, &vectors, 0.0).unwrap();
    let negative = quaternion_from_spectrum(&values, &vectors, -1.0).unwrap();
    assert_eq!(strict, negative);
    assert!(strict[0] >= 0.0);
    assert_eq!(
        axis_angle([0.0, 0.0, 0.0], 1.0),
        Err(AlignError::Config("the axis has length zero"))
    );
    assert_eq!(
        axis_angle([f64::NAN, 0.0, 0.0], 1.0),
        Err(AlignError::NotFinite)
    );
}

#[test]
fn batches_and_the_upper_triangle_follow_the_pairs() {
    let reference = triangle();
    let mobile = turn(&reference, 0.3);
    let frames = [
        Cloud::new(&reference),
        Cloud::new(&mobile),
        Cloud::new(&reference),
    ];
    let config = free();
    let fits = fit_batch(Cloud::new(&reference), &frames, &config).unwrap();
    assert_eq!(fits.len(), 3);
    assert!(fits[0].rmsd < 1e-12);
    assert!(fits[1].rmsd < 1e-12);
    let direct = rmsd_batch(Cloud::new(&reference), &frames, PairMode::Direct, &config).unwrap();
    assert!(direct[0] < 1e-12);
    assert!(direct[1] > 0.05);
    let matrix = rmsd_matrix(&frames, PairMode::Aligned, &config).unwrap();
    assert_eq!(matrix.len(), 9);
    for index in 0..3 {
        assert_eq!(matrix[index * 3 + index], 0.0);
    }
    assert_eq!(matrix[1], matrix[3]);
    let pair = aligned_rmsd(frames[0], frames[1], &config).unwrap();
    assert_eq!(matrix[1], pair);
    let alone = fit(Cloud::new(&reference), frames[1], &config).unwrap();
    assert_eq!(fits[1].rmsd, alone.rmsd);
    assert_eq!(fits[1].quaternion, alone.quaternion);
    assert_eq!(fits[1].reference_center, alone.reference_center);
    assert_eq!(fits[1].mobile_center, alone.mobile_center);
    let upper = rmsd_upper(&frames, 0..3, PairMode::Direct, &config).unwrap();
    assert_eq!(upper.len(), 3);
    assert!(
        rmsd_upper(&frames, 0..0, PairMode::Direct, &config)
            .unwrap()
            .is_empty()
    );
    assert!(matches!(
        rmsd_upper(&frames, 0..4, PairMode::Direct, &config),
        Err(AlignError::Shape { .. })
    ));
    let short = [Cloud::new(&reference[..2])];
    assert!(matches!(
        rmsd_matrix(&[frames[0], short[0]], PairMode::Direct, &config),
        Err(AlignError::Shape { .. })
    ));
}

#[test]
fn extreme_coordinates_do_not_return_a_finite_wrong_shift() {
    let reference = [[1.0e200, 0.0, 0.0], [1.0e200 + 1.0, 0.0, 0.0]];
    let mobile = [[1.0e200 + 4.0, 0.0, 0.0], [1.0e200 + 5.0, 0.0, 0.0]];
    match fit(Cloud::new(&reference), Cloud::new(&mobile), &free()) {
        Ok(fit) => {
            assert!(fit.rmsd < 1e-6 * 1.0e200, "{}", fit.rmsd);
            assert!(fit.rmsd.is_finite());
        }
        Err(AlignError::Overflow) => {}
        Err(error) => panic!("{error:?}"),
    }
}
