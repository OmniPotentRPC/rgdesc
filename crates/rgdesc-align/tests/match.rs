//! Recovery of rigid copies, mirrors, fragments and periodic shifts.

use rgdesc_align::{
    AlignError, Anchors, AssignMethod, Cell, Cloud, Fit, FitConfig, Guard, MatchConfig,
    MatchSource, Parity, Periodic, Placement, Point, Refine, Search, match_structures,
    quaternion_to_matrix,
};

fn p(x: f64, y: f64, z: f64) -> Point {
    [x, y, z]
}

fn rot90(point: Point) -> Point {
    [-point[1], point[0], point[2]]
}

fn shift(point: Point, by: Point) -> Point {
    [point[0] + by[0], point[1] + by[1], point[2] + by[2]]
}

fn mirror_z(point: Point) -> Point {
    [point[0], point[1], -point[2]]
}

fn cluster() -> Vec<Point> {
    vec![
        p(0.0, 0.0, 0.0),
        p(1.0, 0.0, 0.0),
        p(0.2, 1.1, 0.0),
        p(0.4, 0.3, 0.9),
        p(-0.6, 0.4, 0.2),
        p(0.3, -0.7, 0.5),
    ]
}

fn moved(reference: &[Point], order: &[usize], map: impl Fn(Point) -> Point) -> Vec<Point> {
    order.iter().map(|&index| map(reference[index])).collect()
}

fn plain() -> MatchConfig {
    MatchConfig::new()
        .with_refine(Refine::None)
        .with_guard(Guard::Off)
        .with_fit(FitConfig::new().with_periodic(Periodic::Ignore))
}

fn pairs_follow(order: &[usize], reference_index: &[usize], mobile_index: &[usize]) -> bool {
    reference_index
        .iter()
        .zip(mobile_index)
        .all(|(&reference, &mobile)| order[mobile] == reference)
}

#[test]
fn a_seeded_search_recovers_a_rotated_permutation() {
    let reference = cluster();
    let order = [3usize, 0, 5, 1, 4, 2];
    let mobile = moved(&reference, &order, |point| {
        shift(rot90(point), p(4.0, -2.0, 0.5))
    });
    let config = MatchConfig::new()
        .with_search(Search::Seeded)
        .with_fit(FitConfig::new().with_periodic(Periodic::Ignore));
    let found = match_structures(&reference, &mobile, &config).unwrap();
    assert!(found.hausdorff < 1e-8, "hausdorff {}", found.hausdorff);
    assert!(pairs_follow(
        &order,
        &found.correspondence.reference,
        &found.correspondence.mobile
    ));
    assert!(found.evaluated > 0);
}

#[test]
fn a_rotated_permuted_copy_is_recovered() {
    let reference = cluster();
    let order = [3usize, 0, 5, 1, 4, 2];
    let mobile = moved(&reference, &order, |point| {
        shift(rot90(point), p(4.0, -2.0, 0.5))
    });
    let found = match_structures(&reference, &mobile, &plain()).unwrap();
    assert!(found.hausdorff < 1e-8, "hausdorff {}", found.hausdorff);
    assert!(pairs_follow(
        &order,
        &found.correspondence.reference,
        &found.correspondence.mobile
    ));
    assert!(!found.fit.reflected);
    assert_eq!(
        found.correspondence.permutation(reference.len()).as_deref(),
        Some(found.correspondence.mobile.as_slice())
    );
}

#[test]
fn either_recovers_a_mirror_and_proper_does_not() {
    let reference = vec![
        p(0.0, 0.0, 0.0),
        p(1.0, 0.0, 0.0),
        p(0.2, 1.0, 0.0),
        p(0.15, 0.25, 0.8),
    ];
    let order = [2usize, 0, 3, 1];
    let mobile = moved(&reference, &order, |point| {
        shift(mirror_z(rot90(point)), p(1.0, 2.0, -0.4))
    });
    let proper = match_structures(&reference, &mobile, &plain()).unwrap();
    assert!(
        proper.hausdorff > 0.05,
        "proper hausdorff {}",
        proper.hausdorff
    );
    let either = plain().with_fit(
        FitConfig::new()
            .with_parity(Parity::Either)
            .with_periodic(Periodic::Ignore),
    );
    let found = match_structures(&reference, &mobile, &either).unwrap();
    assert!(
        found.hausdorff < 1e-8,
        "either hausdorff {}",
        found.hausdorff
    );
    assert!(found.fit.reflected);
    assert!(pairs_follow(
        &order,
        &found.correspondence.reference,
        &found.correspondence.mobile
    ));
}

#[test]
fn a_fragment_is_found_inside_the_larger_cloud() {
    let reference = cluster();
    let order = [4usize, 1, 3];
    let fragment: Vec<Point> = order.iter().map(|&index| reference[index]).collect();
    let mobile = moved(&fragment, &[2, 0, 1], |point| {
        shift(rot90(point), p(-3.0, 1.5, 0.2))
    });
    let source = [4usize, 1, 3];
    let mobile_order = [2usize, 0, 1];
    let composed: Vec<usize> = mobile_order.iter().map(|&index| source[index]).collect();
    let found = match_structures(&reference, &mobile, &plain()).unwrap();
    assert!(found.hausdorff < 1e-8, "hausdorff {}", found.hausdorff);
    assert!(pairs_follow(
        &composed,
        &found.correspondence.reference,
        &found.correspondence.mobile
    ));
    assert!(found.correspondence.permutation(reference.len()).is_none());
}

#[test]
fn collinear_two_atom_and_one_atom_clouds_match() {
    let line = [
        p(0.0, 0.0, 0.0),
        p(1.0, 0.0, 0.0),
        p(2.5, 0.0, 0.0),
        p(4.0, 0.0, 0.0),
    ];
    let order = [3usize, 1, 0, 2];
    let mobile = moved(&line, &order, |point| {
        shift(rot90(point), p(0.4, -1.0, 2.0))
    });
    let found = match_structures(&line, &mobile, &plain()).unwrap();
    assert!(found.hausdorff < 1e-8, "line {}", found.hausdorff);
    assert!(pairs_follow(
        &order,
        &found.correspondence.reference,
        &found.correspondence.mobile
    ));

    let pair = [p(0.0, 0.0, 0.0), p(1.7, 0.0, 0.0)];
    let order = [1usize, 0];
    let mobile = moved(&pair, &order, rot90);
    let found = match_structures(&pair, &mobile, &plain()).unwrap();
    assert!(found.hausdorff < 1e-8, "pair {}", found.hausdorff);
    assert_eq!(found.correspondence.len(), 2);
    for point in found.placed(&mobile) {
        assert!(pair.iter().any(|other| {
            let d = p(
                point[0] - other[0],
                point[1] - other[1],
                point[2] - other[2],
            );
            d[0] * d[0] + d[1] * d[1] + d[2] * d[2] < 1e-16
        }));
    }

    let found = match_structures(&[p(1.0, 2.0, 3.0)], &[p(4.0, -1.0, 0.5)], &plain()).unwrap();
    assert!(found.hausdorff < 1e-8, "point {}", found.hausdorff);
    assert_eq!(found.correspondence.mobile, vec![0]);
}

#[test]
fn species_stay_inside_their_blocks() {
    let reference = [p(0.0, 0.0, 0.0), p(0.96, 0.1, 0.0), p(-0.2, 0.9, 0.05)];
    let species = [8u32, 1, 1];
    let order = [2usize, 0, 1];
    let mobile = moved(&reference, &order, |point| {
        shift(rot90(point), p(2.0, 0.3, -0.4))
    });
    let mobile_species = [species[order[0]], species[order[1]], species[order[2]]];
    let found = match_structures(
        Cloud::new(&reference).with_species(&species),
        Cloud::new(&mobile).with_species(&mobile_species),
        &plain(),
    )
    .unwrap();
    assert!(found.hausdorff < 1e-8, "hausdorff {}", found.hausdorff);
    assert!(pairs_follow(
        &order,
        &found.correspondence.reference,
        &found.correspondence.mobile
    ));
}

#[test]
fn matching_is_deterministic() {
    let reference = cluster();
    let order = [1usize, 4, 2, 5, 0, 3];
    let mobile = moved(&reference, &order, |point| {
        shift(rot90(point), p(-1.0, 2.0, 0.3))
    });
    let first = match_structures(&reference, &mobile, &plain()).unwrap();
    let second = match_structures(&reference, &mobile, &plain()).unwrap();
    assert_eq!(first, second);
}

#[test]
fn a_small_distortion_stays_near_the_rigid_copy() {
    let reference = cluster();
    let order = [5usize, 2, 0, 4, 1, 3];
    let mut mobile = moved(&reference, &order, |point| {
        shift(rot90(point), p(1.5, -0.7, 0.2))
    });
    for (index, point) in mobile.iter_mut().enumerate() {
        point[0] += 0.02 * ((index % 3) as f64 - 1.0);
        point[1] += 0.015 * ((index % 2) as f64);
        point[2] += 0.01 * (index as f64 - 2.0);
    }
    let found = match_structures(&reference, &mobile, &plain()).unwrap();
    assert!(found.hausdorff < 0.75, "hausdorff {}", found.hausdorff);
    assert_eq!(
        found,
        match_structures(&reference, &mobile, &plain()).unwrap()
    );
}

#[test]
fn periodic_translation_uses_the_near_image() {
    let cell = Cell::orthorhombic([10.0, 10.0, 10.0], [true, true, true]).unwrap();
    let reference = [p(1.0, 2.0, 3.0), p(1.4, 2.2, 3.1), p(1.1, 2.8, 2.7)];
    let order = [1usize, 2, 0];
    let mobile = moved(&reference, &order, |point| shift(point, p(6.0, 0.0, 0.0)));
    let config = MatchConfig::new()
        .with_refine(Refine::None)
        .with_guard(Guard::Off);
    let found = match_structures(
        Cloud::new(&reference).with_cell(cell),
        Cloud::new(&mobile),
        &config,
    )
    .unwrap();
    assert!(found.hausdorff < 1e-8, "hausdorff {}", found.hausdorff);
    assert!(pairs_follow(
        &order,
        &found.correspondence.reference,
        &found.correspondence.mobile
    ));
}

#[test]
fn budget_limits_evaluated_frames_and_bad_options_fail() {
    let reference = cluster();
    let mobile = moved(&reference, &[1, 2, 3, 4, 5, 0], rot90);
    let found = match_structures(&reference, &mobile, &plain().with_budget(Some(1))).unwrap();
    assert_eq!(found.evaluated, 1);
    let error = match_structures(&reference, &mobile, &plain().with_kmax(1.0)).unwrap_err();
    assert!(matches!(error, AlignError::Config(_)));
    let error = match_structures(
        Cloud::new(&[p(0.0, 0.0, 0.0), p(1.0, 0.0, 0.0)]).with_species(&[1, 1]),
        Cloud::new(&[p(0.2, 0.0, 0.0)]).with_species(&[2]),
        &plain(),
    )
    .unwrap_err();
    assert_eq!(error, AlignError::Coverage);
    let error = match_structures(
        &reference,
        &mobile,
        &plain().with_anchors(Anchors::Atoms {
            reference: vec![9],
            mobile: vec![],
        }),
    )
    .unwrap_err();
    assert!(matches!(error, AlignError::Config(_)));
}

#[test]
fn local_search_keeps_the_given_pose() {
    let reference = cluster();
    let config = plain().with_search(Search::Local);
    let found = match_structures(&reference, &reference, &config).unwrap();
    assert!(found.hausdorff < 1e-12);
    assert_eq!(found.evaluated, 0);
    assert_eq!(found.correspondence.mobile, vec![0, 1, 2, 3, 4, 5]);
}

#[test]
fn empty_clouds_match_without_a_search() {
    let found = match_structures(&[][..], &[][..], &plain()).unwrap();
    assert!(found.correspondence.is_empty());
    assert_eq!(found.hausdorff, 0.0);
}

#[test]
fn a_zero_budget_stays_unmatched() {
    let reference = cluster();
    let mobile = moved(&reference, &[1, 2, 3, 4, 5, 0], rot90);
    let error = match_structures(
        &reference,
        &mobile,
        &MatchConfig::new().with_budget(Some(0)),
    )
    .unwrap_err();
    assert_eq!(error, AlignError::NoMatch);
}

#[test]
fn a_missed_search_keeps_an_admissible_input_order() {
    let compact = cluster();
    let reference: Vec<Point> = compact
        .iter()
        .map(|point| [point[0] * 40.0, point[1] * 40.0, point[2] * 40.0])
        .collect();
    let mobile = compact;
    let config = MatchConfig::new().with_refine(Refine::Once);
    let found = match_structures(&reference, &mobile, &config).unwrap();
    assert_eq!(found.source, MatchSource::FixedOrder);
    assert_eq!(found.correspondence.mobile, vec![0, 1, 2, 3, 4, 5]);
    let error = match_structures(&reference, &mobile, &config.with_guard(Guard::Off)).unwrap_err();
    assert_eq!(error, AlignError::NoMatch);
}

#[test]
fn the_next_basis_is_used_when_the_nearest_has_no_candidate() {
    let reference = vec![
        p(0.2, 0.0, 0.0),
        p(0.0, 0.2, 0.0),
        p(-0.2, 0.0, 0.0),
        p(0.0, -0.2, 0.0),
        p(2.0, 0.0, 0.0),
        p(-2.0, 0.0, 0.0),
        p(0.0, 2.0, 0.0),
        p(0.0, -2.0, 0.0),
    ];
    let mobile = vec![
        p(2.0, 0.0, 0.1),
        p(-2.0, 0.0, -0.1),
        p(0.0, 2.0, 0.1),
        p(0.0, -2.0, -0.1),
        p(1.6, 1.6, 0.0),
        p(-1.6, -1.6, 0.0),
        p(1.6, -1.6, 0.0),
        p(-1.6, 1.6, 0.0),
    ];
    let found = match_structures(&reference, &mobile, &plain()).unwrap();
    assert!(found.evaluated > 0);
}

#[test]
fn published_and_endpoints_use_the_named_settings() {
    let published = MatchConfig::published();
    assert_eq!(published.refine, Refine::Once);
    assert_eq!(published.guard, Guard::Off);
    assert_eq!(published.fit.parity, Parity::Either);
    assert!((published.kmax - 1.8).abs() < 1e-12);
    assert!(!published.extra_frames);
    assert_eq!(published.fit.periodic, Periodic::Ignore);
    let endpoints = MatchConfig::endpoints();
    assert_eq!(endpoints.search, Search::Seeded);
    assert_eq!(endpoints.guard, Guard::FixedOrder);
    assert_eq!(endpoints.refine, Refine::Alternate { rounds: 8 });
    assert_eq!(endpoints.fit.parity, Parity::Proper);
    assert_eq!(endpoints.fit.periodic, Periodic::Ignore);
    let local = MatchConfig::local_endpoints();
    assert_eq!(local.search, Search::Local);
    assert_eq!(local.assignment, AssignMethod::Optimal);
    assert_eq!(local.guard, Guard::FixedOrder);
    assert_eq!(local.refine, Refine::Alternate { rounds: 8 });
    assert_eq!(local.fit.parity, Parity::Proper);
    assert_eq!(
        local.fit.periodic,
        Periodic::Translate(Placement::NearestImage)
    );
    assert!(!MatchConfig::new().extra_frames);
}

fn seeded() -> MatchConfig {
    MatchConfig::new()
        .with_search(Search::Seeded)
        .with_fit(FitConfig::new().with_periodic(Periodic::Ignore))
}

#[test]
fn seeded_rejects_refine_none() {
    let reference = cluster();
    let mobile = moved(&reference, &[1, 2, 0, 4, 3, 5], rot90);
    let config = seeded().with_refine(Refine::None);
    let error = match_structures(&reference, &mobile, &config).unwrap_err();
    assert_eq!(error, AlignError::Config("refine"));
}

#[test]
fn seeded_either_recovers_a_mirror() {
    let reference = vec![
        p(0.0, 0.0, 0.0),
        p(1.0, 0.0, 0.0),
        p(0.2, 1.0, 0.0),
        p(0.15, 0.25, 0.8),
    ];
    let order = [2usize, 0, 3, 1];
    let mobile = moved(&reference, &order, |point| {
        shift(mirror_z(rot90(point)), p(1.0, 2.0, -0.4))
    });
    let proper = match_structures(&reference, &mobile, &seeded()).unwrap();
    assert!(
        proper.hausdorff > 0.05,
        "proper hausdorff {}",
        proper.hausdorff
    );
    let either = seeded().with_fit(
        FitConfig::new()
            .with_parity(Parity::Either)
            .with_periodic(Periodic::Ignore),
    );
    let found = match_structures(&reference, &mobile, &either).unwrap();
    assert!(
        found.hausdorff < 1e-8,
        "either hausdorff {}",
        found.hausdorff
    );
    assert!(found.fit.reflected);
    assert!(pairs_follow(
        &order,
        &found.correspondence.reference,
        &found.correspondence.mobile
    ));
}

#[test]
fn seeded_finds_a_fragment() {
    let reference = cluster();
    let order = [4usize, 1, 3];
    let fragment: Vec<Point> = order.iter().map(|&index| reference[index]).collect();
    let mobile = moved(&fragment, &[2, 0, 1], |point| {
        shift(rot90(point), p(-3.0, 1.5, 0.2))
    });
    let source = [4usize, 1, 3];
    let mobile_order = [2usize, 0, 1];
    let composed: Vec<usize> = mobile_order.iter().map(|&index| source[index]).collect();
    let found = match_structures(&reference, &mobile, &seeded()).unwrap();
    assert!(found.hausdorff < 1e-8, "hausdorff {}", found.hausdorff);
    assert!(pairs_follow(
        &composed,
        &found.correspondence.reference,
        &found.correspondence.mobile
    ));
    assert!(found.correspondence.permutation(reference.len()).is_none());
}

#[test]
fn seeded_zero_budget_stays_unmatched() {
    let reference = cluster();
    let mobile = moved(&reference, &[1, 2, 3, 4, 5, 0], rot90);
    let error = match_structures(&reference, &mobile, &seeded().with_budget(Some(0))).unwrap_err();
    assert_eq!(error, AlignError::NoMatch);
}

fn quaternion_matches_rotation(fit: &Fit) {
    let matrix = quaternion_to_matrix(fit.quaternion);
    let sign = if fit.reflected { -1.0 } else { 1.0 };
    for (got, entry) in matrix
        .as_flattened()
        .iter()
        .zip(fit.rotation.as_flattened())
    {
        assert!((got - sign * entry).abs() < 1e-12, "{got} {entry}");
    }
}

#[test]
fn no_refinement_keeps_the_quaternion_of_the_rotation() {
    let reference = cluster();
    let turned = moved(&reference, &[0, 1, 2, 3, 4, 5], rot90);
    let proper = MatchConfig::new()
        .with_search(Search::Local)
        .with_refine(Refine::None)
        .with_fit(FitConfig::new().with_periodic(Periodic::Ignore));
    let found = match_structures(&reference, &turned, &proper).unwrap();
    assert!(!found.fit.reflected);
    quaternion_matches_rotation(&found.fit);
    let mirrored = moved(&reference, &[0, 1, 2, 3, 4, 5], mirror_z);
    let either = proper.with_fit(
        FitConfig::new()
            .with_periodic(Periodic::Ignore)
            .with_parity(Parity::Either),
    );
    let found = match_structures(&reference, &mirrored, &either).unwrap();
    assert!(found.fit.reflected);
    quaternion_matches_rotation(&found.fit);
}

fn det(matrix: &[[f64; 3]; 3]) -> f64 {
    matrix[0][0] * (matrix[1][1] * matrix[2][2] - matrix[1][2] * matrix[2][1])
        - matrix[0][1] * (matrix[1][0] * matrix[2][2] - matrix[1][2] * matrix[2][0])
        + matrix[0][2] * (matrix[1][0] * matrix[2][1] - matrix[1][1] * matrix[2][0])
}

fn improper_free() -> MatchConfig {
    MatchConfig::new().with_guard(Guard::Off).with_fit(
        FitConfig::new()
            .with_periodic(Periodic::Ignore)
            .with_parity(Parity::Improper),
    )
}

#[test]
fn seeded_improper_stays_a_reflection() {
    let reference = cluster();
    let config = improper_free().with_search(Search::Seeded);
    let found = match_structures(&reference, &reference, &config).unwrap();
    assert!(found.fit.reflected);
    assert!(det(&found.fit.rotation) < 0.0);
    assert!(found.hausdorff > 0.05, "hausdorff {}", found.hausdorff);
    let order = [2usize, 0, 3, 1];
    let chiral = vec![
        p(0.0, 0.0, 0.0),
        p(1.0, 0.0, 0.0),
        p(0.2, 1.0, 0.0),
        p(0.15, 0.25, 0.8),
    ];
    let mobile = moved(&chiral, &order, |point| {
        shift(mirror_z(rot90(point)), p(1.0, 2.0, -0.4))
    });
    let found = match_structures(&chiral, &mobile, &config).unwrap();
    assert!(found.hausdorff < 1e-8, "hausdorff {}", found.hausdorff);
    assert!(found.fit.reflected);
    assert!(det(&found.fit.rotation) < 0.0);
    assert!(pairs_follow(
        &order,
        &found.correspondence.reference,
        &found.correspondence.mobile
    ));
}

#[test]
fn improper_line_and_point_keep_a_reflection() {
    let line = [p(0.0, 0.0, 0.0), p(1.0, 0.0, 0.0), p(2.7, 0.0, 0.0)];
    let order = [2usize, 0, 1];
    let mobile = moved(&line, &order, rot90);
    for config in [
        improper_free().with_refine(Refine::Once),
        improper_free().with_refine(Refine::None),
    ] {
        let found = match_structures(&line, &mobile, &config).unwrap();
        assert!(found.hausdorff < 1e-8, "hausdorff {}", found.hausdorff);
        assert!(found.fit.reflected, "refine {:?}", config.refine);
        assert!(det(&found.fit.rotation) < 0.0);
        quaternion_matches_rotation(&found.fit);
        assert!(pairs_follow(
            &order,
            &found.correspondence.reference,
            &found.correspondence.mobile
        ));
    }
    let found = match_structures(
        &[p(1.0, 2.0, 3.0)],
        &[p(4.0, -1.0, 0.5)],
        &improper_free().with_refine(Refine::None),
    )
    .unwrap();
    assert!(found.hausdorff < 1e-8, "hausdorff {}", found.hausdorff);
    assert!(found.fit.reflected);
    assert!(det(&found.fit.rotation) < 0.0);
    quaternion_matches_rotation(&found.fit);
}

#[test]
fn local_and_fallback_improper_stay_reflections() {
    let reference = cluster();
    let local = improper_free()
        .with_search(Search::Local)
        .with_refine(Refine::None);
    let found = match_structures(&reference, &reference, &local).unwrap();
    assert!(found.fit.reflected);
    assert!(det(&found.fit.rotation) < 0.0);
    let mirrored = moved(&reference, &[0, 1, 2, 3, 4, 5], mirror_z);
    let found = match_structures(&reference, &mirrored, &local).unwrap();
    assert!(found.fit.reflected);
    assert!(det(&found.fit.rotation) < 0.0);
    let compact = cluster();
    let wide: Vec<Point> = compact
        .iter()
        .map(|point| [point[0] * 40.0, point[1] * 40.0, point[2] * 40.0])
        .collect();
    let fallback = improper_free()
        .with_refine(Refine::Once)
        .with_guard(Guard::FixedOrder);
    let found = match_structures(&wide, &compact, &fallback).unwrap();
    assert_eq!(found.source, MatchSource::FixedOrder);
    assert!(found.fit.reflected);
    assert!(det(&found.fit.rotation) < 0.0);
    let empty = match_structures(&[][..], &[][..], &improper_free()).unwrap();
    assert!(empty.correspondence.is_empty());
    assert!(empty.fit.reflected);
    assert!(det(&empty.fit.rotation) < 0.0);
}

#[test]
fn a_tiny_decoy_keeps_the_unit_correspondence() {
    let reference = vec![
        p(1.00, 0.00, 0.00),
        p(0.17, 0.98, 0.00),
        p(-0.80, 0.30, 0.10),
        p(0.10, -0.20, 1.40),
        p(-0.20, -0.90, -0.30),
        p(0.40, 0.20, -1.10),
    ];
    let mut mobile = reference.clone();
    mobile[0] = p(1.08, 0.00, 0.02);
    mobile[1] = p(0.20, 1.05, 0.02);
    mobile.push(p(1.00, 0.00, 3.50));
    mobile.push(p(0.17, 0.98, 3.50));
    let config = plain();
    let unit = match_structures(&reference, &mobile, &config).unwrap();
    let tiny_reference: Vec<Point> = reference
        .iter()
        .map(|point| p(point[0] * 1e-9, point[1] * 1e-9, point[2] * 1e-9))
        .collect();
    let tiny_mobile: Vec<Point> = mobile
        .iter()
        .map(|point| p(point[0] * 1e-9, point[1] * 1e-9, point[2] * 1e-9))
        .collect();
    let tiny = match_structures(&tiny_reference, &tiny_mobile, &config).unwrap();
    assert_eq!(tiny.correspondence.reference, unit.correspondence.reference);
    assert_eq!(tiny.correspondence.mobile, unit.correspondence.mobile);
    assert!(tiny.hausdorff < 1e-9 * 0.2, "hausdorff {}", tiny.hausdorff);
}

#[test]
fn a_distant_exact_copy_stops_early() {
    let reference = cluster();
    let mobile = moved(&reference, &[3, 0, 5, 1, 4, 2], |point| {
        shift(rot90(point), p(4.0, -2.0, 0.5))
    });
    let config = plain();
    let near = match_structures(&reference, &mobile, &config).unwrap();
    let offset = 1.0e10;
    let far_reference: Vec<Point> = reference
        .iter()
        .map(|point| p(point[0] + offset, point[1] + offset, point[2] + offset))
        .collect();
    let far_mobile: Vec<Point> = mobile
        .iter()
        .map(|point| p(point[0] + offset, point[1] + offset, point[2] + offset))
        .collect();
    let far = match_structures(&far_reference, &far_mobile, &config).unwrap();
    assert_eq!(far.correspondence.reference, near.correspondence.reference);
    assert_eq!(far.correspondence.mobile, near.correspondence.mobile);
    assert!(
        far.evaluated <= near.evaluated.max(2),
        "far {} near {}",
        far.evaluated,
        near.evaluated
    );
}
