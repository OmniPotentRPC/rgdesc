//! Assignment and the two identity rules.

use rgdesc_align::{
    AlignError, AssignConfig, AssignMethod, AssignSolver, Cell, Cost, IdentityRule, Point, assign,
    identical,
};

fn p(x: f64, y: f64, z: f64) -> Point {
    [x, y, z]
}

fn brute_optimal(reference: &[Point], mobile: &[Point]) -> (Vec<usize>, f64) {
    let rows = reference.len();
    let cols = mobile.len();
    let width = rows.min(cols);
    let mut best_cost = f64::INFINITY;
    let mut best: Vec<usize> = Vec::new();
    let mut chosen = vec![false; cols];
    let mut current = vec![0; width];
    #[allow(clippy::too_many_arguments)]
    fn walk(
        reference: &[Point],
        mobile: &[Point],
        row: usize,
        width: usize,
        chosen: &mut [bool],
        current: &mut [usize],
        best_cost: &mut f64,
        best: &mut Vec<usize>,
    ) {
        if row == width {
            let cost: f64 = (0..width)
                .map(|index| {
                    let delta = [
                        reference[index][0] - mobile[current[index]][0],
                        reference[index][1] - mobile[current[index]][1],
                        reference[index][2] - mobile[current[index]][2],
                    ];
                    delta[0] * delta[0] + delta[1] * delta[1] + delta[2] * delta[2]
                })
                .sum();
            if cost < *best_cost {
                *best_cost = cost;
                *best = current.to_vec();
            }
            return;
        }
        for column in 0..mobile.len() {
            if chosen[column] {
                continue;
            }
            chosen[column] = true;
            current[row] = column;
            walk(
                reference,
                mobile,
                row + 1,
                width,
                chosen,
                current,
                best_cost,
                best,
            );
            chosen[column] = false;
        }
    }
    walk(
        reference,
        mobile,
        0,
        width,
        &mut chosen,
        &mut current,
        &mut best_cost,
        &mut best,
    );
    (best, best_cost)
}

#[test]
fn optimal_matches_every_bijection_of_three_points() {
    let reference = [p(0.0, 0.0, 0.0), p(1.2, 0.3, -0.4), p(-0.7, 2.0, 0.5)];
    let orders = [
        [0, 1, 2],
        [0, 2, 1],
        [1, 0, 2],
        [1, 2, 0],
        [2, 0, 1],
        [2, 1, 0],
    ];
    for order in orders {
        let mobile = [
            reference[order[0]],
            reference[order[1]],
            reference[order[2]],
        ];
        let mut inverse = [0usize; 3];
        for (mobile_index, reference_index) in order.into_iter().enumerate() {
            inverse[reference_index] = mobile_index;
        }
        let found = assign(&reference, &mobile, &AssignConfig::new()).unwrap();
        assert_eq!(found.reference, vec![0, 1, 2]);
        assert_eq!(found.mobile, inverse.to_vec());
        assert!(found.hausdorff() < 1e-12);
        assert_eq!(found.permutation(3).as_deref(), Some(inverse.as_slice()));
    }
}

#[test]
fn optimal_matches_brute_force_on_small_blocks() {
    let reference = [p(0.0, 0.2, 0.0), p(1.5, -0.4, 0.3), p(-0.8, 0.7, 1.1)];
    let mobile = [p(0.4, 1.2, -0.2), p(-1.0, 0.1, 0.6), p(2.0, 0.0, 0.4)];
    let found = assign(&reference, &mobile, &AssignConfig::new()).unwrap();
    let (columns, cost) = brute_optimal(&reference, &mobile);
    assert_eq!(found.mobile, columns);
    assert!((found.total - cost).abs() < 1e-9);

    let mobile_wide = [
        p(0.2, 0.0, 0.0),
        p(3.0, 1.0, 0.0),
        p(-0.5, 0.4, 0.2),
        p(1.0, -2.0, 0.5),
    ];
    let reference_narrow = [p(0.0, 0.1, 0.0), p(1.1, -1.8, 0.4)];
    let found = assign(&reference_narrow, &mobile_wide, &AssignConfig::new()).unwrap();
    let (columns, cost) = brute_optimal(&reference_narrow, &mobile_wide);
    assert_eq!(found.len(), 2);
    assert_eq!(found.reference, vec![0, 1]);
    assert_eq!(found.mobile, columns);
    assert!((found.total - cost).abs() < 1e-9);
    assert!(found.permutation(2).is_some());
}

#[test]
fn shortest_distance_keeps_a_tight_pair_that_optimal_spreads() {
    let reference = [p(0.0, 0.0, 0.0), p(3.0, 0.0, 0.0)];
    let mobile = [p(2.0, 0.0, 0.0), p(3.0, 1.0, 0.0)];
    let optimal = assign(&reference, &mobile, &AssignConfig::new()).unwrap();
    let shortest = assign(
        &reference,
        &mobile,
        &AssignConfig::new().with_method(AssignMethod::ShortestDistance),
    )
    .unwrap();
    assert_eq!(optimal.mobile, vec![0, 1]);
    assert_eq!(shortest.mobile, vec![1, 0]);
    assert!(shortest.total > optimal.total);
}

#[test]
fn squared_and_euclidean_costs_share_this_pairing() {
    let reference = [p(0.0, 0.0, 0.0), p(3.0, 0.0, 0.0)];
    let mobile = [p(2.0, 0.0, 0.0), p(3.0, 1.0, 0.0)];
    let squared = assign(&reference, &mobile, &AssignConfig::new()).unwrap();
    let euclidean = assign(
        &reference,
        &mobile,
        &AssignConfig::new().with_cost(Cost::Euclidean),
    )
    .unwrap();
    assert_eq!(squared.mobile, euclidean.mobile);
    assert!((squared.total - 5.0).abs() < 1e-12);
    assert!(euclidean.total > squared.total.sqrt());
}

#[test]
fn crossover_and_shortest_paths_agree_on_a_small_block() {
    let reference = [p(0.0, 0.2, 0.0), p(1.5, -0.4, 0.3), p(-0.8, 0.7, 1.1)];
    let mobile = [p(0.4, 1.2, -0.2), p(-1.0, 0.1, 0.6), p(2.0, 0.0, 0.4)];
    let paths = assign(&reference, &mobile, &AssignConfig::new()).unwrap();
    let walk = assign(
        &reference,
        &mobile,
        &AssignConfig::new().with_solver(AssignSolver::Crossover),
    )
    .unwrap();
    assert_eq!(paths.mobile, walk.mobile);
    assert!((paths.total - walk.total).abs() < 1e-9);
}

#[test]
fn species_blocks_do_not_cross() {
    let reference = [p(0.0, 0.0, 0.0), p(0.1, 0.0, 0.0)];
    let mobile = [p(0.05, 0.0, 0.0), p(0.0, 0.0, 0.0)];
    let reference_species = [1, 2];
    let mobile_species = [2, 1];
    let found = assign(
        rgdesc_align::Cloud::new(&reference).with_species(&reference_species),
        rgdesc_align::Cloud::new(&mobile).with_species(&mobile_species),
        &AssignConfig::new(),
    )
    .unwrap();
    assert_eq!(found.reference, vec![0, 1]);
    assert_eq!(found.mobile, vec![1, 0]);
}

#[test]
fn partial_overlap_pairs_the_shorter_side() {
    let reference = [p(0.0, 0.0, 0.0), p(1.0, 0.0, 0.0), p(0.0, 1.0, 0.0)];
    let mobile = [p(0.0, 1.0, 0.0), p(0.0, 0.0, 0.0)];
    let found = assign(&reference, &mobile, &AssignConfig::new()).unwrap();
    assert_eq!(found.len(), 2);
    assert_eq!(found.reference, vec![0, 2]);
    assert_eq!(found.mobile, vec![1, 0]);
    assert!(found.permutation(3).is_none());

    let found = assign(&mobile, &reference, &AssignConfig::new()).unwrap();
    assert_eq!(found.permutation(2).as_deref(), Some(&[2, 0][..]));
}

#[test]
fn periodic_distance_prefers_the_near_image() {
    let cell = Cell::orthorhombic([10.0, 10.0, 10.0], [true, true, true]).unwrap();
    let reference = [p(0.2, 0.0, 0.0), p(5.0, 0.0, 0.0)];
    let mobile = [p(9.9, 0.0, 0.0), p(5.0, 0.0, 0.0)];
    let found = assign(
        rgdesc_align::Cloud::new(&reference).with_cell(cell),
        rgdesc_align::Cloud::new(&mobile),
        &AssignConfig::new().with_cost(Cost::Euclidean),
    )
    .unwrap();
    assert_eq!(found.mobile, vec![0, 1]);
    assert!(found.distances[0] < 0.5);
    assert!(found.total < 1.0);
}

#[test]
fn shortest_distance_keeps_a_feasible_pairing_inside_the_limit() {
    let reference = [p(0.0, 0.0, 0.0), p(0.5, 0.0, 0.0)];
    let mobile = [p(0.1, 0.0, 0.0), p(-0.3, 0.0, 0.0)];
    let found = assign(
        &reference,
        &mobile,
        &AssignConfig::new()
            .with_method(AssignMethod::ShortestDistance)
            .with_limit(Some(0.45)),
    )
    .unwrap();
    assert_eq!(found.reference, vec![0, 1]);
    assert_eq!(found.mobile, vec![1, 0]);
    assert!(found.distances[0] <= 0.45 && found.distances[1] <= 0.45);
    assert!((found.total - 0.25).abs() < 1e-12);

    let error = assign(
        &reference,
        &mobile,
        &AssignConfig::new()
            .with_method(AssignMethod::ShortestDistance)
            .with_limit(Some(0.2)),
    )
    .unwrap_err();
    assert_eq!(error, AlignError::NoMatch);
}

#[test]
fn a_distance_limit_rejects_an_infeasible_block() {
    let reference = [p(0.0, 0.0, 0.0), p(1.0, 0.0, 0.0)];
    let mobile = [p(0.0, 5.0, 0.0), p(1.0, 5.0, 0.0)];
    let error = assign(
        &reference,
        &mobile,
        &AssignConfig::new().with_limit(Some(1.0)),
    )
    .unwrap_err();
    assert_eq!(error, AlignError::NoMatch);
}

#[test]
fn assignment_is_deterministic() {
    let reference = [p(0.2, -0.4, 0.6), p(1.0, 0.2, -0.1), p(-0.3, 0.8, 0.4)];
    let mobile = [p(0.5, 0.1, 0.2), p(-0.2, 0.4, 0.7), p(1.4, -0.3, 0.1)];
    let config = AssignConfig::new().with_method(AssignMethod::ShortestDistance);
    let first = assign(&reference, &mobile, &config).unwrap();
    let second = assign(&reference, &mobile, &config).unwrap();
    assert_eq!(first, second);
}

#[test]
fn identical_index_first_follows_readcon_ops() {
    let cell = Cell::orthorhombic([40.0, 40.0, 40.0], [true, true, true]).unwrap();
    let reused_a = [p(0.0, 0.0, 0.0), p(10.0, 0.0, 0.0)];
    let reused_b = [p(0.01, 0.0, 0.0), p(0.02, 0.0, 0.0)];
    assert!(
        !identical(
            rgdesc_align::Cloud::new(&reused_a).with_cell(cell),
            rgdesc_align::Cloud::new(&reused_b).with_cell(cell),
            0.1,
            IdentityRule::IndexFirst,
        )
        .unwrap()
    );
    assert!(
        !identical(
            rgdesc_align::Cloud::new(&reused_a).with_cell(cell),
            rgdesc_align::Cloud::new(&reused_b).with_cell(cell),
            0.1,
            IdentityRule::Optimal,
        )
        .unwrap()
    );

    let swap_a = [p(0.0, 0.0, 0.0), p(3.0, 0.0, 0.0)];
    let swap_b = [p(3.01, 0.0, 0.0), p(0.01, 0.0, 0.0)];
    assert!(
        identical(
            rgdesc_align::Cloud::new(&swap_a).with_cell(cell),
            rgdesc_align::Cloud::new(&swap_b).with_cell(cell),
            0.1,
            IdentityRule::IndexFirst,
        )
        .unwrap()
    );
    assert!(
        identical(
            rgdesc_align::Cloud::new(&swap_a).with_cell(cell),
            rgdesc_align::Cloud::new(&swap_b).with_cell(cell),
            0.1,
            IdentityRule::Optimal,
        )
        .unwrap()
    );
}

#[test]
fn index_first_rejects_an_in_range_species_mismatch() {
    let reference = [p(0.0, 0.0, 0.0), p(1.0, 0.0, 0.0)];
    let mobile = [p(0.0, 0.0, 0.0), p(1.0, 0.0, 0.0)];
    let reference_species = [1, 2];
    let mobile_species = [2, 1];
    let left = rgdesc_align::Cloud::new(&reference).with_species(&reference_species);
    let right = rgdesc_align::Cloud::new(&mobile).with_species(&mobile_species);
    assert!(!identical(left, right, 0.1, IdentityRule::IndexFirst).unwrap());
    assert!(identical(left, right, 2.0, IdentityRule::Optimal).unwrap());
    assert!(!identical(left, right, 0.1, IdentityRule::Optimal).unwrap());
}

#[test]
fn index_first_rematch_is_strict_and_exact_index_match_is_not() {
    let reference = [p(0.0, 0.0, 0.0)];
    let mobile = [p(0.1, 0.0, 0.0)];
    assert!(identical(&reference, &mobile, 0.1, IdentityRule::IndexFirst).unwrap());

    let reference = [p(0.0, 0.0, 0.0), p(10.0, 0.0, 0.0)];
    let mobile = [p(10.0, 0.0, 0.0), p(0.5, 0.0, 0.0)];
    assert!(!identical(&reference, &mobile, 0.5, IdentityRule::IndexFirst).unwrap());
    let mobile = [p(10.0, 0.0, 0.0), p(0.49, 0.0, 0.0)];
    assert!(identical(&reference, &mobile, 0.5, IdentityRule::IndexFirst).unwrap());
}

#[test]
fn identical_rejects_different_boxes_and_lengths() {
    let left = Cell::orthorhombic([40.0, 40.0, 40.0], [true, true, true]).unwrap();
    let right = Cell::orthorhombic([50.0, 40.0, 40.0], [true, true, true]).unwrap();
    let points = [p(0.0, 0.0, 0.0), p(1.0, 0.0, 0.0)];
    assert!(
        !identical(
            rgdesc_align::Cloud::new(&points).with_cell(left),
            rgdesc_align::Cloud::new(&points).with_cell(right),
            0.2,
            IdentityRule::IndexFirst,
        )
        .unwrap()
    );
    assert!(!identical(&points[..], &points[..1], 0.2, IdentityRule::Optimal).unwrap());
    assert!(identical(&[][..], &[][..], 0.0, IdentityRule::IndexFirst).unwrap());
}

#[test]
fn validation_errors_are_reported() {
    let points = [p(0.0, 0.0, 0.0), p(1.0, 0.0, 0.0)];
    let species = [1];
    let error = assign(
        rgdesc_align::Cloud::new(&points).with_species(&species),
        rgdesc_align::Cloud::new(&points),
        &AssignConfig::new(),
    )
    .unwrap_err();
    assert_eq!(error, AlignError::Species);

    let masses = [-1.0, 1.0];
    let error = assign(
        rgdesc_align::Cloud::new(&points).with_masses(&masses),
        rgdesc_align::Cloud::new(&points),
        &AssignConfig::new(),
    )
    .unwrap_err();
    assert_eq!(error, AlignError::Mass { index: 0 });

    let bad = [p(f64::NAN, 0.0, 0.0)];
    let error = assign(&bad, &bad, &AssignConfig::new()).unwrap_err();
    assert_eq!(error, AlignError::NotFinite);

    let error = identical(&points, &points, f64::NAN, IdentityRule::Optimal).unwrap_err();
    assert_eq!(error, AlignError::NotFinite);
    let error = assign(
        &points,
        &points,
        &AssignConfig::new().with_limit(Some(-0.1)),
    )
    .unwrap_err();
    assert!(matches!(error, AlignError::Config(_)));
}
