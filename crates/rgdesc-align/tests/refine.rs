//! Refinement of a match and the input order guard.

use rgdesc_align::{
    FitConfig, Guard, MatchConfig, Periodic, Point, Refine, Search, match_structures,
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

fn free() -> FitConfig {
    FitConfig::new().with_periodic(Periodic::Ignore)
}

fn moved(reference: &[Point], order: &[usize], map: impl Fn(Point) -> Point) -> Vec<Point> {
    order.iter().map(|&index| map(reference[index])).collect()
}

#[test]
fn one_refit_recovers_a_permuted_rotation() {
    let reference = cluster();
    let order = [3usize, 0, 5, 1, 4, 2];
    let mobile = moved(&reference, &order, |point| {
        shift(rot90(point), p(4.0, -2.0, 0.5))
    });
    let config = MatchConfig::new()
        .with_refine(Refine::Once)
        .with_guard(Guard::Off)
        .with_fit(free());
    let found = match_structures(&reference, &mobile, &config).unwrap();
    assert!(found.hausdorff < 1e-8, "hausdorff {}", found.hausdorff);
    assert!(found.fit.rmsd < 1e-8, "rmsd {}", found.fit.rmsd);
}

#[test]
fn alternate_refinement_and_the_input_order_guard() {
    let reference = cluster();
    let order = [1usize, 4, 2, 5, 0, 3];
    let mobile = moved(&reference, &order, |point| {
        shift(rot90(point), p(-1.0, 2.0, 0.3))
    });
    let alternate = MatchConfig::new()
        .with_refine(Refine::Alternate { rounds: 4 })
        .with_guard(Guard::Off)
        .with_fit(free());
    let found = match_structures(&reference, &mobile, &alternate).unwrap();
    assert!(found.hausdorff < 1e-8, "hausdorff {}", found.hausdorff);

    let rotated: Vec<Point> = reference
        .iter()
        .copied()
        .map(|point| shift(rot90(point), p(0.2, 0.4, -0.3)))
        .collect();
    let guarded = MatchConfig::new()
        .with_search(Search::Local)
        .with_refine(Refine::None)
        .with_guard(Guard::FixedOrder)
        .with_fit(free());
    let found = match_structures(&reference, &rotated, &guarded).unwrap();
    assert_eq!(found.source, rgdesc_align::MatchSource::FixedOrder);
    assert!(found.fit.rmsd < 1e-8, "rmsd {}", found.fit.rmsd);
}
