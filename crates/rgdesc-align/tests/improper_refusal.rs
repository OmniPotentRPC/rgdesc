//! `Parity::Improper` is refused when the pose would be a translation.

use rgdesc_align::{
    AlignError, Cell, Cloud, Degenerate, FitConfig, Guard, MatchConfig, Motion, PairMode, Parity,
    Periodic, Placement, Point, Refine, RotationSolver, Search, align_into, aligned_rmsd,
    covariance, fit, fit_batch, match_structures, rmsd, rmsd_batch, rmsd_matrix, rmsd_upper,
};

fn refused_motion() -> AlignError {
    AlignError::Config("Parity::Improper with Motion::TranslationOnly; use Motion::Rigid")
}

fn refused_periodic() -> AlignError {
    AlignError::Config("Parity::Improper with Periodic::Translate and a cell; use Periodic::Rotate")
}

fn triangle() -> [Point; 3] {
    [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.2, 0.8, 0.0]]
}

fn cluster() -> Vec<Point> {
    vec![
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.2, 1.1, 0.0],
        [0.4, 0.3, 0.9],
        [-0.6, 0.4, 0.2],
        [0.3, -0.7, 0.5],
    ]
}

fn cube() -> Cell {
    Cell::orthorhombic([10.0, 10.0, 10.0], [true, true, true]).unwrap()
}

fn translation_only(parity: Parity) -> FitConfig {
    FitConfig::new()
        .with_periodic(Periodic::Ignore)
        .with_motion(Motion::TranslationOnly)
        .with_parity(parity)
}

fn shift(parity: Parity, placement: Placement) -> FitConfig {
    FitConfig::new()
        .with_parity(parity)
        .with_periodic(Periodic::Translate(placement))
}

#[test]
fn every_pose_entry_refuses_an_improper_translation() {
    let reference = triangle();
    let config = translation_only(Parity::Improper);
    assert_eq!(
        fit(Cloud::new(&reference), Cloud::new(&reference), &config).unwrap_err(),
        refused_motion()
    );
    let mut placed = [[9.0; 3]; 3];
    assert_eq!(
        align_into(
            Cloud::new(&reference),
            Cloud::new(&reference),
            &config,
            &mut placed
        )
        .unwrap_err(),
        refused_motion()
    );
    assert_eq!(placed[0][0], 9.0);
    assert_eq!(
        aligned_rmsd(Cloud::new(&reference), Cloud::new(&reference), &config).unwrap_err(),
        refused_motion()
    );
    let frames = [Cloud::new(&reference), Cloud::new(&reference)];
    assert_eq!(
        fit_batch(Cloud::new(&reference), &frames, &config).unwrap_err(),
        refused_motion()
    );
    assert_eq!(
        rmsd_batch(Cloud::new(&reference), &frames, PairMode::Aligned, &config).unwrap_err(),
        refused_motion()
    );
    assert_eq!(
        rmsd_matrix(&frames, PairMode::Aligned, &config).unwrap_err(),
        refused_motion()
    );
    assert_eq!(
        rmsd_upper(&frames, 0..0, PairMode::Aligned, &config).unwrap_err(),
        refused_motion()
    );
    let mut short = [[0.0; 3]; 1];
    assert_eq!(
        align_into(
            Cloud::new(&reference),
            Cloud::new(&reference),
            &config,
            &mut short
        )
        .unwrap_err(),
        refused_motion()
    );
}

#[test]
fn both_placements_and_a_wrapped_copy_are_refused() {
    let reference = triangle();
    let cell = cube();
    for placement in [Placement::Shift, Placement::NearestImage] {
        let config = shift(Parity::Improper, placement);
        assert_eq!(
            fit(
                Cloud::new(&reference).with_cell(cell),
                Cloud::new(&reference),
                &config
            )
            .unwrap_err(),
            refused_periodic(),
            "{placement:?}"
        );
        let found = match_structures(
            Cloud::new(&reference).with_cell(cell),
            Cloud::new(&reference),
            &MatchConfig::new().with_guard(Guard::Off).with_fit(config),
        );
        assert_eq!(found.unwrap_err(), refused_periodic(), "{placement:?}");
    }
    let body = cluster();
    let cell = cube();
    let improper = MatchConfig::new().with_fit(shift(Parity::Improper, Placement::Shift));
    assert_eq!(
        match_structures(
            Cloud::new(&body).with_cell(cell),
            Cloud::new(&body).with_cell(cell),
            &improper,
        )
        .unwrap_err(),
        refused_periodic()
    );
    let translated: Vec<Point> = body
        .iter()
        .map(|point| [point[0] + 10.0, point[1], point[2]])
        .collect();
    assert_eq!(
        match_structures(
            Cloud::new(&body).with_cell(cell),
            Cloud::new(&translated).with_cell(cell),
            &improper,
        )
        .unwrap_err(),
        refused_periodic()
    );
    let proper = match_structures(
        Cloud::new(&body).with_cell(cell),
        Cloud::new(&body).with_cell(cell),
        &MatchConfig::new().with_fit(shift(Parity::Proper, Placement::Shift)),
    )
    .unwrap();
    assert!(!proper.fit.reflected);
    assert!(proper.fit.rmsd < 1e-8, "rmsd {}", proper.fit.rmsd);
}

#[test]
fn empty_and_single_atom_clouds_are_refused_before_the_degenerate_rule() {
    let config = translation_only(Parity::Improper).with_degenerate(Degenerate::Reject);
    let empty: [Point; 0] = [];
    assert_eq!(
        fit(Cloud::new(&empty), Cloud::new(&empty), &config).unwrap_err(),
        refused_motion()
    );
    assert_eq!(
        match_structures(&empty, &empty, &MatchConfig::new().with_fit(config)).unwrap_err(),
        refused_motion()
    );
    assert_eq!(
        fit_batch(Cloud::new(&empty), &[], &config).unwrap_err(),
        refused_motion()
    );
    let point = [[0.0, 0.0, 0.0]];
    assert_eq!(
        fit(Cloud::new(&point), Cloud::new(&point), &config).unwrap_err(),
        refused_motion()
    );
    assert_eq!(
        match_structures(&point, &point, &MatchConfig::new().with_fit(config)).unwrap_err(),
        refused_motion()
    );
    let masses = [0.0, 0.0, 0.0];
    let body = triangle();
    assert_eq!(
        fit(
            Cloud::new(&body).with_masses(&masses),
            Cloud::new(&body).with_masses(&masses),
            &config
        )
        .unwrap_err(),
        refused_motion()
    );
}

#[test]
fn refine_none_and_the_other_refines_are_refused() {
    let cloud = [triangle()[0], triangle()[1], [0.15, 0.85, 0.4]];
    let translating = translation_only(Parity::Improper);
    for refine in [Refine::None, Refine::Once, Refine::Alternate { rounds: 2 }] {
        let config = MatchConfig::new()
            .with_search(Search::Global)
            .with_refine(refine)
            .with_guard(Guard::Off)
            .with_fit(translating);
        assert_eq!(
            match_structures(&cloud, &cloud, &config).unwrap_err(),
            refused_motion(),
            "{refine:?}"
        );
    }
    let seeded = MatchConfig::new()
        .with_search(Search::Seeded)
        .with_refine(Refine::Once)
        .with_guard(Guard::Off)
        .with_fit(translating);
    assert_eq!(
        match_structures(&cloud, &cloud, &seeded).unwrap_err(),
        refused_motion()
    );
    let cell = Cell::orthorhombic([12.0, 12.0, 12.0], [true, true, true]).unwrap();
    let periodic = MatchConfig::new()
        .with_search(Search::Local)
        .with_refine(Refine::Once)
        .with_guard(Guard::Off)
        .with_fit(shift(Parity::Improper, Placement::Shift));
    assert_eq!(
        match_structures(
            Cloud::new(&cloud).with_cell(cell),
            Cloud::new(&cloud),
            &periodic,
        )
        .unwrap_err(),
        refused_periodic()
    );
}

#[test]
fn direct_batches_accept_an_improper_translation() {
    let reference = triangle();
    let frames = [Cloud::new(&reference), Cloud::new(&reference)];
    let motion = translation_only(Parity::Improper);
    let batch = rmsd_batch(Cloud::new(&reference), &frames, PairMode::Direct, &motion).unwrap();
    assert_eq!(batch.len(), 2);
    assert!(batch.iter().all(|value| *value < 1e-12));
    let matrix = rmsd_matrix(&frames, PairMode::Direct, &motion).unwrap();
    assert_eq!(matrix.len(), 4);
    assert!(matrix[1] < 1e-12, "{matrix:?}");
    let upper = rmsd_upper(&frames, 0..2, PairMode::Direct, &motion).unwrap();
    assert_eq!(upper.len(), 1);
    assert!(upper[0] < 1e-12, "{upper:?}");
    assert!(
        rmsd_upper(&frames, 0..0, PairMode::Direct, &motion)
            .unwrap()
            .is_empty()
    );

    let cell = cube();
    let periodic = shift(Parity::Improper, Placement::NearestImage);
    let wrapped = [
        Cloud::new(&reference).with_cell(cell),
        Cloud::new(&reference).with_cell(cell),
    ];
    assert_eq!(
        rmsd_batch(
            Cloud::new(&reference).with_cell(cell),
            &wrapped,
            PairMode::Aligned,
            &periodic
        )
        .unwrap_err(),
        refused_periodic()
    );
    let direct = rmsd_batch(
        Cloud::new(&reference).with_cell(cell),
        &wrapped,
        PairMode::Direct,
        &periodic,
    )
    .unwrap();
    assert!(direct.iter().all(|value| *value < 1e-12));
    let matrix = rmsd_matrix(&wrapped, PairMode::Direct, &periodic).unwrap();
    assert!(matrix[1] < 1e-12, "{matrix:?}");
    let upper = rmsd_upper(&wrapped, 0..1, PairMode::Direct, &periodic).unwrap();
    assert_eq!(upper.len(), 1);
    assert!(upper[0] < 1e-12, "{upper:?}");

    let both =
        translation_only(Parity::Improper).with_periodic(Periodic::Translate(Placement::Shift));
    assert_eq!(
        fit(
            Cloud::new(&reference).with_cell(cell),
            Cloud::new(&reference).with_cell(cell),
            &both
        )
        .unwrap_err(),
        refused_motion()
    );
}

#[test]
fn translate_without_a_cell_and_either_keep_working() {
    let reference = triangle();
    let free = FitConfig::new()
        .with_periodic(Periodic::Translate(Placement::Shift))
        .with_parity(Parity::Improper);
    let found = fit(Cloud::new(&reference), Cloud::new(&reference), &free).unwrap();
    assert!(found.reflected);
    let either = translation_only(Parity::Either);
    let proper = fit(Cloud::new(&reference), Cloud::new(&reference), &either).unwrap();
    assert!(!proper.reflected);
    assert_eq!(proper.rotation[0][0], 1.0);
    assert_eq!(proper.rotation[1][1], 1.0);
    assert_eq!(proper.rotation[2][2], 1.0);
    let plain = fit(
        Cloud::new(&reference).with_cell(cube()),
        Cloud::new(&reference),
        &shift(Parity::Proper, Placement::Shift),
    )
    .unwrap();
    assert!(!plain.reflected);
    assert!(plain.rmsd < 1e-12, "rmsd {}", plain.rmsd);
    let matched = match_structures(
        &reference,
        &reference,
        &MatchConfig::new()
            .with_refine(Refine::Once)
            .with_guard(Guard::Off)
            .with_fit(translation_only(Parity::Either)),
    )
    .unwrap();
    assert!(!matched.fit.reflected);
    let either_cell = match_structures(
        Cloud::new(&reference).with_cell(cube()),
        Cloud::new(&reference).with_cell(cube()),
        &MatchConfig::new()
            .with_refine(Refine::Once)
            .with_guard(Guard::Off)
            .with_fit(shift(Parity::Either, Placement::Shift)),
    )
    .unwrap();
    assert!(!either_cell.fit.reflected);
    assert!(either_cell.fit.rmsd < 1e-8, "rmsd {}", either_cell.fit.rmsd);
    let distance = rmsd(
        Cloud::new(&reference),
        Cloud::new(&reference),
        &translation_only(Parity::Improper),
    )
    .unwrap();
    assert!(distance < 1e-12, "{distance}");
    let matrix = covariance(
        Cloud::new(&reference),
        Cloud::new(&reference),
        &translation_only(Parity::Improper),
    )
    .unwrap();
    assert!(matrix.as_flattened().iter().all(|value| value.is_finite()));
    let turning = FitConfig::new()
        .with_solver(RotationSolver::Adaptive)
        .with_parity(Parity::Improper)
        .with_periodic(Periodic::Rotate);
    let reflected = fit(
        Cloud::new(&reference).with_cell(cube()),
        Cloud::new(&reference),
        &turning,
    )
    .unwrap();
    assert!(reflected.reflected);
}
