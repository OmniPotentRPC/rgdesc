//! A uniform scaling of both clouds keeps the pairs.

use rgdesc_align::{
    Cloud, FitConfig, Match, MatchConfig, Parity, Periodic, Point, Scale, Search, match_structures,
    quaternion_to_matrix,
};

const SCALES: [f64; 6] = [1e-12, 1e-10, 1e-6, 1.0, 1e6, 1e10];

struct Draw(u64);

impl Draw {
    fn next(&mut self) -> f64 {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1);
        ((self.0 >> 11) as f64) / ((1_u64 << 53) as f64)
    }
}

fn cluster() -> Vec<Point> {
    vec![
        [0.0, 0.0, 0.0],
        [1.2, 0.15, 0.02],
        [0.18, 1.35, 0.07],
        [0.28, 0.22, 1.05],
        [-0.72, 0.48, 0.31],
        [0.41, -0.83, 0.57],
        [1.46, 1.05, 0.38],
    ]
}

fn species() -> Vec<u32> {
    vec![1, 6, 1, 8, 6, 7, 1]
}

fn row_mul(point: Point, rotation: [[f64; 3]; 3]) -> Point {
    [
        point[0] * rotation[0][0] + point[1] * rotation[1][0] + point[2] * rotation[2][0],
        point[0] * rotation[0][1] + point[1] * rotation[1][1] + point[2] * rotation[2][1],
        point[0] * rotation[0][2] + point[1] * rotation[1][2] + point[2] * rotation[2][2],
    ]
}

fn pose(
    reference: &[Point],
    order: &[usize],
    noise: f64,
    shift: Point,
) -> (Vec<Point>, Vec<usize>) {
    let rotation = quaternion_to_matrix([0.8, 0.4, 0.4, 0.2]);
    let mut draw = Draw(0x5CA1E);
    let mut mobile = Vec::with_capacity(order.len());
    let mut origin = Vec::with_capacity(order.len());
    for &index in order {
        let turned = row_mul(reference[index], rotation);
        mobile.push([
            turned[0] + noise * (draw.next() - 0.5) + shift[0],
            turned[1] + noise * (draw.next() - 0.5) + shift[1],
            turned[2] + noise * (draw.next() - 0.5) + shift[2],
        ]);
        origin.push(index);
    }
    for index in (1..mobile.len()).rev() {
        let other = (draw.next() * (index + 1) as f64) as usize;
        mobile.swap(index, other);
        origin.swap(index, other);
    }
    (mobile, origin)
}

fn scale_points(points: &[Point], scale: f64, offset: Point) -> Vec<Point> {
    points
        .iter()
        .map(|point| {
            [
                point[0] * scale + offset[0],
                point[1] * scale + offset[1],
                point[2] * scale + offset[2],
            ]
        })
        .collect()
}

fn pairs_of(found: &Match) -> Vec<(usize, usize)> {
    let mut pairs: Vec<(usize, usize)> = found
        .correspondence
        .reference
        .iter()
        .copied()
        .zip(found.correspondence.mobile.iter().copied())
        .collect();
    pairs.sort_unstable();
    pairs
}

fn planted(origin: &[usize], found: &Match) -> bool {
    found
        .correspondence
        .reference
        .iter()
        .zip(&found.correspondence.mobile)
        .all(|(&reference, &mobile)| origin[mobile] == reference)
}

fn species_of(species_ref: &[u32], origin: &[usize]) -> Vec<u32> {
    origin.iter().map(|&index| species_ref[index]).collect()
}

fn same_outcome(baseline: &Match, found: &Match, scale: f64, magnitude: f64) -> bool {
    let gap = (found.fit.rmsd / scale - baseline.fit.rmsd).abs();
    let room = 1e-3 * baseline.fit.rmsd.abs().max(1e-4)
        + 128.0 * magnitude.abs() * f64::EPSILON / scale.abs().max(1e-300);
    if pairs_of(baseline) == pairs_of(found) {
        return gap <= room;
    }
    gap <= room && found.correspondence.reference.len() == baseline.correspondence.reference.len()
}

fn run(
    reference: &[Point],
    mobile: &[Point],
    species_ref: &[u32],
    species_mob: &[u32],
    config: &MatchConfig,
) -> Match {
    match_structures(
        Cloud::new(reference).with_species(species_ref),
        Cloud::new(mobile).with_species(species_mob),
        config,
    )
    .unwrap()
}

fn configs() -> Vec<MatchConfig> {
    vec![
        MatchConfig::new(),
        MatchConfig::published(),
        MatchConfig::endpoints(),
        MatchConfig::local_endpoints(),
    ]
}

#[test]
fn scaled_noisy_clouds_keep_their_pairs() {
    let reference = cluster();
    let order = [3_usize, 0, 5, 1, 4, 2, 6];
    let (mobile, origin) = pose(&reference, &order, 0.02, [0.4, -0.2, 0.15]);
    let species_ref = species();
    let species_mob = species_of(&species_ref, &origin);
    for config in configs() {
        let base_ref = scale_points(&reference, 1.0, [0.0; 3]);
        let base_mob = scale_points(&mobile, 1.0, [0.0; 3]);
        let baseline = run(&base_ref, &base_mob, &species_ref, &species_mob, &config);
        if config.search != Search::Local {
            assert!(
                planted(&origin, &baseline),
                "scale 1 missed the planted pairs"
            );
        }
        for scale in SCALES {
            let scaled_ref = scale_points(&reference, scale, [0.0; 3]);
            let scaled_mob = scale_points(&mobile, scale, [0.0; 3]);
            let found = run(
                &scaled_ref,
                &scaled_mob,
                &species_ref,
                &species_mob,
                &config,
            );
            let magnitude = scale * 2.0;
            assert!(
                same_outcome(&baseline, &found, scale, magnitude),
                "scale {scale} pairs {:?} rmsd {} baseline {}",
                pairs_of(&found),
                found.fit.rmsd,
                baseline.fit.rmsd
            );
        }
    }
}

#[test]
fn an_offset_cloud_keeps_its_pairs() {
    let reference = cluster();
    let order = [3_usize, 0, 5, 1, 4, 2, 6];
    let (mobile, origin) = pose(&reference, &order, 0.02, [0.4, -0.2, 0.15]);
    let species_ref = species();
    let species_mob = species_of(&species_ref, &origin);
    let offset = [1.0e10, -2.0e10, 4.0e9];
    for config in configs() {
        let baseline = run(&reference, &mobile, &species_ref, &species_mob, &config);
        for scale in [1.0, 1e6] {
            let scaled_ref = scale_points(&reference, scale, offset);
            let scaled_mob = scale_points(&mobile, scale, offset);
            let found = run(
                &scaled_ref,
                &scaled_mob,
                &species_ref,
                &species_mob,
                &config,
            );
            let magnitude = 2.0e10 + scale * 2.0;
            assert!(
                same_outcome(&baseline, &found, scale, magnitude),
                "offset scale {scale}"
            );
        }
    }
}

#[test]
fn a_partial_cloud_keeps_its_pairs() {
    let mut reference = cluster();
    reference.push([3.2, -1.4, 0.7]);
    reference.push([-1.1, 2.2, -0.85]);
    let mut species_ref = species();
    species_ref.push(16);
    species_ref.push(15);
    let order = [4_usize, 1, 6, 0, 2, 5];
    let (mobile, origin) = pose(&reference, &order, 0.02, [-0.3, 0.55, 0.1]);
    let species_mob = species_of(&species_ref, &origin);
    for config in [MatchConfig::published(), MatchConfig::new()] {
        let baseline = run(&reference, &mobile, &species_ref, &species_mob, &config);
        assert!(planted(&origin, &baseline), "partial scale 1");
        for scale in SCALES {
            let found = run(
                &scale_points(&reference, scale, [0.0; 3]),
                &scale_points(&mobile, scale, [0.0; 3]),
                &species_ref,
                &species_mob,
                &config,
            );
            assert!(
                same_outcome(&baseline, &found, scale, scale * 4.0),
                "partial scale {scale}"
            );
        }
    }
}

#[test]
fn a_scaled_frame_keeps_its_pairs() {
    let reference = cluster();
    let order = [2_usize, 6, 1, 4, 0, 5, 3];
    let (mobile, origin) = pose(&reference, &order, 0.02, [0.2, 0.2, -0.4]);
    let species_ref = species();
    let species_mob = species_of(&species_ref, &origin);
    let config = MatchConfig::published().with_fit(
        FitConfig::new()
            .with_parity(Parity::Either)
            .with_periodic(Periodic::Ignore)
            .with_scale(Scale::Symmetric),
    );
    let baseline = run(&reference, &mobile, &species_ref, &species_mob, &config);
    assert!(planted(&origin, &baseline), "scaled frame");
    for scale in [1e-10, 1e6, 1e10] {
        let found = run(
            &scale_points(&reference, scale, [0.0; 3]),
            &scale_points(&mobile, scale, [0.0; 3]),
            &species_ref,
            &species_mob,
            &config,
        );
        assert!(
            same_outcome(&baseline, &found, scale, scale * 2.0),
            "active scale {scale}"
        );
    }
    let offset = [1.0e10, 0.0, -1.0e10];
    let found = run(
        &scale_points(&reference, 1.0, offset),
        &scale_points(&mobile, 1.0, offset),
        &species_ref,
        &species_mob,
        &config,
    );
    assert!(
        same_outcome(&baseline, &found, 1.0, 1.0e10),
        "active offset"
    );
}

#[test]
fn the_same_clouds_in_metres_give_the_same_pairs() {
    let mut draw = Draw(7);
    let rotation = quaternion_to_matrix([0.8, 0.4, 0.4, 0.2]);
    for case in 0..12 {
        let count = 8 + case % 5;
        let reference: Vec<Point> = (0..count)
            .map(|_| [3.0 * draw.next(), 3.0 * draw.next(), 3.0 * draw.next()])
            .collect();
        let mut mobile: Vec<Point> = reference
            .iter()
            .map(|point| {
                let turned = row_mul(*point, rotation);
                [
                    turned[0] + 0.05 * (draw.next() - 0.5),
                    turned[1] + 0.05 * (draw.next() - 0.5),
                    turned[2] + 0.05 * (draw.next() - 0.5),
                ]
            })
            .collect();
        for index in (1..count).rev() {
            let other = (draw.next() * (index + 1) as f64) as usize;
            mobile.swap(index, other);
        }
        let metres = |points: &[Point]| scale_points(points, 1e-10, [0.0; 3]);
        for config in [
            MatchConfig::new(),
            MatchConfig::published(),
            MatchConfig::endpoints(),
        ] {
            let angstrom =
                match_structures(Cloud::new(&reference), Cloud::new(&mobile), &config).unwrap();
            let metre = match_structures(
                Cloud::new(&metres(&reference)),
                Cloud::new(&metres(&mobile)),
                &config,
            )
            .unwrap();
            assert_eq!(
                pairs_of(&angstrom),
                pairs_of(&metre),
                "case {case} search {:?}",
                config.search
            );
        }
    }
}
