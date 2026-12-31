//! Recorded matches. The file sits beside this test, at `data/ira_reference.txt`.
//!
//! Points in that file are column vectors. `ROT` is stored row by row and multiplies on the
//! left, so it is [`rgdesc_align::Fit::column_rotation`]. The like for like search uses
//! [`Refine::Once`], [`Guard::Off`], [`Parity::Either`], [`Score::Hausdorff`],
//! [`AssignMethod::ShortestDistance`] and `kmax` 1.8. A second check uses the default
//! configuration on cases whose recorded mirror flag is 0. Where the recorded
//! permutation recovers the planted map, a noise free success has a paired distance under
//! `1e-8` and an asymmetric or partial cloud keeps that map. Where the recording missed the
//! planted map, the result only has to be no worse than the recorded distance. A recorded
//! failure may be refused or recovered. A recovery of a noise free failure stays under `1e-8`.

use rgdesc_align::{
    Anchors, AssignMethod, FitConfig, Guard, MatchConfig, Parity, Periodic, Refine, Score,
};

#[derive(Clone, Debug)]
struct Case {
    id: usize,
    kind: String,
    noise: f64,
    mirror: bool,
    valid: bool,
    hausdorff: f64,
    role_reference: bool,
    n_reference: usize,
    n_mobile: usize,
    species_reference: Vec<u32>,
    species_mobile: Vec<u32>,
    reference: Vec<[f64; 3]>,
    mobile: Vec<[f64; 3]>,
    anchor_reference: Vec<usize>,
    anchor_mobile: Vec<usize>,
    plant: Vec<usize>,
    perm: Vec<usize>,
}

fn numbers(line: &str) -> Vec<f64> {
    line.split_whitespace()
        .skip(1)
        .map(|token| token.parse().unwrap())
        .collect()
}

fn usize_list(line: &str) -> Vec<usize> {
    line.split_whitespace()
        .skip(1)
        .filter_map(|token| token.parse().ok())
        .collect()
}

fn ints(line: &str) -> Vec<i64> {
    line.split_whitespace()
        .skip(1)
        .map(|token| token.parse().unwrap())
        .collect()
}

fn points(values: &[f64]) -> Vec<[f64; 3]> {
    values
        .as_chunks::<3>()
        .0
        .iter()
        .map(|chunk| [chunk[0], chunk[1], chunk[2]])
        .collect()
}

fn load() -> Vec<Case> {
    let text = include_str!("data/ira_reference.txt");
    let mut cases = Vec::new();
    let mut current: Option<Case> = None;
    for line in text.lines() {
        let mut parts = line.split_whitespace();
        let Some(key) = parts.next() else { continue };
        match key {
            "CASE" => {
                current = Some(Case {
                    id: parts.next().unwrap().parse().unwrap(),
                    kind: String::new(),
                    noise: 0.0,
                    mirror: false,
                    valid: false,
                    hausdorff: f64::NAN,
                    role_reference: true,
                    n_reference: 0,
                    n_mobile: 0,
                    species_reference: Vec::new(),
                    species_mobile: Vec::new(),
                    reference: Vec::new(),
                    mobile: Vec::new(),
                    anchor_reference: Vec::new(),
                    anchor_mobile: Vec::new(),
                    plant: Vec::new(),
                    perm: Vec::new(),
                });
            }
            "END" => cases.push(current.take().unwrap()),
            "KIND" => current.as_mut().unwrap().kind = parts.next().unwrap().to_string(),
            "NOISE" => current.as_mut().unwrap().noise = parts.next().unwrap().parse().unwrap(),
            "MIRROR" => current.as_mut().unwrap().mirror = parts.next().unwrap() == "1",
            "VALID" => current.as_mut().unwrap().valid = parts.next().unwrap() == "1",
            "HD" => {
                let token = parts.next().unwrap();
                current.as_mut().unwrap().hausdorff = if token == "nan" {
                    f64::NAN
                } else {
                    token.parse().unwrap()
                };
            }
            "NREF" => {
                current.as_mut().unwrap().n_reference = parts.next().unwrap().parse().unwrap()
            }
            "NMOB" => current.as_mut().unwrap().n_mobile = parts.next().unwrap().parse().unwrap(),
            "ROLE1" => {
                current.as_mut().unwrap().role_reference = parts.next().unwrap() == "reference"
            }
            "SPECREF" => {
                current.as_mut().unwrap().species_reference = ints(line)
                    .into_iter()
                    .map(|v| u32::try_from(v).unwrap())
                    .collect();
            }
            "SPECMOB" => {
                current.as_mut().unwrap().species_mobile = ints(line)
                    .into_iter()
                    .map(|v| u32::try_from(v).unwrap())
                    .collect();
            }
            "XYZREF" => current.as_mut().unwrap().reference = points(&numbers(line)),
            "XYZMOB" => current.as_mut().unwrap().mobile = points(&numbers(line)),
            "ANCHOR1" | "ANCHOR2" => {
                let case = current.as_mut().unwrap();
                let indices: Vec<i64> = ints(line);
                let into_reference = (key == "ANCHOR1") == case.role_reference;
                let dest = if into_reference {
                    &mut case.anchor_reference
                } else {
                    &mut case.anchor_mobile
                };
                *dest = indices
                    .into_iter()
                    .filter(|index| *index >= 0)
                    .map(|index| index as usize)
                    .collect();
            }
            "PLANT" => current.as_mut().unwrap().plant = usize_list(line),
            "PERM" => current.as_mut().unwrap().perm = usize_list(line),
            _ => {}
        }
    }
    cases
}

fn anchors_of(case: &Case) -> Anchors {
    if case.anchor_reference.is_empty() && case.anchor_mobile.is_empty() {
        Anchors::Centroid
    } else {
        Anchors::Atoms {
            reference: case.anchor_reference.clone(),
            mobile: case.anchor_mobile.clone(),
        }
    }
}

fn like_for_like(case: &Case) -> MatchConfig {
    MatchConfig::new()
        .with_anchors(anchors_of(case))
        .with_refine(Refine::Once)
        .with_guard(Guard::Off)
        .with_assignment(AssignMethod::ShortestDistance)
        .with_score(Score::Hausdorff)
        .with_kmax(1.8)
        .with_fit(
            FitConfig::new()
                .with_parity(Parity::Either)
                .with_periodic(Periodic::Ignore),
        )
}

fn check(case: &Case, config: &MatchConfig) {
    let found = rgdesc_align::match_structures(
        rgdesc_align::Cloud::new(&case.reference).with_species(&case.species_reference),
        rgdesc_align::Cloud::new(&case.mobile).with_species(&case.species_mobile),
        config,
    );
    if !case.valid {
        if let Ok(found) = found {
            assert!(
                found.hausdorff.is_finite() && found.hausdorff < 1e-8,
                "case {} recovered hausdorff {}",
                case.id,
                found.hausdorff
            );
        }
        return;
    }
    let found = found.unwrap_or_else(|err| panic!("case {} failed: {err}", case.id));
    assert!(found.hausdorff.is_finite(), "case {}", case.id);
    let n1 = case.n_reference.min(case.n_mobile);
    let missed =
        case.perm.len() < n1 || case.plant.len() < n1 || case.perm[..n1] != case.plant[..n1];
    if missed {
        let slack = 1e-8_f64.max(case.hausdorff.abs() * 1e-9);
        assert!(
            found.hausdorff <= case.hausdorff + slack,
            "case {} hausdorff {} is worse than the recorded {}",
            case.id,
            found.hausdorff,
            case.hausdorff
        );
        return;
    }
    if case.noise == 0.0 {
        assert!(
            found.hausdorff < 1e-8,
            "case {} hausdorff {}",
            case.id,
            found.hausdorff
        );
    }
    if case.noise == 0.0 && (case.kind == "asymmetric" || case.kind == "partial") {
        let smaller = case.n_reference.min(case.n_mobile);
        assert_eq!(case.plant.len(), smaller, "case {}", case.id);
        let mut paired = vec![None; case.n_reference];
        for (&reference, &mobile) in found
            .correspondence
            .reference
            .iter()
            .zip(&found.correspondence.mobile)
        {
            paired[reference] = Some(mobile);
        }
        if case.role_reference {
            for (reference, &mobile) in case.plant.iter().enumerate() {
                assert_eq!(
                    paired[reference],
                    Some(mobile),
                    "case {} pair {reference}",
                    case.id
                );
            }
        } else {
            for (mobile, &reference) in case.plant.iter().enumerate() {
                assert_eq!(
                    paired[reference],
                    Some(mobile),
                    "case {} pair {reference}",
                    case.id
                );
            }
        }
    }
}

#[test]
fn recorded_matches_agree_on_paired_distance() {
    let cases = load();
    assert_eq!(cases.len(), 80);
    for case in cases {
        check(&case, &like_for_like(&case));
    }
}

#[test]
fn defaults_agree_on_unmirrored_cases() {
    let cases = load();
    let plain = MatchConfig::new();
    let mut seen = 0;
    for case in cases {
        if case.mirror {
            continue;
        }
        seen += 1;
        check(&case, &plain);
    }
    assert!(seen > 0);
}
