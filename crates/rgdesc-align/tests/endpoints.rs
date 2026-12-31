//! Named endpoint setting on the committed sample.

use std::path::PathBuf;

use rgdesc_align::{
    Cell, Cloud, FitConfig, Guard, MatchConfig, Parity, Periodic, Placement, Point, Refine, Search,
    fit, match_structures,
};

#[test]
fn endpoints_match_the_committed_sample() {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/data/endpoints.txt");
    let text = std::fs::read_to_string(&path).unwrap();
    let pairs = parse(&text);
    assert_eq!(pairs.len(), 12);
    let config = MatchConfig::endpoints();
    assert_eq!(config.search, Search::Seeded);
    assert_eq!(config.fit.parity, Parity::Proper);
    assert_eq!(config.fit.periodic, Periodic::Ignore);
    assert!(!config.extra_frames);
    for pair in &pairs {
        assert!(pair.n < 100, "{}", pair.name);
        let found = match_structures(
            Cloud::new(&pair.product).with_species(&pair.species),
            Cloud::new(&pair.reactant).with_species(&pair.species),
            &config,
        )
        .unwrap_or_else(|error| panic!("{}: {error}", pair.name));
        assert_eq!(
            found.correspondence.reference.len(),
            pair.n,
            "{}",
            pair.name
        );
        assert!(found.hausdorff.is_finite(), "{}", pair.name);
    }
    let claisen = pairs
        .iter()
        .find(|pair| pair.name == "eon-claisen")
        .unwrap();
    let once = MatchConfig::new()
        .with_refine(Refine::Once)
        .with_guard(Guard::Off)
        .with_fit(
            FitConfig::new()
                .with_parity(Parity::Proper)
                .with_periodic(Periodic::Ignore),
        );
    let found = match_structures(
        Cloud::new(&claisen.product).with_species(&claisen.species),
        Cloud::new(&claisen.reactant).with_species(&claisen.species),
        &once,
    )
    .unwrap();
    assert_eq!(found.correspondence.reference.len(), claisen.n);
    assert!(found.hausdorff.is_finite());
}

const SHUFFLED_LOCAL: &[&str] = &[
    "eon-neb-lj13",
    "eon-neb-morse",
    "eon-oxadiazole",
    "eon-cineb-xtb",
    "baker-01_hcn",
    "baker-03_h2co",
    "baker-09_parentdielsalder",
    "baker-10_tetrazine",
    "baker-23_hcn_h2",
    "baker-25_hcnh2",
];

const ROTATED_SEEDED: &[&str] = &[
    "eon-neb-morse",
    "eon-oxadiazole",
    "eon-cineb-xtb",
    "baker-01_hcn",
    "baker-09_parentdielsalder",
    "baker-10_tetrazine",
];

#[test]
fn local_endpoints_recover_a_shuffle() {
    let pairs = load();
    let config = MatchConfig::local_endpoints();
    for name in SHUFFLED_LOCAL {
        let pair = pairs.iter().find(|pair| pair.name == *name).unwrap();
        let (mobile, order) = shuffle(&pair.reactant, 0xE0A5_5EED);
        let species: Vec<u32> = order.iter().map(|&index| pair.species[index]).collect();
        let found = match_structures(
            Cloud::new(&pair.product).with_species(&pair.species),
            Cloud::new(&mobile).with_species(&species),
            &config,
        )
        .unwrap_or_else(|error| panic!("{name}: {error}"));
        assert!(
            restores(
                &order,
                &found.correspondence.reference,
                &found.correspondence.mobile
            ),
            "{name}"
        );
    }
}

#[test]
fn endpoints_recover_a_shuffled_rotation() {
    let pairs = load();
    let config = MatchConfig::endpoints();
    for name in ROTATED_SEEDED {
        let pair = pairs.iter().find(|pair| pair.name == *name).unwrap();
        let (shuffled, order) = shuffle(&pair.reactant, 0xE0A5_5EED);
        let species: Vec<u32> = order.iter().map(|&index| pair.species[index]).collect();
        let mobile: Vec<Point> = shuffled
            .iter()
            .map(|point| {
                let turned = [-point[1], point[0], point[2]];
                [turned[0] + 1.5, turned[1] - 0.7, turned[2] + 0.4]
            })
            .collect();
        let found = match_structures(
            Cloud::new(&pair.product).with_species(&pair.species),
            Cloud::new(&mobile).with_species(&species),
            &config,
        )
        .unwrap_or_else(|error| panic!("{name}: {error}"));
        assert!(
            restores(
                &order,
                &found.correspondence.reference,
                &found.correspondence.mobile
            ),
            "{name} rmsd {}",
            found.fit.rmsd
        );
    }
}

#[test]
fn local_endpoints_recover_one_wrapped_atom() {
    let pairs = load();
    let pair = pairs
        .iter()
        .find(|pair| pair.name == "eon-oxadiazole")
        .unwrap();
    let lengths = pair.cell.unwrap();
    let cell = Cell::orthorhombic(lengths, [true, true, true]).unwrap();
    let mut wrapped = pair.reactant.clone();
    wrapped[0][0] += lengths[0];
    let reference = Cloud::new(&pair.product)
        .with_species(&pair.species)
        .with_cell(cell);
    let mobile = Cloud::new(&wrapped)
        .with_species(&pair.species)
        .with_cell(cell);
    let found = match_structures(reference, mobile, &MatchConfig::local_endpoints()).unwrap();
    let identity: Vec<usize> = (0..pair.n).collect();
    assert!(restores(
        &identity,
        &found.correspondence.reference,
        &found.correspondence.mobile
    ));
    let file = fit(
        Cloud::new(&pair.product)
            .with_species(&pair.species)
            .with_cell(cell),
        Cloud::new(&pair.reactant)
            .with_species(&pair.species)
            .with_cell(cell),
        &FitConfig::new()
            .with_parity(Parity::Proper)
            .with_periodic(Periodic::Translate(Placement::NearestImage)),
    )
    .unwrap();
    assert!(found.fit.rmsd <= file.rmsd * 1.01 + 1e-8);
}

fn load() -> Vec<Pair> {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/data/endpoints.txt");
    parse(&std::fs::read_to_string(path).unwrap())
}

fn restores(order: &[usize], reference: &[usize], mobile: &[usize]) -> bool {
    reference
        .iter()
        .zip(mobile)
        .all(|(&reference, &mobile)| order[mobile] == reference)
}

fn shuffle(points: &[Point], seed: u64) -> (Vec<Point>, Vec<usize>) {
    let mut order: Vec<usize> = (0..points.len()).collect();
    let mut state = if seed == 0 { 1 } else { seed };
    let mut i = order.len();
    while i > 1 {
        i -= 1;
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        let j = (state as usize) % (i + 1);
        order.swap(i, j);
    }
    let moved = order.iter().map(|&index| points[index]).collect();
    (moved, order)
}

struct Pair {
    name: String,
    n: usize,
    species: Vec<u32>,
    cell: Option<[f64; 3]>,
    reactant: Vec<Point>,
    product: Vec<Point>,
}

fn parse(text: &str) -> Vec<Pair> {
    let mut pairs = Vec::new();
    let mut name = String::new();
    let mut species = Vec::new();
    let mut cell = None;
    let mut reactant = Vec::new();
    let mut product = Vec::new();
    for line in text.lines() {
        if line.starts_with('#') || line.is_empty() {
            continue;
        }
        let mut parts = line.split_whitespace();
        let Some(key) = parts.next() else { continue };
        match key {
            "PAIR" => name = parts.next().unwrap().to_string(),
            "SPECIES" => species = parts.map(atom).collect(),
            "CELL" => {
                let lengths: Vec<f64> = parts.map(|token| token.parse().unwrap()).collect();
                cell = if lengths.len() >= 3
                    && lengths[0] > 0.0
                    && lengths[1] > 0.0
                    && lengths[2] > 0.0
                {
                    Some([lengths[0], lengths[1], lengths[2]])
                } else {
                    None
                };
            }
            "REACTANT" => reactant = points(parts),
            "PRODUCT" => product = points(parts),
            "END" => {
                pairs.push(Pair {
                    name: name.clone(),
                    n: reactant.len(),
                    species: species.clone(),
                    cell,
                    reactant: reactant.clone(),
                    product: product.clone(),
                });
                cell = None;
            }
            _ => {}
        }
    }
    pairs
}

fn atom(token: &str) -> u32 {
    match token {
        "H" => 1,
        "C" => 6,
        "N" => 7,
        "O" => 8,
        "F" => 9,
        "Ne" => 10,
        "Si" => 14,
        "P" => 15,
        "S" => 16,
        "Cl" => 17,
        "Cr" => 24,
        "Pt" => 78,
        other => other.parse().unwrap(),
    }
}

fn points<'a>(parts: impl Iterator<Item = &'a str>) -> Vec<Point> {
    let values: Vec<f64> = parts.map(|token| token.parse().unwrap()).collect();
    values
        .chunks(3)
        .map(|chunk| [chunk[0], chunk[1], chunk[2]])
        .collect()
}
