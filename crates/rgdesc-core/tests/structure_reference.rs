//! Classes, deviations and orientations against those of two other programs.
#![allow(clippy::disallowed_methods)]

use rgdesc_core::{
    CellSpec, NeighborPair, StructureClass, SystemView, TemplateMatch,
    adaptive_common_neighbor_analysis, common_neighbor_analysis, nearest_neighbor_list,
    polyhedral_template_matching,
};
use std::collections::BTreeMap;
use std::f64::consts::{FRAC_PI_2, SQRT_2, TAU};

struct System {
    name: String,
    cutoff: f64,
    vectors: Vec<[f64; 3]>,
    /// Number of bonds with a number of common neighbours and of bonds between them.
    bonds: BTreeMap<[u8; 2], usize>,
    positions: Vec<[f64; 3]>,
    /// Classes with one cutoff and with a cutoff for every atom.
    classes: [Vec<StructureClass>; 2],
    templates: Vec<TemplateMatch>,
}

impl System {
    fn view(&self) -> SystemView<'_> {
        let vectors = [0, 1, 2].map(|k| self.vectors[k]);
        let cell = if vectors == [[0.0; 3]; 3] {
            CellSpec::Free
        } else {
            CellSpec::Triclinic {
                vectors,
                periodic: [true; 3],
            }
        };
        SystemView::new(&self.positions, None, cell, None).unwrap()
    }
}

/// The systems of the file that `structure_reference.py` writes.
fn systems() -> Vec<System> {
    let number = |text: &str| text.parse::<f64>().unwrap();
    let point = |fields: &[&str]| [0, 1, 2].map(|k| number(fields[k]));
    let class = |text: &str| match text {
        "fcc" => StructureClass::Fcc,
        "hcp" => StructureClass::Hcp,
        "bcc" => StructureClass::Bcc,
        "ico" => StructureClass::Icosahedral,
        "sc" => StructureClass::SimpleCubic,
        "other" => StructureClass::Other,
        _ => panic!("{text}"),
    };
    let mut all: Vec<System> = Vec::new();
    let text = include_str!("structure_reference.txt");
    for line in text.lines().filter(|line| !line.starts_with('#')) {
        let fields: Vec<&str> = line.split_whitespace().collect();
        if fields[0] == "system" {
            all.push(System {
                name: fields[1].into(),
                cutoff: number(fields[3]),
                vectors: Vec::new(),
                bonds: BTreeMap::new(),
                positions: Vec::new(),
                classes: [Vec::new(), Vec::new()],
                templates: Vec::new(),
            });
            continue;
        }
        let system = all.last_mut().unwrap();
        match fields[0] {
            "vector" => system.vectors.push(point(&fields[1..])),
            "bonds" => {
                for field in &fields[1..] {
                    let (key, count) = field.split_once(':').unwrap();
                    let (common, between) = key.split_once(',').unwrap();
                    let key = [common, between].map(|n| n.parse().unwrap());
                    system.bonds.insert(key, count.parse().unwrap());
                }
            }
            "atom" => {
                system.positions.push(point(&fields[1..]));
                system.classes[0].push(class(fields[4]));
                system.classes[1].push(class(fields[5]));
                system.templates.push(TemplateMatch {
                    class: class(fields[6]),
                    rmsd: number(fields[7]),
                    quaternion: [8, 9, 10, 11].map(|k| number(fields[k])),
                    nearest_distance: number(fields[12]),
                });
            }
            other => panic!("{other}"),
        }
    }
    assert_eq!(all.len(), 10);
    all
}

/// Whether the cutoffs of the two programs for the body-centred structure disagree about a bond
/// between the 14 nearest neighbours of atom `i`. The lattice constant is the mean of an
/// estimate from 8 of them and one from the other 6. The other program weighs these by the
/// numbers of atoms.
fn cutoffs_disagree(sys: &SystemView<'_>, i: usize) -> bool {
    let list = nearest_neighbor_list(sys, 14).unwrap();
    let nearest = list.neighbors_of(i);
    let (first, second) = nearest.split_at(8);
    let mean =
        |shell: &[NeighborPair]| shell.iter().map(|p| p.dist).sum::<f64>() / shell.len() as f64;
    let (first, second) = (2.0 / 3.0_f64.sqrt() * mean(first), mean(second));
    let [here, there] = [[7.0, 7.0], [8.0, 6.0]].map(|[a, b]| {
        let cutoff = 0.5 * (1.0 + SQRT_2) * (a * first + b * second) / 14.0;
        let bonded = |p: &NeighborPair, q: &NeighborPair| {
            let squares = (0..3).map(|k| (p.vec[k] - q.vec[k]).powi(2));
            squares.sum::<f64>().sqrt() < cutoff
        };
        let with = |p| nearest.iter().filter(move |&q| bonded(p, q)).count();
        nearest.iter().map(with).sum::<usize>()
    });
    here != there
}

#[test]
fn common_neighbours_are_those_of_another_program() {
    for system in systems() {
        let sys = system.view();
        let fixed = common_neighbor_analysis(&sys, system.cutoff).unwrap();
        assert_eq!(fixed.classes, system.classes[0], "{}", system.name);
        let mut bonds = BTreeMap::new();
        for [common, between, _] in fixed.signatures {
            *bonds.entry([common, between]).or_insert(0) += 1;
        }
        // Every bond is listed at both of its atoms.
        let twice = system.bonds.iter().map(|(&key, count)| (key, 2 * count));
        assert_eq!(bonds, twice.collect(), "{}", system.name);

        let adaptive = adaptive_common_neighbor_analysis(&sys).unwrap();
        let mut differing = 0;
        for (i, (found, want)) in adaptive.classes.iter().zip(&system.classes[1]).enumerate() {
            if found != want {
                let crystal = system.name.starts_with("bcc");
                assert!(crystal && cutoffs_disagree(&sys, i), "{} {i}", system.name);
                differing += 1;
            }
        }
        let expected = if system.name == "bcc_0.07" { 2 } else { 0 };
        assert_eq!(differing, expected, "{}", system.name);
    }
}

/// Neighbours of an atom in a template. The icosahedron of the other program has an axis of
/// five turns along z.
fn template(class: StructureClass, five_turns_along_z: bool) -> Vec<[f64; 3]> {
    let grid = (0..27).map(|k| [k / 9, k / 3 % 3, k % 3].map(|x| f64::from(x) - 1.0));
    let with_entries =
        |count| grid.filter(move |p| p.iter().filter(|&&x| x != 0.0).count() == count);
    let ring = |corners: i32, start: f64, radius: f64, height: f64| {
        (0..corners).map(move |k| {
            let (sine, cosine) = (start + TAU * f64::from(k) / f64::from(corners)).sin_cos();
            [radius * cosine, radius * sine, height]
        })
    };
    match class {
        StructureClass::SimpleCubic => with_entries(1).collect(),
        StructureClass::Fcc => with_entries(2).collect(),
        StructureClass::Bcc => with_entries(3).collect(),
        StructureClass::Hcp => {
            let (radius, height) = (3.0_f64.sqrt().recip(), (2.0_f64 / 3.0).sqrt());
            let layer = |z| ring(3, TAU / 12.0, radius, z);
            let layers = layer(height).chain(layer(-height));
            ring(6, 0.0, 1.0, 0.0).chain(layers).collect()
        }
        StructureClass::Icosahedral if five_turns_along_z => {
            let height = 5.0_f64.sqrt().recip();
            let layer = |sign: f64| ring(5, sign * FRAC_PI_2, 2.0 * height, sign * height);
            let ends = [[0.0, 0.0, 1.0], [0.0, 0.0, -1.0]];
            layer(1.0).chain(layer(-1.0)).chain(ends).collect()
        }
        StructureClass::Icosahedral => {
            let golden = 0.5 * (1.0 + 5.0_f64.sqrt());
            let corner = |p: [f64; 3]| {
                let long = |k: usize| p[(k + 1) % 3] == 0.0;
                [0, 1, 2].map(|k| p[k] * if long(k) { golden } else { 1.0 } / golden.hypot(1.0))
            };
            with_entries(2).map(corner).collect()
        }
        StructureClass::Other => Vec::new(),
    }
}

/// `p` after the rotation of the quaternion `[w, x, y, z]`.
fn turned([w, x, y, z]: [f64; 4], p: [f64; 3]) -> [f64; 3] {
    let cross = |[a, b, c]: [f64; 3]| [y * c - z * b, z * a - x * c, x * b - y * a];
    let turn = cross(p).map(|t| 2.0 * t);
    let rest = cross(turn);
    [0, 1, 2].map(|k| p[k] + w * turn[k] + rest[k])
}

#[test]
fn templates_are_those_of_the_library_of_the_method() {
    // The numbers of the file have ten decimals.
    let rounding = 0.51e-10;
    for system in systems() {
        let all = polyhedral_template_matching(&system.view(), f64::INFINITY).unwrap();
        for (i, (found, want)) in all.iter().zip(&system.templates).enumerate() {
            let name = format!("{} atom {i}: {found:?} {want:?}", system.name);
            assert_eq!(found.class, want.class, "{name}");
            if want.class == StructureClass::Other {
                assert_eq!(found.rmsd, f64::INFINITY, "{name}");
                continue;
            }
            assert!((found.rmsd - want.rmsd).abs() < rounding, "{name}");
            assert!(
                (found.nearest_distance - want.nearest_distance).abs() < rounding,
                "{name}"
            );
            // Both rotations turn the template to the same places.
            let places = template(want.class, true).into_iter();
            let places: Vec<_> = places.map(|p| turned(want.quaternion, p)).collect();
            for p in template(found.class, false) {
                let p = turned(found.quaternion, p);
                let near = |q: &[f64; 3]| (0..3).all(|k| (p[k] - q[k]).abs() < 8.0 * rounding);
                assert_eq!(places.iter().filter(|q| near(q)).count(), 1, "{name}");
            }
        }
    }
}
