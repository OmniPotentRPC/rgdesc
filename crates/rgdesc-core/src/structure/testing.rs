//! Random numbers and ideal structures for the tests of this module.
#![allow(clippy::disallowed_methods)]

use super::StructureClass;
use super::fit::{Quaternion, rotate};
use crate::system::{CellSpec, SystemView};
use std::f64::consts::{SQRT_2, TAU};

/// SplitMix64 (Steele, Lea and Flood, doi:10.1145/2660193.2660195).
pub(super) struct Random(u64);

impl Random {
    pub(super) fn new(seed: u64) -> Self {
        Self(seed)
    }

    fn bits(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    /// Uniform in `0..1`.
    pub(super) fn uniform(&mut self) -> f64 {
        (self.bits() >> 11) as f64 * f64::EPSILON / 2.0
    }

    /// An integer whose magnitude is below `bound`.
    pub(super) fn integer(&mut self, bound: i128) -> i128 {
        i128::from(self.bits()) % (2 * bound - 1) - (bound - 1)
    }

    /// Normally distributed with variance one.
    pub(super) fn normal(&mut self) -> f64 {
        let radius = (-2.0 * (1.0 - self.uniform()).ln()).sqrt();
        radius * (TAU * self.uniform()).cos()
    }

    pub(super) fn rotation(&mut self) -> Quaternion {
        let q = [0; 4].map(|_| self.normal());
        let length = q.iter().map(|x| x * x).sum::<f64>().sqrt();
        q.map(|x| x / length)
    }

    pub(super) fn shuffle<T>(&mut self, items: &mut [T]) {
        for k in (1..items.len()).rev() {
            items.swap(k, (self.bits() % (k as u64 + 1)) as usize);
        }
    }
}

/// A periodic crystal. The nearest atoms of a new one are at a distance of one.
#[derive(Clone)]
pub(super) struct Crystal {
    pub(super) vectors: [[f64; 3]; 3],
    pub(super) positions: Vec<[f64; 3]>,
}

impl Crystal {
    /// `cells` unit cells along each lattice vector.
    pub(super) fn new(class: StructureClass, cells: [usize; 3]) -> Self {
        let cube = |a: f64| [[a, 0.0, 0.0], [0.0, a, 0.0], [0.0, 0.0, a]];
        let faces = [[0.0; 3], [0.0, 0.5, 0.5], [0.5, 0.0, 0.5], [0.5, 0.5, 0.0]];
        let third = 1.0 / 3.0;
        let (unit, basis) = match class {
            StructureClass::SimpleCubic => (cube(1.0), &faces[..1]),
            StructureClass::Fcc => (cube(SQRT_2), &faces[..]),
            StructureClass::Bcc => (cube(2.0 / 3.0_f64.sqrt()), &[[0.0; 3], [0.5; 3]][..]),
            StructureClass::Hcp => (
                [
                    [1.0, 0.0, 0.0],
                    [-0.5, 0.75_f64.sqrt(), 0.0],
                    [0.0, 0.0, (8.0_f64 / 3.0).sqrt()],
                ],
                &[[0.0; 3], [third, 2.0 * third, 0.5]][..],
            ),
            StructureClass::Icosahedral | StructureClass::Other => {
                panic!("{class:?} is no crystal")
            }
        };
        let mut positions = Vec::new();
        for a in 0..cells[0] {
            for b in 0..cells[1] {
                for c in 0..cells[2] {
                    for site in basis {
                        let at = [a as f64 + site[0], b as f64 + site[1], c as f64 + site[2]];
                        positions.push(
                            [0, 1, 2].map(|k| {
                                at[0] * unit[0][k] + at[1] * unit[1][k] + at[2] * unit[2][k]
                            }),
                        );
                    }
                }
            }
        }
        let vectors = [0, 1, 2].map(|k| unit[k].map(|x| cells[k] as f64 * x));
        Self { vectors, positions }
    }

    pub(super) fn scaled(mut self, scale: f64) -> Self {
        let vectors = self.vectors.iter_mut().chain(&mut self.positions);
        vectors.for_each(|v| *v = v.map(|x| scale * x));
        self
    }

    pub(super) fn turned(mut self, rotation: Quaternion) -> Self {
        let vectors = self.vectors.iter_mut().chain(&mut self.positions);
        vectors.for_each(|v| *v = rotate(rotation, *v));
        self
    }

    pub(super) fn moved(mut self, by: [f64; 3]) -> Self {
        for p in &mut self.positions {
            *p = [0, 1, 2].map(|k| p[k] + by[k]);
        }
        self
    }

    /// Move every coordinate by a normally distributed distance.
    pub(super) fn displaced(mut self, random: &mut Random, deviation: f64) -> Self {
        for x in self.positions.as_flattened_mut() {
            *x += deviation * random.normal();
        }
        self
    }

    pub(super) fn view(&self) -> SystemView<'_> {
        let cell = CellSpec::Triclinic {
            vectors: self.vectors,
            periodic: [true; 3],
        };
        SystemView::new(&self.positions, None, cell, None).unwrap()
    }
}

/// Corners at a distance of one from the origin.
pub(super) fn icosahedron() -> Vec<[f64; 3]> {
    let golden = 0.5 * (1.0 + 5.0_f64.sqrt());
    let radius = golden.hypot(1.0);
    let (short, long) = (1.0 / radius, golden / radius);
    let mut corners = Vec::new();
    for k in 0..3 {
        for (a, b) in [
            (short, long),
            (short, -long),
            (-short, long),
            (-short, -long),
        ] {
            let mut p = [0.0; 3];
            p[(k + 1) % 3] = a;
            p[(k + 2) % 3] = b;
            corners.push(p);
        }
    }
    corners
}

/// Corners at a distance of one from the origin.
pub(super) fn cuboctahedron() -> Vec<[f64; 3]> {
    let half = 0.5_f64.sqrt();
    let mut corners = Vec::new();
    for k in 0..3 {
        for (a, b) in [(half, half), (half, -half), (-half, half), (-half, -half)] {
            let mut p = [0.0; 3];
            p[(k + 1) % 3] = a;
            p[(k + 2) % 3] = b;
            corners.push(p);
        }
    }
    corners
}
