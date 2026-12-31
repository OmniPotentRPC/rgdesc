//! Atoms per second for the analysis of a face-centred crystal with displaced atoms.
#![allow(clippy::disallowed_methods)]

use criterion::{BenchmarkId, Criterion, Throughput, criterion_group, criterion_main};
use rgdesc_core::{
    CellSpec, SystemView, adaptive_common_neighbor_analysis, common_neighbor_analysis,
    polyhedral_template_matching, ring_census,
};
use std::f64::consts::{SQRT_2, TAU};
use std::hint::black_box;

/// `4 cells^3` atoms at a nearest distance of one. Every coordinate is moved by a normally
/// distributed distance with a standard deviation of 0.05.
fn crystal(cells: usize) -> (Vec<[f64; 3]>, CellSpec) {
    // SplitMix64 (doi:10.1145/2660193.2660195).
    let mut state = 0_u64;
    let mut uniform = || {
        state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let z = (state ^ (state >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        let z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        ((z ^ (z >> 31)) >> 11) as f64 * f64::EPSILON / 2.0
    };
    let mut positions = Vec::new();
    for k in 0..cells.pow(3) {
        let corner = [k / (cells * cells), k / cells % cells, k % cells];
        for site in [[0.0; 3], [0.0, 0.5, 0.5], [0.5, 0.0, 0.5], [0.5, 0.5, 0.0]] {
            positions.push([0, 1, 2].map(|axis| {
                let normal = (-2.0 * (1.0 - uniform()).ln()).sqrt() * (TAU * uniform()).cos();
                SQRT_2 * (corner[axis] as f64 + site[axis]) + 0.05 * normal
            }));
        }
    }
    let cell = CellSpec::Orthorhombic {
        lengths: [SQRT_2 * cells as f64; 3],
        periodic: [true; 3],
    };
    (positions, cell)
}

fn structure(c: &mut Criterion) {
    let cutoff = 0.5 * (1.0 + SQRT_2);
    let mut group = c.benchmark_group("structure");
    group.sample_size(10);
    for cells in [14, 30] {
        let (positions, cell) = crystal(cells);
        let atoms = positions.len();
        let sys = SystemView::new(&positions, None, cell, None).unwrap();
        let cluster = SystemView::new(&positions, None, CellSpec::Free, None).unwrap();
        group.throughput(Throughput::Elements(atoms as u64));
        group.bench_with_input(
            BenchmarkId::new("common_neighbor", atoms),
            &sys,
            |b, sys| {
                b.iter(|| common_neighbor_analysis(black_box(sys), cutoff).unwrap());
            },
        );
        group.bench_with_input(
            BenchmarkId::new("adaptive_common_neighbor", atoms),
            &sys,
            |b, sys| b.iter(|| adaptive_common_neighbor_analysis(black_box(sys)).unwrap()),
        );
        group.bench_with_input(
            BenchmarkId::new("polyhedral_template_matching", atoms),
            &sys,
            |b, sys| b.iter(|| polyhedral_template_matching(black_box(sys), 0.1).unwrap()),
        );
        group.bench_with_input(
            BenchmarkId::new("ring_census", atoms),
            &cluster,
            |b, sys| {
                b.iter(|| ring_census(black_box(sys), cutoff).unwrap());
            },
        );
    }
    group.finish();
}

criterion_group!(benches, structure);
criterion_main!(benches);
