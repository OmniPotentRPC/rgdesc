//! Sparse derivative blocks against the per-atom values that they differentiate.

use rgdesc_core::{
    Aggregation, CellSpec, DescError, Descriptor, InverseDistanceConfig, InverseDistanceDescriptor,
    Normalization, SoapConfig, SoapDescriptor, SteinhardtConfig, SteinhardtDescriptor, SystemView,
};

const CUTOFF: f64 = 3.0;

struct Case {
    name: &'static str,
    positions: Vec<[f64; 3]>,
    species: Vec<u32>,
    cell: CellSpec,
    moving: Vec<bool>,
}

impl Case {
    fn view<'a>(&'a self, positions: &'a [[f64; 3]]) -> SystemView<'a> {
        SystemView::new(
            positions,
            Some(&self.species),
            self.cell,
            Some(&self.moving),
        )
        .unwrap()
    }

    /// Lattice vectors and how many images to visit along each of them.
    fn lattice(&self) -> ([[f64; 3]; 3], [i32; 3]) {
        match self.cell {
            CellSpec::Triclinic { vectors, periodic } => {
                (vectors, periodic.map(|p| if p { 3 } else { 0 }))
            }
            _ => ([[0.0; 3]; 3], [0; 3]),
        }
    }

    /// Whether an image of atom `j` other than atom `i` itself is within the cutoff of atom `i`.
    fn within_cutoff(&self, i: usize, j: usize) -> bool {
        let (vectors, images) = self.lattice();
        for a in -images[0]..=images[0] {
            for b in -images[1]..=images[1] {
                for c in -images[2]..=images[2] {
                    if (j, a, b, c) == (i, 0, 0, 0) {
                        continue;
                    }
                    let d2: f64 = (0..3)
                        .map(|k| {
                            let d = self.positions[j][k] - self.positions[i][k]
                                + f64::from(a) * vectors[0][k]
                                + f64::from(b) * vectors[1][k]
                                + f64::from(c) * vectors[2][k];
                            d * d
                        })
                        .sum();
                    if d2.sqrt() < CUTOFF {
                        return true;
                    }
                }
            }
        }
        false
    }

    /// Positions among the moving atoms of centre `i` and of its neighbours.
    fn support(&self, i: usize) -> Vec<usize> {
        self.moving_atoms()
            .iter()
            .enumerate()
            .filter(|&(_, &j)| j == i || self.within_cutoff(i, j))
            .map(|(slot, _)| slot)
            .collect()
    }

    fn moving_atoms(&self) -> Vec<usize> {
        (0..self.moving.len()).filter(|&i| self.moving[i]).collect()
    }
}

fn cases() -> Vec<Case> {
    vec![
        Case {
            name: "cluster with a frozen atom, a distant pair and two single atoms",
            positions: vec![
                [0.0, 0.0, 0.0],
                [1.1, 0.2, -0.1],
                [-0.7, 0.9, 0.4],
                [0.3, -1.3, 1.2],
                [9.0, 0.0, 0.0],
                [9.9, 0.3, 0.2],
                [0.0, 9.0, 0.0],
                [0.0, 0.0, 9.0],
            ],
            species: vec![8, 1, 1, 6, 6, 1, 8, 1],
            cell: CellSpec::Free,
            moving: vec![true, true, false, true, true, false, false, true],
        },
        Case {
            name: "triclinic cell smaller than the cutoff",
            positions: vec![[0.1, 0.2, 0.3], [1.3, 1.4, 0.9], [2.0, 0.3, 1.8]],
            species: vec![6, 8, 1],
            cell: CellSpec::Triclinic {
                vectors: [[2.9, 0.0, 0.0], [0.5, 2.8, 0.0], [-0.3, 0.4, 3.1]],
                periodic: [true; 3],
            },
            moving: vec![true, false, true],
        },
        Case {
            name: "slab",
            positions: vec![
                [0.1, 0.2, 0.0],
                [2.3, 1.9, 1.1],
                [4.2, 0.4, 2.7],
                [1.0, 3.1, 7.5],
            ],
            species: vec![8, 6, 1, 1],
            cell: CellSpec::Triclinic {
                vectors: [[5.1, 0.0, 0.0], [0.7, 4.8, 0.0], [0.0, 0.0, 20.0]],
                periodic: [true, true, false],
            },
            moving: vec![false, true, true, true],
        },
    ]
}

fn soap(aggregation: Aggregation, normalization: Normalization) -> SoapDescriptor {
    SoapDescriptor::new(SoapConfig {
        cutoff: CUTOFF,
        gaussian_width: 0.4,
        max_radial: 3,
        max_angular: 2,
        species_vocab: vec![1, 6, 8],
        aggregation,
        normalization,
        ..Default::default()
    })
    .unwrap()
}

/// Derivative of the per-atom rows along one coordinate, by a central difference of
/// fourth order.
fn difference(plan: &dyn Descriptor, case: &Case, atom: usize, axis: usize) -> Vec<f64> {
    let h = 1e-3;
    let at = |t: f64| {
        let mut positions = case.positions.clone();
        positions[atom][axis] += t;
        plan.compute(&case.view(&positions)).unwrap()
    };
    let (m2, m1, p1, p2) = (at(-2.0 * h), at(-h), at(h), at(2.0 * h));
    (0..m1.len())
        .map(|k| (m2[k] - p2[k] + 8.0 * (p1[k] - m1[k])) / (12.0 * h))
        .collect()
}

#[test]
fn blocks_differentiate_the_rows_of_every_atom() {
    for case in cases() {
        for normalization in [
            Normalization::None,
            Normalization::L2Unit,
            Normalization::ContractiveL2,
        ] {
            let rows_plan = soap(Aggregation::PerAtom, normalization);
            let rows = rows_plan.compute(&case.view(&case.positions)).unwrap();
            let d = rows_plan.atom_dim();
            let n = case.positions.len();
            let slopes: Vec<[Vec<f64>; 3]> = case
                .moving_atoms()
                .iter()
                .map(|&atom| std::array::from_fn(|axis| difference(&rows_plan, &case, atom, axis)))
                .collect();

            for aggregation in [Aggregation::PerAtom, Aggregation::SystemMean] {
                let context = format!("{}, {normalization:?}, {aggregation:?}", case.name);
                let plan: Box<dyn Descriptor> = Box::new(soap(aggregation, normalization));
                let env = plan
                    .eval_sparse_environments(&case.view(&case.positions))
                    .unwrap();

                assert_eq!(env.features.dim(), (n, d), "{context}");
                assert_eq!(env.center_indices, (0..n).collect::<Vec<_>>(), "{context}");
                assert_eq!(env.center_species, case.species, "{context}");
                for i in 0..n {
                    assert_eq!(env.support[i], case.support(i), "{context}, centre {i}");
                    let blocks = &env.jacobian_blocks[i];
                    assert_eq!(blocks.dim(), (env.support[i].len(), 3, d), "{context}");
                    for f in 0..d {
                        let (got, want) = (env.features[[i, f]], rows[i * d + f]);
                        assert!(
                            (got - want).abs() <= 1e-14 * want.abs(),
                            "{context}, centre {i}, feature {f}: {got} against {want}"
                        );
                        for (slot, slope) in slopes.iter().enumerate() {
                            let stored = env.support[i].binary_search(&slot).ok();
                            for axis in 0..3 {
                                let got = stored.map_or(0.0, |k| blocks[[k, axis, f]]);
                                let want = slope[axis][i * d + f];
                                assert!(
                                    (got - want).abs() < 1e-8,
                                    "{context}, centre {i}, feature {f}, moving atom {slot}, \
                                     axis {axis}: {got} against {want}"
                                );
                            }
                        }
                    }
                }
            }
        }
    }
}

#[test]
fn packed_arrays_hold_the_values_of_every_block() {
    for case in cases() {
        let plan = soap(Aggregation::PerAtom, Normalization::None);
        let env = plan
            .eval_sparse_environments(&case.view(&case.positions))
            .unwrap();
        let packed = env.clone().into_packed();
        let (n, d) = env.features.dim();
        assert_eq!(packed.d_atom, d);
        assert_eq!(packed.center_indices, env.center_indices);
        assert_eq!(packed.center_species, env.center_species);
        assert_eq!(packed.support_offsets.len(), n + 1);
        assert_eq!(packed.support_offsets[0], 0);
        assert_eq!(packed.support_offsets[n], packed.support.len());
        assert_eq!(packed.features.len(), n * d);
        assert_eq!(packed.blocks.len(), packed.support.len() * 3 * d);
        for ((c, f), value) in env.features.indexed_iter() {
            assert_eq!(packed.features[c * d + f], *value, "{}", case.name);
        }
        for c in 0..n {
            let blocks = packed.support_offsets[c]..packed.support_offsets[c + 1];
            assert_eq!(packed.support[blocks.clone()], env.support[c]);
            for ((k, xyz, f), value) in env.jacobian_blocks[c].indexed_iter() {
                let b = blocks.start + k;
                assert_eq!(packed.blocks[(3 * b + xyz) * d + f], *value);
            }
        }
    }
}

#[test]
fn a_system_without_atoms_has_no_centres() {
    let sys = SystemView::new(&[], Some(&[]), CellSpec::Free, None).unwrap();
    let plan = soap(Aggregation::PerAtom, Normalization::None);
    let env = Descriptor::eval_sparse_environments(&plan, &sys).unwrap();
    assert_eq!(env.features.dim(), (0, plan.atom_dim()));
    assert!(env.center_indices.is_empty() && env.center_species.is_empty());
    assert!(env.support.is_empty() && env.jacobian_blocks.is_empty());
    assert_eq!(env.into_packed().support_offsets, [0]);
}

#[test]
fn other_families_refuse_sparse_environments() {
    let positions = [[0.0; 3], [1.2, 0.1, -0.2]];
    let sys = SystemView::new(&positions, None, CellSpec::Free, None).unwrap();
    let plans: [Box<dyn Descriptor>; 2] = [
        Box::new(InverseDistanceDescriptor::new(
            InverseDistanceConfig::default(),
        )),
        Box::new(SteinhardtDescriptor::new(SteinhardtConfig::default()).unwrap()),
    ];
    for plan in plans {
        let family = &plan.schema().family;
        match plan.eval_sparse_environments(&sys) {
            Err(DescError::Unsupported(message)) => assert!(message.contains(family.as_str())),
            other => panic!("{family}: {other:?}"),
        }
    }
}
