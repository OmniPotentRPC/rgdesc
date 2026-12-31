//! The SOAP power spectrum, its derivatives and the functions they are built from, against
//! featomic 0.6.0.
//!
//! The measured differences are printed with
//! `cargo test -p rgdesc-metatensor --features featomic-oracle --test featomic_parity -- --nocapture`.

#![allow(clippy::disallowed_methods)]

use featomic::calculators::soap::{Cutoff, Smoothing};
use featomic::calculators::{
    CalculatorBase, Density, DensityKind, SoapRadialBasis, SphericalExpansion,
    SphericalExpansionBasis, SphericalExpansionParameters, TensorProductBasis,
};
use featomic::math::{SphericalHarmonics, SphericalHarmonicsArray};
use featomic::systems::UnitCell;
use featomic::{CalculationOptions, Calculator, SimpleSystem, System, Vector3D};
use rgdesc_core::spherical::{lm_index, n_lm, real_spherical_harmonics_and_grad};
use rgdesc_core::{
    AutoScaleParams, CellSpec, CutoffSmoothing, DescError, RadialBasis, RadialBasisKind,
    SoapConfig, SystemView,
};
use rgdesc_metatensor::{
    MetatensorError, OracleParityReport, power_spectrum_gradient_parity, power_spectrum_parity,
};
use std::f64::consts::PI;

/// `max_radial`, `max_angular`, `cutoff` and `gaussian_width`.
type Setting = (usize, usize, f64, f64);

/// Largest errors of the radial integrals of featomic and of their derivatives, relative to the
/// largest number at the same distance.
///
/// They come from a comparison with 50 digits at 199 distances up to the cutoff, with the formulas
/// of `crates/rgdesc-core/tests/gto_integrals.py`. rgdesc stays below 3.1e-13 and 1.6e-12 for all of
/// them, so featomic limits the agreement. It ends the asymptotic series of `1F1` after 30 terms
/// (`src/math/hyp1f1.rs:216-224`), and for a derivative it subtracts two numbers that are
/// `r^2 / s^2` times larger than their difference
/// (`src/calculators/soap/radial_integral/gto.rs:174-177`).
const FEATOMIC_ERRORS: [(Setting, [f64; 2]); 10] = [
    ((3, 2, 4.0, 0.3), [3.0e-14, 7.3e-13]),
    ((3, 8, 3.5, 0.6), [3.0e-14, 4.1e-14]),
    ((4, 3, 4.0, 0.3), [5.1e-14, 5.0e-12]),
    ((4, 3, 6.0, 0.25), [9.9e-14, 9.7e-12]),
    ((5, 3, 4.0, 0.3), [1.0e-13, 1.2e-12]),
    ((5, 5, 5.5, 0.5), [1.6e-12, 1.2e-10]),
    ((6, 4, 4.0, 0.3), [3.2e-13, 1.6e-11]),
    ((7, 4, 4.0, 0.3), [5.0e-12, 2.4e-11]),
    ((8, 6, 4.0, 0.3), [3.9e-11, 7.4e-10]),
    ((8, 6, 5.0, 0.2), [4.7e-11, 7.0e-10]),
];

/// Tolerances for values and derivatives, relative to the largest number of the same row.
///
/// A power spectrum is quadratic in the integrals, which doubles a relative error. Its derivative
/// is a sum of two such products, which doubles it once more.
fn tolerances(setting: Setting) -> [f64; 2] {
    let known = FEATOMIC_ERRORS.iter().find(|(s, _)| *s == setting);
    known.unwrap().1.map(|error| 4.0 * error)
}

struct Case {
    name: &'static str,
    positions: Vec<[f64; 3]>,
    species: Vec<u32>,
    cell: CellSpec,
}

impl Case {
    fn view(&self) -> SystemView<'_> {
        SystemView::new(&self.positions, Some(&self.species), self.cell, None).unwrap()
    }

    fn vocabulary(&self) -> Vec<u32> {
        let mut species = self.species.clone();
        species.sort_unstable();
        species.dedup();
        species
    }
}

fn free(name: &'static str, atoms: &[(u32, [f64; 3])]) -> Case {
    Case {
        name,
        positions: atoms.iter().map(|a| a.1).collect(),
        species: atoms.iter().map(|a| a.0).collect(),
        cell: CellSpec::Free,
    }
}

/// Atoms at the fractional coordinates `atoms` of the cell with the rows `vectors`.
fn crystal(
    name: &'static str,
    vectors: [[f64; 3]; 3],
    periodic: [bool; 3],
    atoms: &[(u32, [f64; 3])],
) -> Case {
    let positions = atoms
        .iter()
        .map(|(_, s)| std::array::from_fn(|x| (0..3).map(|k| s[k] * vectors[k][x]).sum::<f64>()))
        .collect();
    let diagonal = (0..3).all(|i| (0..3).all(|j| i == j || vectors[i][j] == 0.0));
    let cell = if diagonal {
        CellSpec::Orthorhombic {
            lengths: [vectors[0][0], vectors[1][1], vectors[2][2]],
            periodic,
        }
    } else {
        CellSpec::Triclinic { vectors, periodic }
    };
    Case {
        name,
        positions,
        species: atoms.iter().map(|a| a.0).collect(),
        cell,
    }
}

fn hydrogen_cyanide() -> Case {
    free(
        "HCN",
        &[
            (1, [0.0, 0.0, 0.0]),
            (6, [1.064, 0.0, 0.0]),
            (7, [2.220, 0.1, 0.0]),
        ],
    )
}

fn methanol() -> Case {
    free(
        "CH3OH",
        &[
            (6, [-0.047, 0.664, 0.0]),
            (8, [-0.047, -0.758, 0.0]),
            (1, [-1.093, 0.969, 0.0]),
            (1, [0.879, -1.046, 0.0]),
            (1, [0.438, 1.071, 0.889]),
            (1, [0.438, 1.071, -0.889]),
        ],
    )
}

fn molecules() -> Vec<Case> {
    vec![
        hydrogen_cyanide(),
        methanol(),
        free(
            "CHFClBr",
            &[
                (6, [0.0, 0.0, 0.0]),
                (1, [0.63, 0.63, 0.63]),
                (9, [-0.78, -0.78, 0.78]),
                (17, [-1.02, 1.02, -1.02]),
                (35, [1.12, -1.12, -1.12]),
            ],
        ),
        free(
            "CH3OH and a distant atom",
            &[
                (6, [-0.047, 0.664, 0.0]),
                (8, [-0.047, -0.758, 0.0]),
                (1, [-1.093, 0.969, 0.0]),
                (2, [0.0, 0.0, 31.0]),
            ],
        ),
        free("one atom", &[(2, [0.3, -0.2, 0.1])]),
    ]
}

/// A rock-salt cell with three edges, displaced atoms and one foreign atom.
fn displaced_rock_salt(edges: [f64; 3]) -> Vec<(u32, [f64; 3])> {
    let mut atoms = Vec::new();
    for i in 0..8usize {
        let site = [i & 1, (i >> 1) & 1, (i >> 2) & 1];
        let species = match (i, (site[0] + site[1] + site[2]) % 2) {
            (3, _) => 19,
            (_, 0) => 11,
            _ => 17,
        };
        let shift = |k: usize| 0.12 * ((3 * i + k) as f64 * 1.7 + 0.4).sin() / edges[k].abs();
        atoms.push((
            species,
            std::array::from_fn(|k| 0.5 * site[k] as f64 + shift(k)),
        ));
    }
    atoms
}

fn crystals() -> Vec<Case> {
    let all = [true; 3];
    let edges = [5.4, 5.7, 6.2];
    let diagonal = |e: [f64; 3]| [[e[0], 0.0, 0.0], [0.0, e[1], 0.0], [0.0, 0.0, e[2]]];
    vec![
        crystal(
            "orthorhombic",
            diagonal(edges),
            all,
            &displaced_rock_salt(edges),
        ),
        crystal(
            "triclinic",
            [[5.8, 0.7, -0.4], [-1.1, 6.0, 0.9], [0.5, -1.3, 6.4]],
            all,
            &[
                (14, [0.05, 0.10, 0.08]),
                (8, [0.31, 0.18, 0.15]),
                (8, [0.12, 0.38, 0.25]),
                (14, [0.50, 0.52, 0.55]),
                (8, [0.74, 0.60, 0.48]),
                (1, [0.85, 0.90, 0.71]),
            ],
        ),
        crystal(
            "one atom, triclinic cell below the cutoff",
            [[0.0, 1.8, 1.8], [1.8, 0.0, 1.8], [1.8, 1.8, 0.0]],
            all,
            &[(29, [0.1, 0.2, 0.3])],
        ),
        crystal(
            "two atoms, orthorhombic cell below the cutoff",
            diagonal([2.9, 3.0, 3.1]),
            all,
            &[(55, [0.0, 0.0, 0.0]), (17, [0.47, 0.52, 0.55])],
        ),
        crystal(
            "negative edge",
            diagonal([5.4, -5.7, 6.2]),
            all,
            &displaced_rock_salt([5.4, -5.7, 6.2]),
        ),
    ]
}

fn slabs() -> Vec<Case> {
    let atoms = [
        (12, [0.02, 0.05, 0.10]),
        (8, [0.55, 0.48, 0.12]),
        (12, [0.51, 0.03, 0.31]),
        (8, [0.04, 0.53, 0.33]),
        (1, [0.30, 0.28, 0.45]),
    ];
    let straight = [[4.2, 0.0, 0.0], [0.0, 4.4, 0.0], [0.0, 0.0, 9.0]];
    let tilted = [[3.9, 0.4, 1.1], [-0.8, 4.1, 0.6], [0.3, -0.5, 9.0]];
    vec![
        crystal("slab", straight, [true, true, false], &atoms),
        crystal("tilted slab", tilted, [true, true, false], &atoms),
        crystal("wire", straight, [true, false, false], &atoms),
        crystal("tilted wire", tilted, [false, true, false], &atoms),
        crystal("cluster in an open cell", tilted, [false; 3], &atoms),
    ]
}

/// Neighbours of atom 0 on both sides of the cutoff and of the start of the switching function.
/// All other distances are above the cutoff.
fn atoms_at_the_cutoff(cutoff: f64, width: f64) -> Case {
    let start = cutoff - width;
    let step = 1e-10;
    free(
        "atoms at the cutoff",
        &[
            (6, [0.0, 0.0, 0.0]),
            (1, [cutoff - step, 0.0, 0.0]),
            (1, [0.0, cutoff, 0.0]),
            (1, [0.0, 0.0, cutoff + step]),
            (8, [-start, 0.0, 0.0]),
            (8, [0.0, -start - step, 0.0]),
            (8, [0.0, 0.0, -start + step]),
        ],
    )
}

fn settings(max_radial: usize, max_angular: usize, case: &Case) -> SoapConfig {
    SoapConfig {
        max_radial,
        max_angular,
        species_vocab: case.vocabulary(),
        ..SoapConfig::default()
    }
}

fn setting(cfg: &SoapConfig) -> Setting {
    (
        cfg.max_radial,
        cfg.max_angular,
        cfg.cutoff,
        cfg.gaussian_width,
    )
}

/// Print a report and tell whether it is within the tolerance.
fn agrees(
    what: &str,
    tolerance: f64,
    case: &Case,
    cfg: &SoapConfig,
    report: &OracleParityReport,
) -> bool {
    let agrees = report.centers == case.positions.len()
        && report.max_rel_diff < tolerance
        && (1.0 - report.cosine_similarity).abs() < tolerance;
    println!(
        "{} {:<46} {:>2} {:>2}  {:<9} {:>8.1e} {:>8.1e} {:>8.1e}  {:?}",
        if agrees { ' ' } else { '!' },
        case.name,
        cfg.max_radial,
        cfg.max_angular,
        what,
        report.max_abs_diff,
        report.max_rel_diff,
        1.0 - report.cosine_similarity,
        report.worst,
    );
    agrees
}

fn values_agree(case: &Case, cfg: &SoapConfig) -> bool {
    let report = power_spectrum_parity(cfg, &[case.view()]).unwrap();
    let [tolerance, _] = tolerances(setting(cfg));
    agrees("values", tolerance, case, cfg, &report)
}

fn gradients_agree(case: &Case, cfg: &SoapConfig) -> bool {
    let report = power_spectrum_gradient_parity(cfg, &[case.view()]).unwrap();
    let [_, tolerance] = tolerances(setting(cfg));
    agrees("gradients", tolerance, case, cfg, &report)
}

/// Compare all cases before the test fails, so that its output shows each of them.
fn compare<'a>(cases: impl IntoIterator<Item = (&'a Case, SoapConfig)>) {
    let mut failed = Vec::new();
    for (case, cfg) in cases {
        // `&` instead of `&&`: both are printed.
        if !(values_agree(case, &cfg) & gradients_agree(case, &cfg)) {
            failed.push(case.name);
        }
    }
    assert!(failed.is_empty(), "above the tolerance: {failed:?}");
}

#[test]
fn power_spectra_of_molecules_agree() {
    let cases = molecules();
    compare(
        cases
            .iter()
            .flat_map(|case| [(3, 2), (6, 4), (8, 6)].map(|(n, l)| (case, settings(n, l, case)))),
    );
}

#[test]
fn power_spectra_of_crystals_agree() {
    let cases = crystals();
    compare(cases.iter().flat_map(|case| {
        let wide = SoapConfig {
            cutoff: 5.5,
            gaussian_width: 0.5,
            smoothing: CutoffSmoothing::ShiftedCosine { width: 1.0 },
            ..settings(5, 5, case)
        };
        [settings(3, 2, case), settings(6, 4, case), wide].map(|cfg| (case, cfg))
    }));
}

#[test]
fn power_spectra_of_slabs_and_wires_agree() {
    let cases = slabs();
    compare(cases.iter().map(|case| (case, settings(5, 3, case))));
}

#[test]
fn power_spectra_with_atoms_at_the_cutoff_agree() {
    let (cutoff, width) = (4.0, 0.5);
    let case = atoms_at_the_cutoff(cutoff, width);
    let cfg = SoapConfig {
        cutoff,
        smoothing: CutoffSmoothing::ShiftedCosine { width },
        ..settings(6, 4, &case)
    };
    // Atom 1 lies 1e-10 inside the cutoff, where featomic 0.6.0 rounds the argument
    // `PI * (r - radius + width) / width` of its sine (`src/calculators/soap/cutoff.rs:74-75`).
    // The switching function is 0 there in binary64, so the gradient of centre 1 is
    // proportional to the derivative of the switching function. The allowance is the
    // measured relative error of that derivative, rounded up to two digits.
    let (r, expected) = SWITCHING_DERIVATIVES[1];
    assert_eq!(case.positions[1], [r, 0.0, 0.0]);
    let (value, derivative) = cfg.smoothing.eval_and_deriv(r, cutoff);
    assert_eq!(value, 0.0);
    assert!(switching_derivative_is_exact(derivative, expected));
    let [_, tolerance] = tolerances(setting(&cfg));
    let report = power_spectrum_gradient_parity(&cfg, &[case.view()]).unwrap();
    let mut positions = case.positions.clone();
    let mut species = case.species.clone();
    positions.remove(1);
    species.remove(1);
    let without = Case {
        name: "atoms at the cutoff, apart from atom 1",
        positions,
        species,
        cell: case.cell,
    };
    // `&` instead of `&&`: every comparison is printed.
    let agree = values_agree(&case, &cfg)
        & agrees(
            "gradients",
            tolerance + FEATOMIC_SWITCHING_RELATIVE_ERROR,
            &case,
            &cfg,
            &report,
        )
        & gradients_agree(&without, &cfg);
    assert!(agree, "above the tolerance: {}", case.name);
    // Without switching the neighbour just inside the cutoff has its full weight. There are no
    // derivatives for the one exactly at the jump.
    let step = SoapConfig {
        smoothing: CutoffSmoothing::None,
        ..cfg
    };
    assert!(values_agree(&case, &step));
}

/// featomic lists 3 centre species x 6 species pairs x 49 pairs of radial functions x 5 values of
/// `l`, rgdesc the 231 pairs of its 21 channels x 5.
#[test]
fn hydrogen_cyanide_has_the_expected_dimensions() {
    let case = hydrogen_cyanide();
    let cfg = settings(7, 4, &case);
    for report in [
        power_spectrum_parity(&cfg, &[case.view()]).unwrap(),
        power_spectrum_gradient_parity(&cfg, &[case.view()]).unwrap(),
    ] {
        assert_eq!((report.oracle_dim, report.rgdesc_dim), (4410, 1155));
    }
    compare([(&case, cfg)]);
}

#[test]
fn options_of_the_power_spectrum_agree() {
    let case = methanol();
    let base = settings(4, 3, &case);
    let options = [
        SoapConfig {
            center_atom_weight: 0.0,
            ..base.clone()
        },
        SoapConfig {
            center_atom_weight: 0.5,
            ..base.clone()
        },
        SoapConfig {
            off_diagonal_sqrt2: false,
            ..base.clone()
        },
        SoapConfig {
            include_l0: false,
            ..base.clone()
        },
        // One channel for all species.
        SoapConfig {
            species_vocab: Vec::new(),
            ..base.clone()
        },
        // A species that no atom has.
        SoapConfig {
            species_vocab: vec![1, 6, 7, 8],
            ..base.clone()
        },
        SoapConfig {
            smoothing: CutoffSmoothing::None,
            ..base.clone()
        },
        SoapConfig {
            cutoff: 6.0,
            gaussian_width: 0.25,
            smoothing: CutoffSmoothing::ShiftedCosine { width: 6.0 },
            ..base
        },
    ];
    compare(options.map(|cfg| (&case, cfg)));
}

/// Several systems at once, one of them without atoms, and derivatives for some of the atoms.
#[test]
fn systems_are_compared_together() {
    let (first, second) = (hydrogen_cyanide(), methanol());
    let empty = SystemView::new(
        &[],
        Some(&[]),
        CellSpec::Orthorhombic {
            lengths: [5.0; 3],
            periodic: [true, true, false],
        },
        None,
    )
    .unwrap();
    let mask = [false, true, false, true, true, false];
    let masked = SystemView::new(
        &second.positions,
        Some(&second.species),
        CellSpec::Free,
        Some(&mask),
    )
    .unwrap();
    let systems = [first.view(), empty, masked];
    let cfg = SoapConfig {
        species_vocab: vec![1, 6, 7, 8],
        ..settings(4, 3, &first)
    };
    let reports = [
        power_spectrum_parity(&cfg, &systems).unwrap(),
        power_spectrum_gradient_parity(&cfg, &systems).unwrap(),
    ];
    for (report, tolerance) in reports.iter().zip(tolerances(setting(&cfg))) {
        assert_eq!(report.centers, 9);
        assert!(report.max_rel_diff < tolerance, "{report:?}");
    }
}

#[test]
fn settings_without_a_counterpart_are_refused() {
    let case = hydrogen_cyanide();
    let base = settings(3, 2, &case);
    for cfg in [
        SoapConfig {
            auto_scale: Some(AutoScaleParams::default()),
            ..base.clone()
        },
        SoapConfig {
            radial_basis: RadialBasisKind::Chebyshev,
            ..base.clone()
        },
        SoapConfig {
            smoothing: CutoffSmoothing::PolynomialC2 { width: 0.5 },
            ..base.clone()
        },
        SoapConfig {
            smoothing: CutoffSmoothing::ShiftedCosine { width: 4.5 },
            ..base.clone()
        },
    ] {
        let result = power_spectrum_parity(&cfg, &[case.view()]);
        assert!(
            matches!(
                result,
                Err(MetatensorError::Core(DescError::Unsupported(_)))
            ),
            "{result:?}"
        );
    }

    let empty = SystemView::new(&[], Some(&[]), CellSpec::Free, None).unwrap();
    for systems in [&[][..], &[empty][..]] {
        for result in [
            power_spectrum_parity(&base, systems),
            power_spectrum_gradient_parity(&base, systems),
        ] {
            assert!(
                matches!(
                    result,
                    Err(MetatensorError::Core(DescError::InvalidGeometry(_)))
                ),
                "{result:?}"
            );
        }
    }
}

/// featomic panics when `exp(-c r^2) 1F1(z)` overflows, which needs `z > 709`.
#[test]
fn a_panic_of_featomic_is_an_error() {
    let pair = free("pair", &[(1, [0.0, 0.0, 0.0]), (1, [5.9, 0.0, 0.0])]);
    let cfg = SoapConfig {
        cutoff: 6.0,
        gaussian_width: 0.15,
        ..settings(3, 2, &pair)
    };
    let error = power_spectrum_parity(&cfg, &[pair.view()]).unwrap_err();
    assert!(
        error.to_string().contains("radial integral"),
        "unexpected message: {error}"
    );
}

/// `values` and the derivatives with respect to the unit vector.
fn featomic_harmonics(
    l_max: usize,
    direction: [f64; 3],
) -> (SphericalHarmonicsArray, [SphericalHarmonicsArray; 3]) {
    let mut values = SphericalHarmonicsArray::new(l_max);
    let mut gradients = [(); 3].map(|()| SphericalHarmonicsArray::new(l_max));
    SphericalHarmonics::new(l_max).compute(
        Vector3D::from(direction).normalized(),
        &mut values,
        Some(&mut gradients),
    );
    (values, gradients)
}

/// `(l, m)` for all harmonics up to `l_max`.
fn degrees_and_orders(l_max: usize) -> impl Iterator<Item = (usize, isize)> {
    (0..=l_max).flat_map(|l| (-(l as isize)..=l as isize).map(move |m| (l, m)))
}

/// Directions off the axes and on every axis.
const DIRECTIONS: [[f64; 3]; 7] = [
    [0.73, -1.19, 0.42],
    [-0.31, 0.88, -1.70],
    [1.6, 0.0, 0.0],
    [0.0, -1.6, 0.0],
    [0.0, 0.0, 1.5],
    [0.0, 0.0, -2.3],
    [-0.9, -0.8, 0.7],
];

/// The power spectrum sums over `m`, so it cannot see the order or the sign of a harmonic.
#[test]
fn spherical_harmonics_agree_one_by_one() {
    let l_max = 10;
    let mut ylm = vec![0.0; n_lm(l_max)];
    let mut dylm = vec![[0.0; 3]; n_lm(l_max)];
    let (mut value_difference, mut gradient_difference) = (0.0_f64, 0.0_f64);
    for direction in DIRECTIONS {
        real_spherical_harmonics_and_grad(direction, l_max, &mut ylm, &mut dylm);
        let (values, gradients) = featomic_harmonics(l_max, direction);
        let distance = Vector3D::from(direction).norm();
        for (l, m) in degrees_and_orders(l_max) {
            let k = lm_index(l, m);
            value_difference = value_difference.max((ylm[k] - values[[l as isize, m]]).abs());
            for xyz in 0..3 {
                let expected = gradients[xyz][[l as isize, m]] / distance;
                gradient_difference = gradient_difference.max((dylm[k][xyz] - expected).abs());
            }
        }
    }
    println!("harmonics up to l = {l_max}: {value_difference:.1e}, {gradient_difference:.1e}");
    assert!(value_difference < 1e-13, "{value_difference:e}");
    assert!(gradient_difference < 1e-12, "{gradient_difference:e}");
}

/// Central differences of the values of featomic decide who is right near the z axis.
///
/// For `sin(theta) <= 0.1` featomic 0.6.0 uses a recurrence with a wrong sign
/// (`src/math/spherical_harmonics.rs:291-297`). When this test fails because a later version has
/// repaired it, `power_spectrum_gradient_parity` no longer needs to turn the systems.
#[test]
fn featomic_derivatives_of_harmonics_are_wrong_near_the_z_axis() {
    let l_max = 6;
    let step = 1e-4;
    let mut ylm = vec![0.0; n_lm(l_max)];
    let mut dylm = vec![[0.0; 3]; n_lm(l_max)];
    for (sin, reference_is_right) in [(0.01, false), (0.0999, false), (0.1001, true), (0.3, true)] {
        let direction = [0.6 * sin, 0.8 * sin, f64::sqrt(1.0 - sin * sin)];
        real_spherical_harmonics_and_grad(direction, l_max, &mut ylm, &mut dylm);
        let (_, gradients) = featomic_harmonics(l_max, direction);
        let (mut ours, mut theirs) = (0.0_f64, 0.0_f64);
        for xyz in 0..3 {
            let shifted = |steps: f64| {
                let mut shifted = direction;
                shifted[xyz] += steps * step;
                featomic_harmonics(l_max, shifted).0
            };
            let [far_below, below, above, far_above] = [-2.0, -1.0, 1.0, 2.0].map(shifted);
            for (l, m) in degrees_and_orders(l_max) {
                let at = [l as isize, m];
                // The error of this formula is of the order step^4 and u / step.
                let difference = (8.0 * (above[at] - below[at]) - (far_above[at] - far_below[at]))
                    / (12.0 * step);
                ours = ours.max((dylm[lm_index(l, m)][xyz] - difference).abs());
                theirs = theirs.max((gradients[xyz][at] - difference).abs());
            }
        }
        println!("sin(theta) = {sin}: rgdesc {ours:.1e}, featomic {theirs:.1e}");
        assert!(ours < 1e-9, "sin(theta) = {sin}: {ours:e}");
        if reference_is_right {
            assert!(theirs < 1e-9, "sin(theta) = {sin}: {theirs:e}");
        } else {
            assert!(theirs > 1e-4, "sin(theta) = {sin}: {theirs:e}");
        }
    }
}

#[test]
fn switching_functions_agree() {
    for (radius, width) in [(4.0, 0.5), (5.5, 1.0), (3.0, 3.0)] {
        let theirs = Cutoff {
            radius,
            smoothing: Smoothing::ShiftedCosine { width },
        };
        let ours = CutoffSmoothing::ShiftedCosine { width };
        let start = radius - width;
        let inside = (0..=400).map(|i| 1.1 * radius * f64::from(i) / 400.0);
        let edges = [start, start + 1e-12, radius - 1e-12, radius];
        for r in inside.chain(edges) {
            let (value, derivative) = ours.eval_and_deriv(r, radius);
            assert!((value - theirs.smoothing(r)).abs() < 1e-14, "r = {r}");
            assert!(
                (derivative - theirs.smoothing_gradient(r)).abs() < 1e-13 / width,
                "r = {r}"
            );
        }
    }
}

/// Relative error of featomic's switching derivative at atom 1, `4.299e-7`, rounded
/// up to two digits in the manner of `FEATOMIC_ERRORS`. The gap down to the measured
/// error is about `6.3e-11`, and one ulp of `f64::sin` at that magnitude is a
/// relative `1.6e-16`, so the rounding leaves room for one ulp
/// (`src/calculators/soap/cutoff.rs:74-75`).
const FEATOMIC_SWITCHING_RELATIVE_ERROR: f64 = 4.3e-7;

/// Distances and the derivative `-PI / (2 width) sin(PI (r - cutoff + width) / width)` of
/// `ShiftedCosine` for cutoff 4.0 and width 0.5, computed with 50 digits from the exact binary64
/// distances and rounded to binary64. The second row is the distance of atom 1 in
/// `atoms_at_the_cutoff`.
const SWITCHING_DERIVATIVES: [(f64, f64); 5] = [
    (3.999999999999, -1.9740963629336182e-11),
    (3.9999999999, -1.9739210435408176e-9),
    (3.99999999, -1.9739208682214235e-7),
    (3.999999, -1.9739208804807946e-5),
    (3.8, -2.987832164741557),
];

/// Whether a derivative of the switching function is within the rounding errors of the exact one:
/// those of `PI`, of the sine and of the product.
fn switching_derivative_is_exact(derivative: f64, expected: f64) -> bool {
    (derivative - expected).abs() <= 4.0 * f64::EPSILON * expected.abs()
}

/// Near the cutoff the derivative is small, and an absolute tolerance hides a large relative
/// error.
#[test]
fn switching_derivatives_near_the_cutoff_are_exact() {
    let (cutoff, width) = (4.0, 0.5);
    let ours = CutoffSmoothing::ShiftedCosine { width };
    for (r, expected) in SWITCHING_DERIVATIVES {
        let (_, derivative) = ours.eval_and_deriv(r, cutoff);
        let (_, again, _) = ours.eval_deriv_and_second(r, cutoff);
        for derivative in [derivative, again] {
            assert!(
                switching_derivative_is_exact(derivative, expected),
                "r = {r}: {derivative:e} instead of {expected:e}"
            );
        }
    }
}

/// Largest differences of the expansion coefficients of a pair and of their derivatives, relative
/// to the largest number of the same distance and direction.
///
/// `c_nlm = f(r) I_nl(r) Y_lm` holds in both libraries. The densities differ by a constant:
/// rgdesc normalizes the Gaussian, featomic its square.
fn pair_differences((max_radial, max_angular, cutoff, sigma): Setting) -> [f64; 2] {
    let width = 0.5;
    let weight = 0.7;
    let basis =
        RadialBasis::new(RadialBasisKind::Gto, max_radial, max_angular, cutoff, sigma).unwrap();
    let smoothing = CutoffSmoothing::ShiftedCosine { width };
    let parameters = SphericalExpansionParameters {
        cutoff: Cutoff {
            radius: cutoff,
            smoothing: Smoothing::ShiftedCosine { width },
        },
        density: Density {
            kind: DensityKind::Gaussian { width: sigma },
            scaling: None,
            center_atom_weight: weight,
        },
        basis: SphericalExpansionBasis::TensorProduct(TensorProductBasis {
            max_angular,
            radial: SoapRadialBasis::Gto {
                max_radial: max_radial - 1,
                radius: None,
            },
            spline_accuracy: None,
        }),
    };
    let mut calculator = Calculator::from(
        Box::new(SphericalExpansion::new(parameters).unwrap()) as Box<dyn CalculatorBase>
    );
    let density = (2.0 * PI * sigma * sigma).powf(-1.5) / (PI * sigma * sigma).powf(-0.75);

    let n_l = max_angular + 1;
    let mut g = vec![0.0; max_radial * n_l];
    let mut dg = vec![0.0; max_radial * n_l];
    let mut at_center = vec![0.0; max_radial];
    let mut ylm = vec![0.0; n_lm(max_angular)];
    let mut dylm = vec![[0.0; 3]; n_lm(max_angular)];
    basis.eval_center_contribution(&mut at_center);

    let mut worst = [0.0_f64; 2];
    let last = cutoff - 0.1 * width;
    for direction in DIRECTIONS {
        for step in 1..=12 {
            let distance = last * f64::from(step) / 12.0;
            let norm = Vector3D::from(direction).norm();
            let vector = direction.map(|x| x * distance / norm);
            let mut dimer = SimpleSystem::new(UnitCell::infinite());
            dimer.add_atom(1, Vector3D::zero());
            dimer.add_atom(2, Vector3D::from(vector));
            let options = CalculationOptions {
                gradients: &["positions"],
                ..CalculationOptions::default()
            };
            let map = calculator
                .compute(&mut [Box::new(dimer) as Box<dyn System>], options)
                .unwrap();

            basis.eval_and_deriv(distance, &mut g, &mut dg);
            real_spherical_harmonics_and_grad(vector, max_angular, &mut ylm, &mut dylm);
            let (f, df) = smoothing.eval_and_deriv(distance, cutoff);

            // Pairs of numbers, ours first.
            let (mut values, mut slopes) = (Vec::new(), Vec::new());
            for (key, block) in &map {
                let (l, center, neighbor) = (key[0].usize(), key[2].i32(), key[3].i32());
                if center != 1 {
                    continue;
                }
                let coefficients = block.values().to_array();
                let gradient = block.gradient("positions").unwrap();
                let samples = gradient.samples();
                let derivatives = gradient.values().to_array();
                for n in 0..max_radial {
                    for mu in 0..=2 * l {
                        let lm = lm_index(l, mu as isize - l as isize);
                        let (radial, slope) = (g[n * n_l + l], dg[n * n_l + l]);
                        let ours = match (neighbor, l) {
                            (1, 0) => weight * at_center[n] * ylm[0],
                            (1, _) => 0.0,
                            _ => f * radial * ylm[lm],
                        };
                        values.push((ours, density * coefficients[[0, mu, n]]));

                        for (row, &[_, _, atom]) in samples.iter_fixed_size().enumerate() {
                            // The derivatives with respect to the neighbour.
                            if neighbor == 1 || atom.usize() == 0 {
                                continue;
                            }
                            for xyz in 0..3 {
                                let ours =
                                    (df * radial + f * slope) * (vector[xyz] / distance) * ylm[lm]
                                        + f * radial * dylm[lm][xyz];
                                slopes.push((ours, density * derivatives[[row, xyz, mu, n]]));
                            }
                        }
                    }
                }
            }
            assert_eq!(values.len(), 2 * max_radial * n_lm(max_angular));
            assert_eq!(slopes.len(), 3 * max_radial * n_lm(max_angular));
            let relative = |numbers: &[(f64, f64)]| {
                let scale = numbers.iter().fold(0.0_f64, |s, x| s.max(x.1.abs()));
                let largest = numbers
                    .iter()
                    .fold(0.0_f64, |d, x| d.max((x.0 - x.1).abs()));
                largest / scale
            };
            worst[0] = worst[0].max(relative(&values));
            worst[1] = worst[1].max(relative(&slopes));
        }
    }
    worst
}

#[test]
fn expansion_coefficients_of_a_pair_agree() {
    let mut failed = Vec::new();
    for setting in [(6, 4, 4.0, 0.3), (8, 6, 5.0, 0.2), (3, 8, 3.5, 0.6)] {
        let [values, slopes] = pair_differences(setting);
        println!("pair with {setting:?}: {values:.1e}, {slopes:.1e}");
        let [value_limit, slope_limit] = tolerances(setting);
        if values >= value_limit || slopes >= slope_limit {
            failed.push(setting);
        }
    }
    assert!(failed.is_empty(), "above the tolerance: {failed:?}");
}
