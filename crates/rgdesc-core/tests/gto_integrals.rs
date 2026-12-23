//! The radial integrals of the GTO basis against `gto_integrals.txt`, which `gto_integrals.py`
//! computes with 50 digits.

use rgdesc_core::{RadialBasis, RadialBasisKind};

#[test]
fn gto_integrals_agree_with_a_calculation_with_50_digits() {
    let table = include_str!("gto_integrals.txt");
    let rows = table.lines().filter(|line| !line.starts_with('#'));
    assert_eq!(rows.clone().count(), 30);

    let mut failed = Vec::new();
    for line in rows {
        let row: Vec<f64> = line
            .split_whitespace()
            .map(|x| x.parse().unwrap())
            .collect();
        let (integers, numbers) = row.split_at(4);
        let [max_radial, max_angular, n, l] = [0, 1, 2, 3].map(|i| integers[i] as usize);
        let [cutoff, width, condition, r, ref expected @ ..] = *numbers else {
            panic!("{line}");
        };
        let basis =
            RadialBasis::new(RadialBasisKind::Gto, max_radial, max_angular, cutoff, width).unwrap();

        // All numbers of one kind at this distance, the index of (n, l) and what it should be.
        let k = n * (max_angular + 1) + l;
        let zeros = vec![0.0; max_radial * (max_angular + 1)];
        let results = match *expected {
            [value] => {
                let mut center = vec![0.0; max_radial];
                basis.eval_center_contribution(&mut center);
                vec![("center", center, n, value)]
            }
            [value, first, second] => {
                let (mut g, mut dg) = (zeros.clone(), zeros.clone());
                basis.eval_and_deriv(r, &mut g, &mut dg);
                let (mut g2, mut dg2, mut d2g) = (zeros.clone(), zeros.clone(), zeros);
                basis.eval_deriv_and_second(r, &mut g2, &mut dg2, &mut d2g);
                vec![
                    ("I", g, k, value),
                    ("I'", dg, k, first),
                    ("I with I''", g2, k, value),
                    ("I' with I''", dg2, k, first),
                    ("I''", d2g, k, second),
                ]
            }
            _ => panic!("{line}"),
        };

        // S^(-1/2) multiplies the relative rounding errors of the overlap matrix S by its
        // condition number.
        let tolerance = f64::EPSILON * condition;
        for (what, numbers, k, expected) in results {
            let largest = numbers.iter().fold(0.0_f64, |m, x| m.max(x.abs()));
            let error = (numbers[k] - expected).abs() / largest;
            if error >= tolerance {
                failed.push(format!(
                    "{what} for N={max_radial} n={n} l={l} r={r}: {error:.1e}, {tolerance:.1e} allowed"
                ));
            }
        }
    }
    assert!(failed.is_empty(), "{failed:#?}");
}
