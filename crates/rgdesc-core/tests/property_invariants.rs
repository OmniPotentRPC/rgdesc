#![allow(clippy::disallowed_methods)]

use rgdesc_core::{
    AceConfig, AceDescriptor, Aggregation, AutoScaleParams, CellSpec, CutoffSmoothing, Descriptor,
    Normalization, RadialBasisKind, SoapConfig, SoapDescriptor, SteinhardtConfig,
    SteinhardtDescriptor, SystemView, leader_cluster,
};

#[test]
fn jvp_vjp_adjoint_identity_for_soap_ace_steinhardt() {
    let pos = [
        [0.0, 0.0, 0.0],
        [1.15, 0.12, -0.05],
        [-0.95, 0.78, 0.33],
        [0.42, -1.04, 0.89],
    ];
    let species = [6u32, 7, 1, 1];
    let sys = SystemView::new(&pos, Some(&species), CellSpec::Free, None).unwrap();

    let v = vec![
        0.13, -0.27, 0.41, -0.09, 0.22, -0.31, 0.07, 0.19, -0.11, -0.23, 0.05, 0.17,
    ];

    let descriptors: Vec<Box<dyn Descriptor>> = vec![
        Box::new(
            SoapDescriptor::new(SoapConfig {
                cutoff: 4.0,
                max_radial: 4,
                max_angular: 3,
                species_vocab: vec![1, 6, 7],
                aggregation: Aggregation::SystemMean,
                normalization: Normalization::ContractiveL2,
                ..Default::default()
            })
            .unwrap(),
        ),
        Box::new(
            AceDescriptor::new(AceConfig {
                cutoff: 4.0,
                max_radial: 3,
                max_angular: 3,
                radial_basis: RadialBasisKind::Chebyshev,
                species_vocab: vec![1, 6, 7],
                aggregation: Aggregation::SystemMean,
                ..Default::default()
            })
            .unwrap(),
        ),
        Box::new(
            SteinhardtDescriptor::new(SteinhardtConfig {
                cutoff: 3.0,
                smoothing: CutoffSmoothing::ShiftedCosine { width: 0.5 },
                l_values: vec![4, 6],
                averaged_qbar: true,
                aggregation: Aggregation::SystemMean,
                ..Default::default()
            })
            .unwrap(),
        ),
    ];

    for desc in descriptors {
        let d = desc.dim_for_system(&sys).unwrap();
        let u: Vec<f64> = (0..d).map(|i| ((i as f64) * 0.37).sin()).collect();
        let mut jv = vec![0.0; d];
        let mut jtu = vec![0.0; v.len()];
        desc.jvp(&sys, &v, &mut jv).unwrap();
        desc.vjp(&sys, &u, &mut jtu).unwrap();

        let lhs: f64 = jv.iter().zip(u.iter()).map(|(a, b)| a * b).sum();
        let rhs: f64 = v.iter().zip(jtu.iter()).map(|(a, b)| a * b).sum();
        assert!(
            (lhs - rhs).abs() < 1e-11 * (1.0 + lhs.abs()),
            "adjoint mismatch for {}: <Jv, u>={lhs}, <v, J^T u>={rhs}",
            desc.schema().family
        );
    }
}

#[test]
fn soap_auto_scale_is_homothetic_scale_invariant() {
    let pos1 = [
        [0.0, 0.0, 0.0],
        [1.0, 0.1, 0.0],
        [-0.3, 0.95, 0.2],
        [0.2, -0.4, 1.05],
    ];
    let scale = 2.5;
    let pos2: Vec<[f64; 3]> = pos1
        .iter()
        .map(|p| [p[0] * scale, p[1] * scale, p[2] * scale])
        .collect();

    let soap = SoapDescriptor::new(SoapConfig {
        cutoff: 3.0,
        max_radial: 4,
        max_angular: 3,
        radial_basis: RadialBasisKind::Chebyshev,
        aggregation: Aggregation::SystemMean,
        normalization: Normalization::L2Unit,
        auto_scale: Some(AutoScaleParams::default()),
        ..Default::default()
    })
    .unwrap();

    let v1 = soap
        .compute(&SystemView::new(&pos1, None, CellSpec::Free, None).unwrap())
        .unwrap();
    let v2 = soap
        .compute(&SystemView::new(&pos2, None, CellSpec::Free, None).unwrap())
        .unwrap();
    for (a, b) in v1.iter().zip(v2.iter()) {
        assert!(
            (a - b).abs() < 1e-11,
            "scale-invariant SOAP differed under 2.5x dilation: {a} vs {b}"
        );
    }
}

#[test]
fn slab_mixed_pbc_and_schema_digest_stability() {
    let pos = [
        [0.2, 0.2, 0.0],
        [9.8, 0.2, 0.5],  // wraps across x-boundary (dx = -0.4)
        [0.2, 0.2, 12.0], // far along open z-axis (must NOT wrap!)
    ];
    let slab = CellSpec::Orthorhombic {
        lengths: [10.0, 10.0, 15.0],
        periodic: [true, true, false],
    };
    let soap = SoapDescriptor::new(SoapConfig {
        cutoff: 3.5,
        max_radial: 3,
        max_angular: 2,
        radial_basis: RadialBasisKind::Gto,
        aggregation: Aggregation::PerAtom,
        ..Default::default()
    })
    .unwrap();

    let sys = SystemView::new(&pos, None, slab, None).unwrap();
    let v = soap.compute(&sys).unwrap();
    let d_atom = soap.atom_dim();
    // Atom 0 and atom 1 see each other across x=0/10 boundary, so they are symmetric;
    // atom 2 is isolated at z=12 (distance 11.5 > 3.5, no z-wrap!).
    let mut diff_01 = 0.0;
    let mut diff_02 = 0.0;
    for f in 0..d_atom {
        diff_01 += (v[f] - v[d_atom + f]).powi(2);
        diff_02 += (v[f] - v[2 * d_atom + f]).powi(2);
    }
    assert!(diff_01.sqrt() < 1e-12, "periodic slab symmetry failed");
    assert!(diff_02.sqrt() > 1e-3, "open z-axis erroneously wrapped!");

    // Schema SHA-256 digest is deterministic and sensitive to species vocabulary order normalization
    let s1 = SoapDescriptor::new(SoapConfig {
        species_vocab: vec![7, 1, 6],
        ..Default::default()
    })
    .unwrap();
    let s2 = SoapDescriptor::new(SoapConfig {
        species_vocab: vec![1, 6, 7],
        ..Default::default()
    })
    .unwrap();
    assert_eq!(s1.schema().digest(), s2.schema().digest());

    // Leader clustering groups identical rows
    let rows =
        ndarray::Array2::from_shape_vec((3, 2), vec![0.0, 0.0, 0.01, -0.01, 5.0, 5.0]).unwrap();
    let cl = leader_cluster(rows.view(), 0.2).unwrap();
    assert_eq!(cl.centers.len(), 2);
    assert_eq!(cl.assignments, vec![0, 0, 1]);
}
