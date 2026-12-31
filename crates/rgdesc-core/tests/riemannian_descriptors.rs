//! End-to-end integration tests coupling real atomistic descriptors (SOAP, ACE,
//! Steinhardt q_l / qbar_l, Morse pair, inverse distance) and exact analytical
//! manifolds (S^2 sphere embedding) with exact isometric-graph Levi-Civita
//! pullback Riemannian geometry (`PullbackMetric`).
//!
//! Verifies:
//! 1. Exact E(3) invariance (rotations at 15 deg, 45 deg, 90 deg + translations)
//!    of OAS damping, normal chart-fold curvature kappa_N, sectional curvature
//!    K(u, v), Ricci curvature, scalar curvature, mean curvature norm, and SO(3)
//!    equivariance of Levi-Civita Christoffel symbols on HCN and Wales LJ7 across
//!    SOAP, ACE, Steinhardt (q_l and Lechner-Dellago qbar_l), Morse, and inverse
//!    distance descriptors.
//! 2. Third-order O(||v||^3) chart-retraction accuracy of `geodesic_retraction`
//!    compared with O(||v||^2) first-order Euler steps on a real SOAP chart.
//! 3. Exact `PullbackMetric::riemannian_hvp` self-adjointness, covariant-derivative
//!    identity, and coordinate-free Koszul Christoffel agreement on SOAP and ACE.
//! 4. Analytical sphere embedding S^2(R) subset R^3 verifying exact Gauss scalar
//!    curvature S = 2 / R^2, Ricci ric = 1 / R^2, sectional curvature K = 1 / R^2,
//!    mean curvature norm ||H|| = 2 / R, exact finite-lambda Brioschi curvature,
//!    and E(3) invariance / Gauss trace identity on weighted SOAP and Morse charts.
//! 5. Parameter-free `curvature_adaptive_geodesic_retraction` step bounding and
//!    `riemannian_newton_cg` superlinear/quadratic Newton convergence + iter-0 and
//!    iter-1 negative-curvature detection on real descriptor charts.

#![allow(clippy::disallowed_methods)]

use ndarray::{Array1, Array2, ArrayViewMut2};
use rgdesc_core::ace::{AceConfig, AceDescriptor};
use rgdesc_core::analysis::{GramPrecision, PullbackConstraints};
use rgdesc_core::error::DescError;
use rgdesc_core::geometry::PullbackMetric;
use rgdesc_core::order::{SteinhardtConfig, SteinhardtDescriptor};
use rgdesc_core::pair::{
    InverseDistanceConfig, InverseDistanceDescriptor, MorsePairConfig, MorsePairDescriptor,
};
use rgdesc_core::schema::{Aggregation, DescriptorSchema, Normalization};
use rgdesc_core::soap::{SoapConfig, SoapDescriptor};
use rgdesc_core::spherical::{CutoffSmoothing, RadialBasisKind};
use rgdesc_core::system::{CellSpec, SystemView};
use rgdesc_core::traits::Descriptor;
use std::f64::consts::PI;

fn axis_angle_rotation(axis: [f64; 3], angle_rad: f64) -> [[f64; 3]; 3] {
    let n = (axis[0] * axis[0] + axis[1] * axis[1] + axis[2] * axis[2]).sqrt();
    let (kx, ky, kz) = (axis[0] / n, axis[1] / n, axis[2] / n);
    let (s, c) = angle_rad.sin_cos();
    let omc = 1.0 - c;
    [
        [
            c + kx * kx * omc,
            kx * ky * omc - kz * s,
            kx * kz * omc + ky * s,
        ],
        [
            ky * kx * omc + kz * s,
            c + ky * ky * omc,
            ky * kz * omc - kx * s,
        ],
        [
            kz * kx * omc - ky * s,
            kz * ky * omc + kx * s,
            c + kz * kz * omc,
        ],
    ]
}

fn rotate_vec3(r: &[[f64; 3]; 3], v: [f64; 3]) -> [f64; 3] {
    [
        r[0][0] * v[0] + r[0][1] * v[1] + r[0][2] * v[2],
        r[1][0] * v[0] + r[1][1] * v[1] + r[1][2] * v[2],
        r[2][0] * v[0] + r[2][1] * v[1] + r[2][2] * v[2],
    ]
}

fn rotate_flat(r: &[[f64; 3]; 3], flat: &[f64]) -> Vec<f64> {
    let mut out = vec![0.0; flat.len()];
    for (dst, src) in out
        .as_chunks_mut::<3>()
        .0
        .iter_mut()
        .zip(flat.as_chunks::<3>().0.iter())
    {
        *dst = rotate_vec3(r, *src);
    }
    out
}

fn shift_positions(pos: &[[f64; 3]], dir: &[f64], step: f64) -> Vec<[f64; 3]> {
    pos.iter()
        .zip(dir.as_chunks::<3>().0.iter())
        .map(|(p, d)| [p[0] + step * d[0], p[1] + step * d[1], p[2] + step * d[2]])
        .collect()
}

fn lj7_d5h() -> Vec<[f64; 3]> {
    let r_eq = 1.122_462_048_309_373;
    let ring_r = 0.851_064 * r_eq;
    let apex_z = 0.525_731 * r_eq;
    let mut pos = Vec::with_capacity(7);
    pos.push([0.0, 0.0, apex_z]);
    pos.push([0.0, 0.0, -apex_z]);
    for k in 0..5 {
        let theta = 2.0 * PI * (k as f64) / 5.0;
        pos.push([ring_r * theta.cos(), ring_r * theta.sin(), 0.0]);
    }
    // Slight symmetry-breaking perturbation so the cluster is generic.
    pos[0][0] += 0.07;
    pos[2][2] += 0.05;
    pos[4][1] -= 0.04;
    pos
}

fn check_e3_invariance_of_curvatures(desc: &dyn Descriptor, pos: &[[f64; 3]], species: &[u32]) {
    assert!(
        desc.supports_second_order(),
        "{} must support exact second-order derivatives",
        desc.schema().family
    );
    let n_dof = 3 * pos.len();
    let sys = SystemView::new(pos, Some(species), CellSpec::Free, None).unwrap();
    let d = desc.dim_for_system(&sys).unwrap();
    let weights = Array1::ones(d);
    let constraints = PullbackConstraints {
        frozen_coordinates: vec![false; n_dof],
        rigid_group_labels: Vec::new(),
        remove_translation: true,
    };

    let metric0 =
        PullbackMetric::from_descriptor(desc, &sys, weights.view(), &constraints, 0.0).unwrap();

    // Two linearly independent tangent directions.
    let u0: Vec<f64> = (0..n_dof)
        .map(|k| ((k as f64) * 0.73 + 0.2).sin() * 0.1)
        .collect();
    let v0: Vec<f64> = (0..n_dof)
        .map(|k| ((k as f64) * 1.19 - 0.4).cos() * 0.1)
        .collect();

    let nc0 = metric0.normal_curvature(desc, &sys, &u0).unwrap();
    let sc0 = metric0.sectional_curvature(desc, &sys, &u0, &v0).unwrap();
    let ric0 = metric0.ricci_curvature(desc, &sys, &u0).unwrap();
    let scal0 = metric0.scalar_curvature(desc, &sys).unwrap();
    let g0 = metric0
        .levi_civita_christoffel(desc, &sys, &u0, &v0)
        .unwrap();

    // Verify exact Gauss trace identity sum_a Ric(e_a, e_a) == S(x) on small systems.
    if metric0.free_dim() <= 8 {
        let basis0 = metric0.metric_orthonormal_basis().unwrap();
        let mut ric_trace = 0.0_f64;
        for e_a in &basis0 {
            let r_a = metric0.ricci_curvature(desc, &sys, e_a).unwrap();
            ric_trace += r_a.ricci_uu;
        }
        assert!(
            (ric_trace - scal0.scalar_curvature).abs()
                < 1e-11 * (1.0 + scal0.scalar_curvature.abs() + scal0.frobenius_ii_sq),
            "{} Ricci trace != scalar curvature: trace={ric_trace}, S={}",
            desc.schema().family,
            scal0.scalar_curvature
        );
    }

    for &deg in &[15.0_f64, 45.0, 90.0] {
        let r = axis_angle_rotation([0.37, -0.81, 0.45], deg.to_radians());
        let shift = [1.7, -2.3, 0.9];
        let pos_rot: Vec<[f64; 3]> = pos
            .iter()
            .map(|&p| {
                let rp = rotate_vec3(&r, p);
                [rp[0] + shift[0], rp[1] + shift[1], rp[2] + shift[2]]
            })
            .collect();
        let u_rot = rotate_flat(&r, &u0);
        let v_rot = rotate_flat(&r, &v0);
        let sys_rot = SystemView::new(&pos_rot, Some(species), CellSpec::Free, None).unwrap();

        let metric_rot =
            PullbackMetric::from_descriptor(desc, &sys_rot, weights.view(), &constraints, 0.0)
                .unwrap();

        let damp_rel = (metric_rot.eff_damping() - metric0.eff_damping()).abs()
            / metric0.eff_damping().abs().max(1.0);
        assert!(
            damp_rel < 1e-11,
            "{} OAS damping not E(3)-invariant at {deg} deg: {} vs {}",
            desc.schema().family,
            metric_rot.eff_damping(),
            metric0.eff_damping()
        );

        let nc_rot = metric_rot.normal_curvature(desc, &sys_rot, &u_rot).unwrap();
        let nc_rel =
            (nc_rot.kappa_normal - nc0.kappa_normal).abs() / nc0.kappa_normal.abs().max(1.0);
        assert!(
            nc_rel < 1e-10,
            "{} kappa_normal not E(3)-invariant at {deg} deg: {} vs {}",
            desc.schema().family,
            nc_rot.kappa_normal,
            nc0.kappa_normal
        );

        let sc_rot = metric_rot
            .sectional_curvature(desc, &sys_rot, &u_rot, &v_rot)
            .unwrap();
        let sc_rel = (sc_rot.sectional_curvature - sc0.sectional_curvature).abs()
            / sc0.sectional_curvature.abs().max(1.0);
        assert!(
            sc_rel < 1e-9,
            "{} sectional curvature K(u,v) not E(3)-invariant at {deg} deg: {} vs {}",
            desc.schema().family,
            sc_rot.sectional_curvature,
            sc0.sectional_curvature
        );

        let ric_rot = metric_rot.ricci_curvature(desc, &sys_rot, &u_rot).unwrap();
        let ric_rel = (ric_rot.normalized_ricci - ric0.normalized_ricci).abs()
            / ric0.normalized_ricci.abs().max(1.0);
        assert!(
            ric_rel < 1e-9,
            "{} normalized Ricci curvature not E(3)-invariant at {deg} deg: {} vs {}",
            desc.schema().family,
            ric_rot.normalized_ricci,
            ric0.normalized_ricci
        );

        let scal_rot = metric_rot.scalar_curvature(desc, &sys_rot).unwrap();
        let scal_rel = (scal_rot.scalar_curvature - scal0.scalar_curvature).abs()
            / scal0.scalar_curvature.abs().max(1.0);
        assert!(
            scal_rel < 1e-9,
            "{} scalar curvature S(x) not E(3)-invariant at {deg} deg: {} vs {}",
            desc.schema().family,
            scal_rot.scalar_curvature,
            scal0.scalar_curvature
        );
        let hnorm_rel = (scal_rot.mean_curvature_norm - scal0.mean_curvature_norm).abs()
            / scal0.mean_curvature_norm.abs().max(1.0);
        assert!(
            hnorm_rel < 1e-9,
            "{} mean curvature norm ||H|| not E(3)-invariant at {deg} deg: {} vs {}",
            desc.schema().family,
            scal_rot.mean_curvature_norm,
            scal0.mean_curvature_norm
        );

        // Christoffel equivariance: Gamma(Rx)[Ru, Rv] == R Gamma(x)[u, v].
        let g_rot = metric_rot
            .levi_civita_christoffel(desc, &sys_rot, &u_rot, &v_rot)
            .unwrap();
        let g0_rotated = rotate_flat(&r, &g0);
        let mut max_g_err = 0.0_f64;
        let mut max_g_scale = 1.0_f64;
        for (&gr, &g0r) in g_rot.iter().zip(g0_rotated.iter()) {
            max_g_err = max_g_err.max((gr - g0r).abs());
            max_g_scale = max_g_scale.max(g0r.abs());
        }
        assert!(
            max_g_err / max_g_scale < 1e-10,
            "{} Christoffel not SO(3)-equivariant at {deg} deg: rel_err={}",
            desc.schema().family,
            max_g_err / max_g_scale
        );
    }
}

#[test]
fn real_descriptors_satisfy_e3_invariance_of_levi_civita_curvatures_on_hcn_and_lj7() {
    // Bent HCN geometry.
    let hcn_pos = [[0.0, 0.0, 0.0], [1.15, 0.12, -0.05], [-0.45, 1.02, 0.18]];
    let hcn_sp = [6u32, 7, 1];

    let soap_hcn = SoapDescriptor::new(SoapConfig {
        cutoff: 4.0,
        smoothing: CutoffSmoothing::PolynomialC2 { width: 0.6 },
        gaussian_width: 0.35,
        max_radial: 3,
        max_angular: 3,
        radial_basis: RadialBasisKind::Gto,
        species_vocab: vec![1, 6, 7],
        aggregation: Aggregation::PerAtom,
        normalization: Normalization::ContractiveL2,
        ..Default::default()
    })
    .unwrap();

    let ace_hcn = AceDescriptor::new(AceConfig {
        cutoff: 4.0,
        smoothing: CutoffSmoothing::PolynomialC2 { width: 0.6 },
        gaussian_width: 0.35,
        max_radial: 3,
        max_angular: 3,
        radial_basis: RadialBasisKind::Gto,
        species_vocab: vec![1, 6, 7],
        aggregation: Aggregation::PerAtom,
        normalization: Normalization::ContractiveL2,
    })
    .unwrap();

    let steinhardt_ql_hcn = SteinhardtDescriptor::new(SteinhardtConfig {
        cutoff: 2.5,
        smoothing: CutoffSmoothing::PolynomialC2 { width: 0.8 },
        l_values: vec![4, 6],
        averaged_qbar: false,
        aggregation: Aggregation::PerAtom,
        normalization: Normalization::ContractiveL2,
        ..Default::default()
    })
    .unwrap();

    let steinhardt_qbar_hcn = SteinhardtDescriptor::new(SteinhardtConfig {
        cutoff: 2.5,
        smoothing: CutoffSmoothing::PolynomialC2 { width: 0.8 },
        l_values: vec![4, 6],
        averaged_qbar: true,
        aggregation: Aggregation::PerAtom,
        normalization: Normalization::ContractiveL2,
        ..Default::default()
    })
    .unwrap();

    let morse = MorsePairDescriptor::new(MorsePairConfig::default()).unwrap();
    let invdist = InverseDistanceDescriptor::new(InverseDistanceConfig::default());

    check_e3_invariance_of_curvatures(&soap_hcn, &hcn_pos, &hcn_sp);
    check_e3_invariance_of_curvatures(&ace_hcn, &hcn_pos, &hcn_sp);
    check_e3_invariance_of_curvatures(&steinhardt_ql_hcn, &hcn_pos, &hcn_sp);
    check_e3_invariance_of_curvatures(&steinhardt_qbar_hcn, &hcn_pos, &hcn_sp);
    check_e3_invariance_of_curvatures(&morse, &hcn_pos, &hcn_sp);
    check_e3_invariance_of_curvatures(&invdist, &hcn_pos, &hcn_sp);

    // Wales LJ7 cluster: verify E(3) invariance on SOAP, ACE, and Steinhardt (q_l and qbar_l).
    let lj7_pos = lj7_d5h();
    let lj7_sp = [18u32; 7];
    let soap_lj7 = SoapDescriptor::new(SoapConfig {
        cutoff: 3.5,
        smoothing: CutoffSmoothing::ShiftedCosine { width: 0.5 },
        gaussian_width: 0.35,
        max_radial: 3,
        max_angular: 3,
        radial_basis: RadialBasisKind::Gto,
        species_vocab: vec![18],
        aggregation: Aggregation::PerAtom,
        normalization: Normalization::None,
        ..Default::default()
    })
    .unwrap();
    let ace_lj7 = AceDescriptor::new(AceConfig {
        cutoff: 3.5,
        smoothing: CutoffSmoothing::ShiftedCosine { width: 0.5 },
        gaussian_width: 0.35,
        max_radial: 3,
        max_angular: 3,
        radial_basis: RadialBasisKind::Gto,
        species_vocab: vec![18],
        aggregation: Aggregation::PerAtom,
        normalization: Normalization::None,
    })
    .unwrap();
    let steinhardt_ql_lj7 = SteinhardtDescriptor::new(SteinhardtConfig {
        cutoff: 2.5,
        smoothing: CutoffSmoothing::ShiftedCosine { width: 0.8 },
        l_values: vec![4, 6],
        averaged_qbar: false,
        aggregation: Aggregation::PerAtom,
        normalization: Normalization::None,
        ..Default::default()
    })
    .unwrap();
    let steinhardt_qbar_lj7 = SteinhardtDescriptor::new(SteinhardtConfig {
        cutoff: 2.5,
        smoothing: CutoffSmoothing::ShiftedCosine { width: 0.8 },
        l_values: vec![4, 6],
        averaged_qbar: true,
        aggregation: Aggregation::PerAtom,
        normalization: Normalization::None,
        ..Default::default()
    })
    .unwrap();

    check_e3_invariance_of_curvatures(&soap_lj7, &lj7_pos, &lj7_sp);
    check_e3_invariance_of_curvatures(&ace_lj7, &lj7_pos, &lj7_sp);
    check_e3_invariance_of_curvatures(&steinhardt_ql_lj7, &lj7_pos, &lj7_sp);
    check_e3_invariance_of_curvatures(&steinhardt_qbar_lj7, &lj7_pos, &lj7_sp);
}

#[test]
fn geodesic_retraction_is_third_order_accurate_on_soap_chart() {
    // Verify that R_x^{(2)}(t v) = x + t v - 0.5 t^2 Gamma(x)[v, v] eliminates the
    // O(t^2) tangential chart-acceleration error along the isometric graph immersion:
    //   J_tilde^T (Phi_tilde(x + dx(t)) - Phi_tilde(x) - t J_tilde v) = O(t^3)
    // whereas first-order Euler (x + t v) has O(t^2) tangential error.
    // Six atoms: on three atoms the free-cell distance cap is P=3 and OAS
    // returns rho = 1, so the chart is flat and both errors vanish.
    let pos = [
        [0.0, 0.0, 0.0],
        [1.22, 0.15, -0.08],
        [-0.38, 1.09, 0.24],
        [0.42, -0.71, 1.18],
        [1.55, 1.02, 0.66],
        [-0.92, -0.48, 0.77],
    ];
    let sp = [6u32, 7, 1, 6, 7, 1];
    let sys = SystemView::new(&pos, Some(&sp), CellSpec::Free, None).unwrap();
    let desc = SoapDescriptor::new(SoapConfig {
        cutoff: 4.0,
        smoothing: CutoffSmoothing::PolynomialC2 { width: 0.6 },
        gaussian_width: 0.4,
        max_radial: 3,
        max_angular: 2,
        radial_basis: RadialBasisKind::Gto,
        species_vocab: vec![1, 6, 7],
        aggregation: Aggregation::SystemMean,
        normalization: Normalization::None,
        ..Default::default()
    })
    .unwrap();

    let d = desc.dim_for_system(&sys).unwrap();
    let weights = Array1::ones(d);
    let n_dof = 3 * pos.len();
    let constraints = PullbackConstraints {
        frozen_coordinates: vec![false; n_dof],
        rigid_group_labels: Vec::new(),
        remove_translation: true,
    };
    let metric =
        PullbackMetric::from_descriptor(&desc, &sys, weights.view(), &constraints, 0.0).unwrap();
    let p0 = Array1::from_vec(metric.values().unwrap().to_vec());
    let j0 = metric.jacobian();
    let lam = metric.eff_damping();

    let v_raw: Vec<f64> = (0..n_dof)
        .map(|k| ((k as f64) * 0.71 + 0.15).sin() * 0.2)
        .collect();
    let v_h = metric.project_horizontal(&v_raw).unwrap();
    let v_h_arr = Array1::from_vec(v_h.clone());
    let jv = j0.dot(&v_h_arr);

    let tangential_err = |step: &[f64], t: f64| -> f64 {
        let p_new_pos = shift_positions(&pos, step, 1.0);
        let s_new = SystemView::new(&p_new_pos, Some(&sp), CellSpec::Free, None).unwrap();
        let p_new = desc.compute(&s_new).unwrap();
        let dp: Array1<f64> = Array1::from_vec(p_new) - &p0 - &(&jv * t);
        let dx: Array1<f64> = Array1::from_vec(step.to_vec()) - &(&v_h_arr * t);
        // Tangential residual J_tilde^T (Phi_tilde(x+step) - Phi_tilde(x) - t J_tilde v).
        let dp_w: Array1<f64> = dp
            .iter()
            .zip(metric.weights().iter())
            .map(|(&d_val, &w_val)| d_val * w_val)
            .collect();
        let proj = j0.t().dot(&dp_w) + &dx * lam;
        let proj_h = metric.project_horizontal(proj.as_slice().unwrap()).unwrap();
        proj_h.iter().map(|x| x * x).sum::<f64>().sqrt()
    };

    let t1 = 2e-2_f64;
    let t2 = 1e-2_f64;
    let v1: Vec<f64> = v_h.iter().map(|&x| t1 * x).collect();
    let v2: Vec<f64> = v_h.iter().map(|&x| t2 * x).collect();

    let e_euler_1 = tangential_err(&v1, t1);
    let e_euler_2 = tangential_err(&v2, t2);
    let r1 = metric.geodesic_retraction(&desc, &sys, &v1).unwrap();
    let r2 = metric.geodesic_retraction(&desc, &sys, &v2).unwrap();
    let e_geo_1 = tangential_err(&r1.displacement, t1);
    let e_geo_2 = tangential_err(&r2.displacement, t2);

    // Euler halves by ~4x (O(t^2)); geodesic retraction halves by ~8x (O(t^3)) and is >10x smaller.
    let ratio_euler = e_euler_1 / e_euler_2;
    let ratio_geo = e_geo_1 / e_geo_2;
    assert!(
        ratio_euler > 3.5 && ratio_euler < 4.5,
        "Expected O(t^2) Euler ratio ~4, got {ratio_euler}"
    );
    assert!(
        ratio_geo > 7.0 && ratio_geo < 9.0,
        "Expected O(t^3) geodesic retraction ratio ~8, got {ratio_geo}"
    );
    assert!(
        e_geo_2 * 10.0 < e_euler_2,
        "Geodesic retraction should reduce tangential drift by >10x at t={t2}: geo={e_geo_2} vs euler={e_euler_2}"
    );
}

/// Smooth non-quadratic pairwise PES:
/// `E(x) = sum_{i < j} (0.25 * (r_ij^2 - 1.5)^2 + 0.4 * exp(-0.5 * r_ij^2))`.
fn pair_pes_grad(pos: &[[f64; 3]]) -> Vec<f64> {
    let n = pos.len();
    let mut grad = vec![0.0_f64; 3 * n];
    for i in 0..n {
        for j in (i + 1)..n {
            let d = [
                pos[j][0] - pos[i][0],
                pos[j][1] - pos[i][1],
                pos[j][2] - pos[i][2],
            ];
            let s = d[0] * d[0] + d[1] * d[1] + d[2] * d[2];
            let fp = 0.5 * (s - 1.5) - 0.2 * (-0.5 * s).exp();
            let scale = 2.0 * fp;
            for ax in 0..3 {
                let g = scale * d[ax];
                grad[3 * j + ax] += g;
                grad[3 * i + ax] -= g;
            }
        }
    }
    grad
}

fn pair_pes_hvp(pos: &[[f64; 3]], v: &[f64]) -> Vec<f64> {
    let n = pos.len();
    let mut out = vec![0.0_f64; 3 * n];
    for i in 0..n {
        for j in (i + 1)..n {
            let d = [
                pos[j][0] - pos[i][0],
                pos[j][1] - pos[i][1],
                pos[j][2] - pos[i][2],
            ];
            let dv = [
                v[3 * j] - v[3 * i],
                v[3 * j + 1] - v[3 * i + 1],
                v[3 * j + 2] - v[3 * i + 2],
            ];
            let s = d[0] * d[0] + d[1] * d[1] + d[2] * d[2];
            let ex = (-0.5 * s).exp();
            let fp = 0.5 * (s - 1.5) - 0.2 * ex;
            let fpp = 0.5 + 0.1 * ex;
            let d_dot_dv = d[0] * dv[0] + d[1] * dv[1] + d[2] * dv[2];
            for ax in 0..3 {
                let hv = 2.0 * fp * dv[ax] + 4.0 * fpp * d_dot_dv * d[ax];
                out[3 * j + ax] += hv;
                out[3 * i + ax] -= hv;
            }
        }
    }
    out
}

#[test]
fn soap_and_ace_riemannian_hvp_self_adjoint_and_koszul_christoffel() {
    let pos = [[0.0, 0.0, 0.0], [1.18, 0.14, -0.06], [-0.42, 1.05, 0.21]];
    let sp = [6u32, 7, 1];
    let n_dof = 9usize;
    let sys = SystemView::new(&pos, Some(&sp), CellSpec::Free, None).unwrap();
    let constraints = PullbackConstraints {
        frozen_coordinates: vec![false; n_dof],
        rigid_group_labels: Vec::new(),
        remove_translation: true,
    };

    let soap = SoapDescriptor::new(SoapConfig {
        cutoff: 4.0,
        smoothing: CutoffSmoothing::PolynomialC2 { width: 0.6 },
        gaussian_width: 0.35,
        max_radial: 3,
        max_angular: 3,
        radial_basis: RadialBasisKind::Gto,
        species_vocab: vec![1, 6, 7],
        aggregation: Aggregation::PerAtom,
        normalization: Normalization::ContractiveL2,
        ..Default::default()
    })
    .unwrap();

    let ace = AceDescriptor::new(AceConfig {
        cutoff: 4.0,
        smoothing: CutoffSmoothing::PolynomialC2 { width: 0.6 },
        gaussian_width: 0.35,
        max_radial: 3,
        max_angular: 3,
        radial_basis: RadialBasisKind::Gto,
        species_vocab: vec![1, 6, 7],
        aggregation: Aggregation::PerAtom,
        normalization: Normalization::ContractiveL2,
    })
    .unwrap();

    let u_raw = [0.31, -0.22, 0.17, -0.19, 0.27, -0.11, -0.12, -0.05, -0.06];
    let v_raw = [-0.14, 0.29, -0.23, 0.25, -0.16, 0.19, -0.11, -0.13, 0.04];
    let g0 = pair_pes_grad(&pos);

    let descriptors: [(&str, &dyn Descriptor); 2] = [("soap", &soap), ("ace", &ace)];
    for (label, desc) in descriptors {
        let d = desc.dim_for_system(&sys).unwrap();
        let weights = Array1::from_shape_fn(d, |r| 0.7 + 0.15 * ((r % 5) as f64));

        // 1. Exact Riemannian HVP self-adjointness for both fixed damping and OAS (0.0).
        for &lam in &[0.25_f64, 0.0] {
            let metric =
                PullbackMetric::from_descriptor(desc, &sys, weights.view(), &constraints, lam)
                    .unwrap();
            let u_h = metric.project_horizontal(&u_raw).unwrap();
            let v_h = metric.project_horizontal(&v_raw).unwrap();
            let hu = pair_pes_hvp(&pos, &u_h);
            let hv = pair_pes_hvp(&pos, &v_h);

            let r_hu = metric.riemannian_hvp(desc, &sys, &g0, &u_h, &hu).unwrap();
            let r_hv = metric.riemannian_hvp(desc, &sys, &g0, &v_h, &hv).unwrap();
            let lhs = metric.metric_inner(&u_h, &r_hv).unwrap();
            let rhs = metric.metric_inner(&v_h, &r_hu).unwrap();
            let err = (lhs - rhs).abs();
            assert!(
                err < 1e-13 * (1.0 + lhs.abs() + rhs.abs()),
                "{label} (lam={lam}): Riemannian HVP self-adjointness mismatch: lhs={lhs}, rhs={rhs}, err={err:e}"
            );
        }

        // 2. Fixed-lambda covariant derivative check and coordinate-free Koszul Christoffel check.
        let lam = 0.25_f64;
        let metric =
            PullbackMetric::from_descriptor(desc, &sys, weights.view(), &constraints, lam).unwrap();
        let u_h = metric.project_horizontal(&u_raw).unwrap();
        let v_h = metric.project_horizontal(&v_raw).unwrap();
        let hv = pair_pes_hvp(&pos, &v_h);
        let r_hv = metric.riemannian_hvp(desc, &sys, &g0, &v_h, &hv).unwrap();
        let g_r = metric.riemannian_gradient(&g0).unwrap();
        let gamma_v_gr = metric
            .levi_civita_christoffel(desc, &sys, &v_h, &g_r)
            .unwrap();

        let h = 1e-6_f64;
        let metric_at = |dir: &[f64], step: f64| -> (Vec<[f64; 3]>, PullbackMetric) {
            let p_s = shift_positions(&pos, dir, step);
            let s_s = SystemView::new(&p_s, Some(&sp), CellSpec::Free, None).unwrap();
            let m_s =
                PullbackMetric::from_descriptor(desc, &s_s, weights.view(), &constraints, lam)
                    .unwrap();
            (p_s, m_s)
        };

        let (pos_pv, m_pv) = metric_at(&v_h, h);
        let (pos_mv, m_mv) = metric_at(&v_h, -h);
        let gr_p = m_pv.riemannian_gradient(&pair_pes_grad(&pos_pv)).unwrap();
        let gr_m = m_mv.riemannian_gradient(&pair_pes_grad(&pos_mv)).unwrap();
        for c in 0..n_dof {
            let cov_fd = (gr_p[c] - gr_m[c]) / (2.0 * h) + gamma_v_gr[c];
            let err = (r_hv[c] - cov_fd).abs();
            assert!(
                err < 1e-6 * (1.0 + cov_fd.abs()),
                "{label}: Riemannian HVP covariant FD mismatch at c={c}: analytic={}, fd={cov_fd}, err={err:e}",
                r_hv[c]
            );
        }

        // Coordinate-free Koszul formula across every horizontal basis vector w in Z:
        //   2 <Gamma[u_H, v_H], w>_G == D_{u_H}<v_H, w>_G + D_{v_H}<u_H, w>_G - D_w<u_H, v_H>_G.
        let (_, m_pu) = metric_at(&u_h, h);
        let (_, m_mu) = metric_at(&u_h, -h);
        let gamma_uv = metric
            .levi_civita_christoffel(desc, &sys, &u_h, &v_h)
            .unwrap();
        for (col_idx, w_h) in metric.z_basis().iter().enumerate() {
            let (_, m_pw) = metric_at(w_h, h);
            let (_, m_mw) = metric_at(w_h, -h);
            let du_vw = (m_pu.metric_inner(&v_h, w_h).unwrap()
                - m_mu.metric_inner(&v_h, w_h).unwrap())
                / (2.0 * h);
            let dv_uw = (m_pv.metric_inner(&u_h, w_h).unwrap()
                - m_mv.metric_inner(&u_h, w_h).unwrap())
                / (2.0 * h);
            let dw_uv = (m_pw.metric_inner(&u_h, &v_h).unwrap()
                - m_mw.metric_inner(&u_h, &v_h).unwrap())
                / (2.0 * h);
            let lhs = 2.0 * metric.metric_inner(&gamma_uv, w_h).unwrap();
            let rhs = du_vw + dv_uw - dw_uv;
            let err = (lhs - rhs).abs();
            assert!(
                err < 1e-7 * (1.0 + rhs.abs()),
                "{label}: Koszul Christoffel mismatch on Z[{col_idx}]: lhs={lhs}, rhs={rhs}, err={err:e}"
            );
        }
    }
}

/// Analytical sphere immersion `Phi(theta, phi) = R * (sin theta cos phi, sin theta sin phi, cos theta)`
/// in `R^3` on 1 moving atom with `z` frozen (`k = 2`).
struct SphereS2Descriptor {
    radius: f64,
    schema: DescriptorSchema,
}

impl SphereS2Descriptor {
    fn new(radius: f64) -> Self {
        Self {
            radius,
            schema: DescriptorSchema {
                family: "test_sphere_s2".into(),
                version: 1,
                dim: 3,
                aggregation: Aggregation::SystemSum,
                normalization: Normalization::None,
                species_vocab: Vec::new(),
                params_json: format!("{{\"radius\":{radius}}}"),
            },
        }
    }

    fn theta_phi(sys: &SystemView<'_>) -> Result<(f64, f64), DescError> {
        let idx = sys.moving_indices();
        if idx.len() != 1 {
            return Err(DescError::InvalidGeometry(
                "SphereS2Descriptor expects exactly 1 moving atom".into(),
            ));
        }
        let p = sys.positions[idx[0]];
        Ok((p[0], p[1]))
    }

    fn second_partials(&self, theta: f64, phi: f64) -> ([f64; 3], [f64; 3], [f64; 3]) {
        let r = self.radius;
        let (st, ct) = theta.sin_cos();
        let (sp, cp) = phi.sin_cos();
        let d2_tt = [-r * st * cp, -r * st * sp, -r * ct];
        let d2_tp = [-r * ct * sp, r * ct * cp, 0.0];
        let d2_pp = [-r * st * cp, -r * st * sp, 0.0];
        (d2_tt, d2_tp, d2_pp)
    }
}

impl Descriptor for SphereS2Descriptor {
    fn schema(&self) -> &DescriptorSchema {
        &self.schema
    }

    fn dim_for_system(&self, sys: &SystemView<'_>) -> Result<usize, DescError> {
        let _ = Self::theta_phi(sys)?;
        Ok(3)
    }

    fn eval(&self, sys: &SystemView<'_>, out: &mut [f64]) -> Result<(), DescError> {
        let (theta, phi) = Self::theta_phi(sys)?;
        if out.len() != 3 {
            return Err(DescError::DimensionMismatch {
                expected: 3,
                got: out.len(),
            });
        }
        let r = self.radius;
        let (st, ct) = theta.sin_cos();
        let (sp, cp) = phi.sin_cos();
        out[0] = r * st * cp;
        out[1] = r * st * sp;
        out[2] = r * ct;
        Ok(())
    }

    fn eval_with_jacobian(
        &self,
        sys: &SystemView<'_>,
        val_out: &mut [f64],
        jac_out: &mut ArrayViewMut2<'_, f64>,
    ) -> Result<(), DescError> {
        let (theta, phi) = Self::theta_phi(sys)?;
        self.eval(sys, val_out)?;
        if jac_out.dim() != (3, 3) {
            return Err(DescError::DimensionMismatch {
                expected: 3,
                got: jac_out.nrows(),
            });
        }
        let r = self.radius;
        let (st, ct) = theta.sin_cos();
        let (sp, cp) = phi.sin_cos();
        jac_out.fill(0.0);
        jac_out[[0, 0]] = r * ct * cp;
        jac_out[[0, 1]] = -r * st * sp;
        jac_out[[1, 0]] = r * ct * sp;
        jac_out[[1, 1]] = r * st * cp;
        jac_out[[2, 0]] = -r * st;
        Ok(())
    }

    fn supports_second_order(&self) -> bool {
        true
    }

    fn directional_second_derivative(
        &self,
        sys: &SystemView<'_>,
        u: &[f64],
        v: &[f64],
        out: &mut [f64],
    ) -> Result<(), DescError> {
        let (theta, phi) = Self::theta_phi(sys)?;
        if u.len() != 3 || v.len() != 3 || out.len() != 3 {
            return Err(DescError::DimensionMismatch {
                expected: 3,
                got: out.len(),
            });
        }
        let (d2_tt, d2_tp, d2_pp) = self.second_partials(theta, phi);
        let uu = u[0] * v[0];
        let uv = u[0] * v[1] + u[1] * v[0];
        let vv = u[1] * v[1];
        for ((dst, &tt), (&tp, &pp)) in out
            .iter_mut()
            .zip(d2_tt.iter())
            .zip(d2_tp.iter().zip(d2_pp.iter()))
        {
            *dst = tt * uu + tp * uv + pp * vv;
        }
        Ok(())
    }

    fn weighted_hessian_vec(
        &self,
        sys: &SystemView<'_>,
        w: &[f64],
        v: &[f64],
        out: &mut [f64],
    ) -> Result<(), DescError> {
        let (theta, phi) = Self::theta_phi(sys)?;
        if w.len() != 3 || v.len() != 3 || out.len() != 3 {
            return Err(DescError::DimensionMismatch {
                expected: 3,
                got: out.len(),
            });
        }
        let (d2_tt, d2_tp, d2_pp) = self.second_partials(theta, phi);
        let h_tt = w[0] * d2_tt[0] + w[1] * d2_tt[1] + w[2] * d2_tt[2];
        let h_tp = w[0] * d2_tp[0] + w[1] * d2_tp[1] + w[2] * d2_tp[2];
        let h_pp = w[0] * d2_pp[0] + w[1] * d2_pp[1] + w[2] * d2_pp[2];
        out[0] = h_tt * v[0] + h_tp * v[1];
        out[1] = h_tp * v[0] + h_pp * v[1];
        out[2] = 0.0;
        Ok(())
    }
}

#[test]
fn analytical_sphere_s2_exact_gauss_curvatures_and_real_chart_ricci_scalar() {
    let frozen_z = PullbackConstraints {
        frozen_coordinates: vec![false, false, true],
        rigid_group_labels: Vec::new(),
        remove_translation: false,
    };
    let w1 = Array1::ones(3);

    for &radius in &[1.0_f64, 2.5] {
        let sphere = SphereS2Descriptor::new(radius);
        let r2 = radius * radius;
        let k_sphere = 1.0 / r2;
        let s_sphere = 2.0 / r2;
        let h_sphere = 2.0 / radius;

        for &(theta, phi) in &[(0.5 * PI, 0.3_f64), (PI / 3.0, 1.1), (0.7, -0.8)] {
            let pos = [[theta, phi, 0.0]];
            let sys = SystemView::new(&pos, None, CellSpec::Free, None).unwrap();

            // 1. Exact S^2(R) limit (lambda -> 0+): K = 1/R^2, ric = 1/R^2, S = 2/R^2, ||H|| = 2/R.
            let lam_small = 1e-14 * r2;
            let m_lim =
                PullbackMetric::from_descriptor(&sphere, &sys, w1.view(), &frozen_z, lam_small)
                    .unwrap();
            let basis = m_lim.metric_orthonormal_basis().unwrap();
            assert_eq!(basis.len(), 2);
            for (a, ea) in basis.iter().enumerate() {
                for (b, eb) in basis.iter().enumerate() {
                    let target = if a == b { 1.0 } else { 0.0 };
                    let ip = m_lim.metric_inner(ea, eb).unwrap();
                    assert!((ip - target).abs() < 1e-13);
                }
            }

            let sc_lim = m_lim
                .sectional_curvature(&sphere, &sys, &[1.0, 0.2, 0.0], &[-0.3, 1.4, 0.0])
                .unwrap();
            let ric_lim = m_lim
                .ricci_curvature(&sphere, &sys, &[0.7, -0.4, 0.0])
                .unwrap();
            let scal_lim = m_lim.scalar_curvature(&sphere, &sys).unwrap();

            assert!(
                (sc_lim.sectional_curvature - k_sphere).abs() < 1e-11 * k_sphere,
                "S^2(R={radius}, theta={theta}) sectional K mismatch: got {}, exact {k_sphere}",
                sc_lim.sectional_curvature
            );
            assert!(
                (ric_lim.normalized_ricci - k_sphere).abs() < 1e-11 * k_sphere,
                "S^2(R={radius}, theta={theta}) Ricci mismatch: got {}, exact {k_sphere}",
                ric_lim.normalized_ricci
            );
            assert!(
                (scal_lim.scalar_curvature - s_sphere).abs() < 1e-11 * s_sphere,
                "S^2(R={radius}, theta={theta}) scalar S mismatch: got {}, exact {s_sphere}",
                scal_lim.scalar_curvature
            );
            assert!((scal_lim.mean_sectional_curvature - k_sphere).abs() < 1e-11 * k_sphere);
            assert!(
                (scal_lim.mean_curvature_norm - h_sphere).abs() < 1e-11 * h_sphere,
                "S^2(R={radius}, theta={theta}) ||H|| mismatch: got {}, exact {h_sphere}",
                scal_lim.mean_curvature_norm
            );
            assert!(
                (scal_lim.frobenius_ii_sq - s_sphere).abs() < 1e-11 * s_sphere,
                "S^2(R={radius}, theta={theta}) ||II||_F^2 mismatch: got {}, exact {s_sphere}",
                scal_lim.frobenius_ii_sq
            );

            // 2. Finite-lambda exact graph-immersion metric G_lambda = diag(R^2 + lam, R^2 sin^2 theta + lam).
            //    Exact Brioschi formula: K = (R^4 sin^4 theta - lam R^2 cos(2 theta)) / ((R^2 + lam)(R^2 sin^2 theta + lam)^2).
            let lam = 0.3_f64;
            let st2 = theta.sin().powi(2);
            let k_exact = (r2 * r2 * st2 * st2 - lam * r2 * (2.0 * theta).cos())
                / ((r2 + lam) * (r2 * st2 + lam).powi(2));

            let m_reg =
                PullbackMetric::from_descriptor(&sphere, &sys, w1.view(), &frozen_z, lam).unwrap();
            let sc_reg = m_reg
                .sectional_curvature(&sphere, &sys, &[1.0, 0.0, 0.0], &[0.0, 1.0, 0.0])
                .unwrap();
            let ric_reg = m_reg
                .ricci_curvature(&sphere, &sys, &[0.6, 0.9, 0.0])
                .unwrap();
            let scal_reg = m_reg.scalar_curvature(&sphere, &sys).unwrap();

            assert!(
                (sc_reg.sectional_curvature - k_exact).abs() < 1e-13 * (1.0 + k_exact.abs()),
                "S^2 finite-lambda sectional mismatch: got {}, exact {k_exact}",
                sc_reg.sectional_curvature
            );
            assert!(
                (ric_reg.normalized_ricci - k_exact).abs() < 1e-13 * (1.0 + k_exact.abs()),
                "S^2 finite-lambda Ricci mismatch: got {}, exact {k_exact}",
                ric_reg.normalized_ricci
            );
            assert!(
                (scal_reg.scalar_curvature - 2.0 * k_exact).abs()
                    < 1e-13 * (1.0 + (2.0 * k_exact).abs()),
                "S^2 finite-lambda scalar mismatch: got {}, exact {}",
                scal_reg.scalar_curvature,
                2.0 * k_exact
            );
            assert!(
                (scal_reg.mean_sectional_curvature - k_exact).abs() < 1e-13 * (1.0 + k_exact.abs())
            );
            let gauss_check = scal_reg.mean_curvature_norm.powi(2) - scal_reg.frobenius_ii_sq;
            assert!(
                (gauss_check - scal_reg.scalar_curvature).abs()
                    < 1e-12 * (1.0 + scal_reg.frobenius_ii_sq)
            );
        }
    }

    // 3. Weighted SOAP and Morse charts: E(3) invariance of Ricci and scalar curvature
    //    plus exact Gauss trace identity sum_a Ric(e_a, e_a) == S(x).
    let pos = [[0.0, 0.0, 0.0], [1.16, 0.13, -0.07], [-0.41, 1.04, 0.19]];
    let sp = [6u32, 7, 1];
    let sys = SystemView::new(&pos, Some(&sp), CellSpec::Free, None).unwrap();
    let constraints = PullbackConstraints {
        frozen_coordinates: vec![false; 9],
        rigid_group_labels: Vec::new(),
        remove_translation: true,
    };
    let soap = SoapDescriptor::new(SoapConfig {
        cutoff: 4.0,
        smoothing: CutoffSmoothing::PolynomialC2 { width: 0.6 },
        gaussian_width: 0.35,
        max_radial: 3,
        max_angular: 2,
        radial_basis: RadialBasisKind::Gto,
        species_vocab: vec![1, 6, 7],
        aggregation: Aggregation::SystemMean,
        normalization: Normalization::ContractiveL2,
        ..Default::default()
    })
    .unwrap();
    let morse = MorsePairDescriptor::new(MorsePairConfig::default()).unwrap();

    let u0 = [0.22, -0.17, 0.11, -0.13, 0.21, -0.08, -0.09, -0.04, -0.03];
    let rot = axis_angle_rotation([-0.5, 0.7, 0.4], 63.0_f64.to_radians());
    let shift = [-1.4, 2.8, -0.6];
    let pos_rot: Vec<[f64; 3]> = pos
        .iter()
        .map(|&p| {
            let rp = rotate_vec3(&rot, p);
            [rp[0] + shift[0], rp[1] + shift[1], rp[2] + shift[2]]
        })
        .collect();
    let u_rot = rotate_flat(&rot, &u0);
    let sys_rot = SystemView::new(&pos_rot, Some(&sp), CellSpec::Free, None).unwrap();

    let charts: [(&str, &dyn Descriptor); 2] =
        [("soap_weighted", &soap), ("morse_weighted", &morse)];
    for (label, desc) in charts {
        let d = desc.dim_for_system(&sys).unwrap();
        let weights = Array1::from_shape_fn(d, |r| 1.0 + 0.2 * ((r % 4) as f64));
        let m0 =
            PullbackMetric::from_descriptor(desc, &sys, weights.view(), &constraints, 0.0).unwrap();
        let m_rot =
            PullbackMetric::from_descriptor(desc, &sys_rot, weights.view(), &constraints, 0.0)
                .unwrap();

        let ric0 = m0.ricci_curvature(desc, &sys, &u0).unwrap();
        let ric_rot = m_rot.ricci_curvature(desc, &sys_rot, &u_rot).unwrap();
        let scal0 = m0.scalar_curvature(desc, &sys).unwrap();
        let scal_rot = m_rot.scalar_curvature(desc, &sys_rot).unwrap();

        assert!(
            (ric0.normalized_ricci - ric_rot.normalized_ricci).abs()
                < 1e-9 * (1.0 + ric0.normalized_ricci.abs()),
            "{label}: weighted Ricci not E(3)-invariant: {} vs {}",
            ric0.normalized_ricci,
            ric_rot.normalized_ricci
        );
        assert!(
            (scal0.scalar_curvature - scal_rot.scalar_curvature).abs()
                < 1e-9 * (1.0 + scal0.scalar_curvature.abs()),
            "{label}: weighted scalar curvature not E(3)-invariant: {} vs {}",
            scal0.scalar_curvature,
            scal_rot.scalar_curvature
        );

        let basis = m0.metric_orthonormal_basis().unwrap();
        let mut trace = 0.0_f64;
        for e_a in &basis {
            trace += m0.ricci_curvature(desc, &sys, e_a).unwrap().ricci_uu;
        }
        assert!(
            (trace - scal0.scalar_curvature).abs()
                < 1e-11 * (1.0 + scal0.scalar_curvature.abs() + scal0.frobenius_ii_sq),
            "{label}: sum_a Ric(e_a, e_a) != S(x): {trace} vs {}",
            scal0.scalar_curvature
        );
    }
}

#[test]
fn curvature_adaptive_retraction_and_riemannian_newton_cg_on_real_descriptor_charts() {
    // Zero-COM target HCN geometry (n_dof = 9, k = 6 with remove_translation = true).
    let pos_star = [
        [-0.25_f64, -0.35, -0.05],
        [0.90, -0.23, -0.10],
        [-0.65, 0.58, 0.15],
    ];
    let sp = [6u32, 7, 1];
    let n_dof = 9usize;
    let constraints = PullbackConstraints {
        frozen_coordinates: vec![false; n_dof],
        rigid_group_labels: Vec::new(),
        remove_translation: true,
    };

    let soap = SoapDescriptor::new(SoapConfig {
        cutoff: 4.0,
        smoothing: CutoffSmoothing::PolynomialC2 { width: 0.6 },
        gaussian_width: 0.35,
        max_radial: 3,
        max_angular: 2,
        radial_basis: RadialBasisKind::Gto,
        species_vocab: vec![1, 6, 7],
        aggregation: Aggregation::SystemMean,
        normalization: Normalization::None,
        ..Default::default()
    })
    .unwrap();
    let morse = MorsePairDescriptor::new(MorsePairConfig::default()).unwrap();

    // 1. Parameter-free curvature-adaptive geodesic trust-region retraction on SOAP and Morse charts.
    let sys_star = SystemView::new(&pos_star, Some(&sp), CellSpec::Free, None).unwrap();
    let v_unit_raw = [0.42, -0.31, 0.25, -0.28, 0.39, -0.17, -0.14, -0.08, -0.08];
    let charts: [(&str, &dyn Descriptor); 2] = [("soap", &soap), ("morse", &morse)];
    for (label, desc) in charts {
        let d = desc.dim_for_system(&sys_star).unwrap();
        let w = Array1::ones(d);
        let metric =
            PullbackMetric::from_descriptor(desc, &sys_star, w.view(), &constraints, 0.25).unwrap();

        let v_small: Vec<f64> = v_unit_raw.iter().map(|&x| 1e-3 * x).collect();
        let adap_small = metric
            .curvature_adaptive_geodesic_retraction(desc, &sys_star, &v_small)
            .unwrap();
        let plain_small = metric
            .geodesic_retraction(desc, &sys_star, &v_small)
            .unwrap();
        assert_eq!(
            adap_small.step_scale, 1.0,
            "{label}: small step should not clip"
        );
        assert!(!adap_small.clipped_by_curvature);
        for (&a, &b) in adap_small
            .retraction
            .displacement
            .iter()
            .zip(plain_small.displacement.iter())
        {
            assert!((a - b).abs() < 1e-14);
        }

        let v_large: Vec<f64> = v_unit_raw.iter().map(|&x| 10.0 * x).collect();
        let adap_large = metric
            .curvature_adaptive_geodesic_retraction(desc, &sys_star, &v_large)
            .unwrap();
        assert!(
            adap_large.clipped_by_curvature,
            "{label}: large step must be clipped by curvature/acceleration"
        );
        assert!(adap_large.step_scale > 0.0 && adap_large.step_scale < 1.0);
        assert!(
            adap_large.kappa_normal * adap_large.retraction.velocity_metric_norm <= 1.0 + 1e-12,
            "{label}: normal deflection exceeded 1 rad: {}",
            adap_large.kappa_normal * adap_large.retraction.velocity_metric_norm
        );
        assert!(
            adap_large.retraction.acceleration_ratio <= 2.0 + 1e-12,
            "{label}: acceleration ratio exceeded 2: {}",
            adap_large.retraction.acceleration_ratio
        );
        let v_scaled: Vec<f64> = v_large.iter().map(|&x| adap_large.step_scale * x).collect();
        let plain_scaled = metric
            .geodesic_retraction(desc, &sys_star, &v_scaled)
            .unwrap();
        for (&a, &b) in adap_large
            .retraction
            .displacement
            .iter()
            .zip(plain_scaled.displacement.iter())
        {
            assert!((a - b).abs() < 1e-12);
        }
    }

    // 2. Superlinear/quadratic Riemannian Newton-CG convergence on a real Morse chart
    //    minimizing a strictly convex coupled pair + quartic-anchor potential centered at pos_star.
    let mut s_star = [[0.0_f64; 3]; 3];
    for i in 0..3 {
        for j in (i + 1)..3 {
            let d = [
                pos_star[j][0] - pos_star[i][0],
                pos_star[j][1] - pos_star[i][1],
                pos_star[j][2] - pos_star[i][2],
            ];
            s_star[i][j] = d[0] * d[0] + d[1] * d[1] + d[2] * d[2];
        }
    }

    let coupled_grad = |p: &[[f64; 3]; 3]| -> Vec<f64> {
        let mut g = vec![0.0_f64; 9];
        for a in 0..3 {
            for ax in 0..3 {
                let dx = p[a][ax] - pos_star[a][ax];
                g[3 * a + ax] = 5.0 * dx + 0.4 * dx * dx * dx;
            }
        }
        for i in 0..3 {
            for j in (i + 1)..3 {
                let d = [p[j][0] - p[i][0], p[j][1] - p[i][1], p[j][2] - p[i][2]];
                let s = d[0] * d[0] + d[1] * d[1] + d[2] * d[2];
                let scale = 2.0 * (s - s_star[i][j]);
                for ax in 0..3 {
                    let f = scale * d[ax];
                    g[3 * j + ax] += f;
                    g[3 * i + ax] -= f;
                }
            }
        }
        g
    };

    let coupled_hvp = |p: &[[f64; 3]; 3], v: &[f64]| -> Result<Vec<f64>, DescError> {
        let mut out = vec![0.0_f64; 9];
        for a in 0..3 {
            for ax in 0..3 {
                let dx = p[a][ax] - pos_star[a][ax];
                out[3 * a + ax] = (5.0 + 1.2 * dx * dx) * v[3 * a + ax];
            }
        }
        for i in 0..3 {
            for j in (i + 1)..3 {
                let d = [p[j][0] - p[i][0], p[j][1] - p[i][1], p[j][2] - p[i][2]];
                let dv = [
                    v[3 * j] - v[3 * i],
                    v[3 * j + 1] - v[3 * i + 1],
                    v[3 * j + 2] - v[3 * i + 2],
                ];
                let s = d[0] * d[0] + d[1] * d[1] + d[2] * d[2];
                let d_dot_dv = d[0] * dv[0] + d[1] * dv[1] + d[2] * dv[2];
                for ax in 0..3 {
                    let hv = 2.0 * (s - s_star[i][j]) * dv[ax] + 4.0 * d_dot_dv * d[ax];
                    out[3 * j + ax] += hv;
                    out[3 * i + ax] -= hv;
                }
            }
        }
        Ok(out)
    };

    // Zero-COM starting perturbation (~0.06 Angstrom).
    let mut x = [
        [
            pos_star[0][0] + 0.03,
            pos_star[0][1] - 0.02,
            pos_star[0][2] + 0.015,
        ],
        [
            pos_star[1][0] - 0.02,
            pos_star[1][1] + 0.035,
            pos_star[1][2] - 0.025,
        ],
        [
            pos_star[2][0] - 0.01,
            pos_star[2][1] - 0.015,
            pos_star[2][2] + 0.01,
        ],
    ];
    let w_morse = Array1::ones(3);
    let mut final_gnorm = f64::INFINITY;
    let mut steps_taken = 0usize;
    for step in 0..20 {
        let sys = SystemView::new(&x, Some(&sp), CellSpec::Free, None).unwrap();
        let metric =
            PullbackMetric::from_descriptor(&morse, &sys, w_morse.view(), &constraints, 0.25)
                .unwrap();
        let g = coupled_grad(&x);
        let res = metric
            .riemannian_newton_cg(&morse, &sys, &g, |p| coupled_hvp(&x, p))
            .unwrap();
        assert!(!res.hit_negative_curvature);
        assert!(res.negative_curvature_direction.is_none());
        final_gnorm = res.grad_metric_norm;
        steps_taken = step;
        if final_gnorm < 1e-11 {
            break;
        }
        assert!(res.model_reduction > 0.0);
        let retr = metric
            .curvature_adaptive_geodesic_retraction(&morse, &sys, &res.direction)
            .unwrap();
        for (dst, &src) in x.iter_mut().zip(retr.retraction.retracted_positions.iter()) {
            *dst = src;
        }
    }
    assert!(
        final_gnorm < 1e-11 && steps_taken <= 15,
        "Riemannian Newton-CG on Morse chart failed rapid convergence: gnorm={final_gnorm:e} in {steps_taken} steps"
    );
    for (xa, xs) in x.iter().zip(pos_star.iter()) {
        for (&a, &b) in xa.iter().zip(xs.iter()) {
            assert!((a - b).abs() < 1e-10);
        }
    }

    // 3. Negative-curvature detection on a real SOAP chart (both iter-0 and iter-1 saddles).
    let d_soap = soap.dim_for_system(&sys_star).unwrap();
    let w_soap = Array1::ones(d_soap);
    let m_soap =
        PullbackMetric::from_descriptor(&soap, &sys_star, w_soap.view(), &constraints, 0.25)
            .unwrap();

    // 3a. Iter-0 negative curvature: strictly negative definite Euclidean Hessian H_E = -6 I.
    let g_neg0 = [8e-4, -6e-4, 4e-4, -5e-4, 9e-4, -3e-4, -3e-4, -3e-4, -1e-4];
    let res_neg0 = m_soap
        .riemannian_newton_cg(&soap, &sys_star, &g_neg0, |p| {
            Ok(p.iter().map(|&x| -6.0 * x).collect())
        })
        .unwrap();
    assert!(res_neg0.hit_negative_curvature);
    assert_eq!(res_neg0.iterations, 1);
    let nc0 = res_neg0
        .negative_curvature_direction
        .as_ref()
        .expect("iter-0 negative curvature must expose direction");
    for (&d_i, &g_i) in res_neg0
        .direction
        .iter()
        .zip(res_neg0.riemannian_grad.iter())
    {
        assert!((d_i + g_i).abs() < 1e-13);
    }
    let euclid_hp0: Vec<f64> = nc0.iter().map(|&x| -6.0 * x).collect();
    let hp0 = m_soap
        .riemannian_hvp(&soap, &sys_star, &g_neg0, nc0, &euclid_hp0)
        .unwrap();
    assert!(m_soap.metric_inner(nc0, &hp0).unwrap() < 0.0);

    // 3b. Iter-1 negative curvature on an index-1 saddle aligned with the G_lambda-orthonormal basis.
    let basis = m_soap.metric_orthonormal_basis().unwrap();
    assert_eq!(basis.len(), 6);
    let j_soap = m_soap.jacobian();
    let lam_soap = m_soap.eff_damping();
    let apply_metric_mat = |vec: &[f64]| -> Vec<f64> {
        let mut out = vec![0.0_f64; n_dof];
        for (mu, &w_mu) in m_soap.weights().iter().enumerate() {
            let mut jv = 0.0_f64;
            for (c, &vc) in vec.iter().enumerate() {
                jv += j_soap[[mu, c]] * vc;
            }
            let wjv = w_mu * jv;
            for (c, oc) in out.iter_mut().enumerate() {
                *oc += j_soap[[mu, c]] * wjv;
            }
        }
        for (oc, &vc) in out.iter_mut().zip(vec.iter()) {
            *oc += lam_soap * vc;
        }
        out
    };

    let g_target: Vec<f64> = basis[0]
        .iter()
        .zip(basis[1].iter())
        .map(|(&e0, &e1)| 1e-4 * e0 + 1.5e-4 * e1)
        .collect();
    let g_sad = apply_metric_mat(&g_target);
    let eigs = [20.0_f64, -4.0, 10.0, 10.0, 10.0, 10.0];
    let saddle_hvp = |p: &[f64]| -> Result<Vec<f64>, DescError> {
        let mut combined = vec![0.0_f64; n_dof];
        for (e_a, &eig) in basis.iter().zip(eigs.iter()) {
            let coeff = eig * m_soap.metric_inner(e_a, p)?;
            for (dst, &ea_i) in combined.iter_mut().zip(e_a.iter()) {
                *dst += coeff * ea_i;
            }
        }
        Ok(apply_metric_mat(&combined))
    };

    let res_sad = m_soap
        .riemannian_newton_cg(&soap, &sys_star, &g_sad, &saddle_hvp)
        .unwrap();
    assert!(res_sad.hit_negative_curvature);
    assert_eq!(res_sad.iterations, 2);
    assert!(res_sad.model_reduction > 0.0);
    assert!(
        m_soap
            .metric_inner(&res_sad.riemannian_grad, &res_sad.direction)
            .unwrap()
            < 0.0
    );
    let nc1 = res_sad
        .negative_curvature_direction
        .as_ref()
        .expect("iter-1 negative curvature must expose escape direction");
    let euclid_hp1 = saddle_hvp(nc1).unwrap();
    let hp1 = m_soap
        .riemannian_hvp(&soap, &sys_star, &g_sad, nc1, &euclid_hp1)
        .unwrap();
    assert!(m_soap.metric_inner(nc1, &hp1).unwrap() < 0.0);
    assert!(m_soap.metric_inner(&res_sad.riemannian_grad, nc1).unwrap() < 0.0);
}

/// Build an exact orthonormal horizontal basis `Z` for `R^{3N} / SE(3)` (dimension `3N - 6`)
/// orthogonal to global translations and infinitesimal rigid rotations about the centroid.
fn build_se3_horizontal_basis(pos: &[[f64; 3]]) -> Vec<Vec<f64>> {
    use rgsafemath_core::{blue_norm2, dot2, mgs2_reorthogonalize, unit_roundoff};

    let n_atoms = pos.len();
    let n_dof = 3 * n_atoms;
    let eps = (2.0 * unit_roundoff()).sqrt();

    let mut cm = [0.0_f64; 3];
    for p in pos {
        for (c, &pi) in cm.iter_mut().zip(p.iter()) {
            *c += pi;
        }
    }
    for c in &mut cm {
        *c /= n_atoms as f64;
    }

    let mut forbidden: Vec<Vec<f64>> = Vec::with_capacity(6);
    for ax in 0..3 {
        let mut t = vec![0.0_f64; n_dof];
        for a in 0..n_atoms {
            t[3 * a + ax] = 1.0;
        }
        forbidden.push(t);
    }
    for ax in 0..3 {
        let mut r = vec![0.0_f64; n_dof];
        for (a, p) in pos.iter().enumerate() {
            let d = [p[0] - cm[0], p[1] - cm[1], p[2] - cm[2]];
            let cross = match ax {
                0 => [0.0, -d[2], d[1]],
                1 => [d[2], 0.0, -d[0]],
                _ => [-d[1], d[0], 0.0],
            };
            r[3 * a] = cross[0];
            r[3 * a + 1] = cross[1];
            r[3 * a + 2] = cross[2];
        }
        forbidden.push(r);
    }

    let mut q_forb: Vec<Vec<f64>> = Vec::new();
    for mut v in forbidden {
        let nrm0 = blue_norm2(&v);
        if nrm0 <= 0.0 {
            continue;
        }
        for _ in 0..2 {
            for q in &q_forb {
                let d = dot2(&v, q);
                for (vi, &qi) in v.iter_mut().zip(q.iter()) {
                    *vi -= d * qi;
                }
            }
        }
        let nrm = blue_norm2(&v);
        if nrm > eps * nrm0 {
            let inv = 1.0 / nrm;
            for vi in &mut v {
                *vi *= inv;
            }
            q_forb.push(v);
        }
    }

    let mut z_basis: Vec<Vec<f64>> = Vec::new();
    for c in 0..n_dof {
        let mut e = vec![0.0_f64; n_dof];
        e[c] = 1.0;
        for _ in 0..2 {
            for q in &q_forb {
                let d = dot2(&e, q);
                for (ei, &qi) in e.iter_mut().zip(q.iter()) {
                    *ei -= d * qi;
                }
            }
            for z in &z_basis {
                let d = dot2(&e, z);
                for (ei, &zi) in e.iter_mut().zip(z.iter()) {
                    *ei -= d * zi;
                }
            }
        }
        let nrm = blue_norm2(&e);
        if nrm > eps {
            let inv = 1.0 / nrm;
            for ei in &mut e {
                *ei *= inv;
            }
            z_basis.push(e);
        }
    }

    let n_forb = q_forb.len();
    let k = z_basis.len();
    let total = n_forb + k;
    let mut col_major = Vec::with_capacity(n_dof * total);
    for q in &q_forb {
        col_major.extend_from_slice(q);
    }
    for z in &z_basis {
        col_major.extend_from_slice(z);
    }
    let rank = mgs2_reorthogonalize(&mut col_major, n_dof, total);
    assert_eq!(rank, total);
    for (j, col_dst) in z_basis.iter_mut().enumerate() {
        let col = &col_major[(n_forb + j) * n_dof..(n_forb + j + 1) * n_dof];
        col_dst.copy_from_slice(col);
    }
    z_basis
}

#[test]
fn pullback_metric_with_basis_unit_trace_scale_invariance_and_se3_orthogonality() {
    use rgsafemath_core::{dot2, unit_roundoff};

    // 4-atom asymmetric cluster -> SE(3) horizontal subspace has dimension k = 3*4 - 6 = 6.
    let pos = [
        [0.00, 0.00, 0.00],
        [1.34, 0.11, -0.07],
        [-0.43, 1.39, 0.29],
        [0.26, -0.54, 1.46],
    ];
    let sp = [6u32, 7, 1, 1];
    let n_dof = 3 * pos.len();
    let sys = SystemView::new(&pos, Some(&sp), CellSpec::Free, None).unwrap();
    let z_se3 = build_se3_horizontal_basis(&pos);
    assert_eq!(z_se3.len(), 6);
    for (i, zi) in z_se3.iter().enumerate() {
        for (j, zj) in z_se3.iter().enumerate() {
            let target = if i == j { 1.0 } else { 0.0 };
            assert!((dot2(zi, zj) - target).abs() < 1e-14);
        }
    }

    let soap = SoapDescriptor::new(SoapConfig {
        cutoff: 4.0,
        smoothing: CutoffSmoothing::PolynomialC2 { width: 0.6 },
        gaussian_width: 0.35,
        max_radial: 3,
        max_angular: 3,
        radial_basis: RadialBasisKind::Gto,
        species_vocab: vec![1, 6, 7],
        aggregation: Aggregation::PerAtom,
        normalization: Normalization::ContractiveL2,
        ..Default::default()
    })
    .unwrap();
    let morse = MorsePairDescriptor::new(MorsePairConfig::default()).unwrap();

    let u: Vec<f64> = (0..n_dof)
        .map(|k| ((k as f64) * 0.71 + 0.15).sin() * 0.1)
        .collect();
    let v: Vec<f64> = (0..n_dof)
        .map(|k| ((k as f64) * 1.13 - 0.35).cos() * 0.1)
        .collect();
    let euclid_grad: Vec<f64> = (0..n_dof)
        .map(|k| ((k as f64) * 0.53 + 0.4).cos() * 0.25)
        .collect();
    let euclid_hvp: Vec<f64> = v
        .iter()
        .enumerate()
        .map(|(i, &vi)| (1.5 + 0.2 * (i as f64)) * vi)
        .collect();
    let frozen = vec![false; n_dof];

    for (label, desc) in [
        ("soap", &soap as &dyn Descriptor),
        ("morse", &morse as &dyn Descriptor),
    ] {
        let d = desc.dim_for_system(&sys).unwrap();
        let w_base = Array1::from_shape_fn(d, |r| {
            // Exercise a non-uniform non-negative weight vector (including a zero entry).
            if r == d - 1 && d > 2 {
                0.0
            } else {
                0.4 + 0.17 * ((r as f64) * 0.9).sin().abs()
            }
        });

        for &damping in &[0.0_f64, 0.25, 4.0] {
            for precision in [
                GramPrecision::AdaptiveCompensated,
                GramPrecision::OzakiCertified,
            ] {
                let m1 = PullbackMetric::from_descriptor_with_basis(
                    desc,
                    &sys,
                    w_base.view(),
                    z_se3.clone(),
                    frozen.clone(),
                    damping,
                    true,
                    precision,
                )
                .unwrap();

                // 1. Exact unit-trace normalization: tr(G_hat) / k == 1.0 to < 1e-13.
                let k = m1.free_dim();
                assert_eq!(k, 6);
                let g_hat = m1.gram_lambda();
                let tr_g_hat: f64 = (0..k).map(|i| g_hat[i * k + i]).sum();
                let mean_tr = tr_g_hat / (k as f64);
                assert!(
                    (mean_tr - 1.0).abs() < 1e-13,
                    "{label} (damping={damping}, {precision:?}): tr(G_hat)/k = {mean_tr}, err={:e}",
                    (mean_tr - 1.0).abs()
                );
                if matches!(precision, GramPrecision::OzakiCertified) {
                    let bnd = m1
                        .gram_abs_bound()
                        .expect("OzakiCertified must retain scaled gram_abs_bound");
                    assert_eq!(bnd.len(), k * k);
                    assert!(bnd.iter().all(|&b| b.is_finite() && b >= 0.0));
                }

                // 2. Exact tangent-projection orthogonality J_tilde_Z^T II_tilde(u, v) == 0
                //    under unit_trace == true with an R^{3N}/SE(3) horizontal basis.
                let ii = m1.second_fundamental_form(desc, &sys, &u, &v).unwrap();
                let orth = m1.tangent_projection_residual(&ii).unwrap();
                assert_eq!(orth.len(), k);
                let scale = 1.0 + ii.norm;
                for (c, &res) in orth.iter().enumerate() {
                    assert!(
                        res.abs() < 1e-12 * scale,
                        "{label} (damping={damping}, {precision:?}): J_tilde_Z^T II_tilde[{c}] = {res:e}"
                    );
                }

                // 3. Exact invariance of levi_civita_christoffel and riemannian_hvp under
                //    global positive weight scaling w -> alpha * w when unit_trace == true.
                let gamma1 = m1.levi_civita_christoffel(desc, &sys, &u, &v).unwrap();
                let rhvp1 = m1
                    .riemannian_hvp(desc, &sys, &euclid_grad, &v, &euclid_hvp)
                    .unwrap();
                if m1.eff_damping() < 1.0 - 2.0 * unit_roundoff() {
                    assert!(
                        ii.norm > 0.0 && gamma1.iter().any(|&x| x.abs() > 0.0),
                        "{label} (damping={damping}, {precision:?}): expected non-zero curvature/Christoffel when rho < 1"
                    );
                }

                for &alpha in &[1e-3_f64, 37.5, 1e5] {
                    let w_scaled = &w_base * alpha;
                    let m2 = PullbackMetric::from_descriptor_with_basis(
                        desc,
                        &sys,
                        w_scaled.view(),
                        z_se3.clone(),
                        frozen.clone(),
                        damping,
                        true,
                        precision,
                    )
                    .unwrap();

                    let gamma2 = m2.levi_civita_christoffel(desc, &sys, &u, &v).unwrap();
                    let rhvp2 = m2
                        .riemannian_hvp(desc, &sys, &euclid_grad, &v, &euclid_hvp)
                        .unwrap();

                    for i in 0..n_dof {
                        let g_err = (gamma1[i] - gamma2[i]).abs();
                        assert!(
                            g_err < 1e-12 * (1.0 + gamma1[i].abs()),
                            "{label} (damping={damping}, alpha={alpha}): Christoffel not scale-invariant at {i}: {} vs {} (err={g_err:e})",
                            gamma1[i],
                            gamma2[i]
                        );
                        let h_err = (rhvp1[i] - rhvp2[i]).abs();
                        assert!(
                            h_err < 1e-12 * (1.0 + rhvp1[i].abs()),
                            "{label} (damping={damping}, alpha={alpha}): riemannian_hvp not scale-invariant at {i}: {} vs {} (err={h_err:e})",
                            rhvp1[i],
                            rhvp2[i]
                        );
                    }
                }
            }
        }
    }

    // 4. Degenerate zero-Jacobian / zero-weight unit_trace fallback must produce exact I_k.
    let zero_jac = Array2::<f64>::zeros((4, n_dof));
    let zero_w = Array1::<f64>::zeros(4);
    let m_deg = PullbackMetric::from_jacobian_with_basis(
        zero_jac.view(),
        zero_w.view(),
        z_se3,
        frozen,
        0.0,
        true,
        GramPrecision::OzakiCertified,
        pos.len(),
        0,
        false,
    )
    .unwrap();
    assert_eq!(m_deg.eff_damping(), 1.0);
    assert_eq!(m_deg.oas_rho(), Some(1.0));
    assert!(m_deg.weights().iter().all(|&w| w == 0.0));
    let k = m_deg.free_dim();
    let g_deg = m_deg.gram_lambda();
    for i in 0..k {
        for j in 0..k {
            let expected = if i == j { 1.0 } else { 0.0 };
            assert_eq!(g_deg[i * k + j], expected);
        }
    }
}
