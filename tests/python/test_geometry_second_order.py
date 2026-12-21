"""Comprehensive pytest suite for exact 2nd-order derivatives, PullbackMetric, and Ozaki Gram."""

from __future__ import annotations

import math

import numpy as np
import pytest

from rgdesc import Plan, PullbackMetric, certified_weighted_gram


def _rotation_matrix(alpha: float, beta: float, gamma: float) -> np.ndarray:
    ca, sa = math.cos(alpha), math.sin(alpha)
    cb, sb = math.cos(beta), math.sin(beta)
    cg, sg = math.cos(gamma), math.sin(gamma)
    rz1 = np.array([[ca, -sa, 0.0], [sa, ca, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    ry = np.array([[cb, 0.0, sb], [0.0, 1.0, 0.0], [-sb, 0.0, cb]], dtype=np.float64)
    rz2 = np.array([[cg, -sg, 0.0], [sg, cg, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    return rz2 @ ry @ rz1


def _shift_moving_positions(
    positions: np.ndarray,
    delta_dof: np.ndarray,
    moving_mask: np.ndarray | None,
    scale: float,
) -> np.ndarray:
    out = positions.copy()
    if moving_mask is None:
        mov_indices = list(range(len(positions)))
    else:
        mov_indices = [i for i, m in enumerate(moving_mask) if m]
    for slot, atom in enumerate(mov_indices):
        out[atom, 0] += scale * delta_dof[3 * slot]
        out[atom, 1] += scale * delta_dof[3 * slot + 1]
        out[atom, 2] += scale * delta_dof[3 * slot + 2]
    return out


def _center_tangent(vec: np.ndarray) -> np.ndarray:
    arr = vec.reshape(-1, 3).copy()
    arr -= arr.mean(axis=0, keepdims=True)
    return arr.ravel()


def test_supports_second_order_flags() -> None:
    pos = np.array(
        [
            [0.0, 0.0, 0.0],
            [1.25, 0.14, -0.09],
            [-0.48, 1.31, 0.27],
            [0.31, -0.57, 1.39],
        ],
        dtype=np.float64,
    )
    assert Plan.soap(cutoff=4.0, n_max=3, l_max=2).supports_second_order() is True
    assert Plan.ace(cutoff=4.0, n_max=3, l_max=2).supports_second_order() is True
    assert Plan.invdist().supports_second_order() is True
    assert Plan.morse().supports_second_order() is True
    assert Plan.pair_angular_chiral(cutoff=4.0, n_radial_bins=6, n_angular_bins=4).supports_second_order() is True

    st_ql = Plan.steinhardt(
        cutoff=2.8,
        l_values=[4, 6],
        averaged_qbar=False,
        pooling="system_mean",
        smoothing="polynomial_c2",
        smoothing_width=1.0,
    )
    st_qbar = Plan.steinhardt(
        cutoff=2.8,
        l_values=[4, 6],
        averaged_qbar=True,
        pooling="system_mean",
        smoothing="polynomial_c2",
        smoothing_width=1.0,
    )
    assert st_ql.supports_second_order() is True
    assert st_qbar.supports_second_order() is True

    u = _center_tangent(np.linspace(-0.25, 0.31, 12, dtype=np.float64))
    v = _center_tangent(np.cos(0.73 * np.arange(1, 13, dtype=np.float64)) * 0.25)
    w = np.array([0.8, -0.6], dtype=np.float64)
    eps = float(np.finfo(np.float64).eps)
    tol_dual = math.ldexp(eps, 12)
    for st in (st_ql, st_qbar):
        d2 = st.directional_second_derivative(pos, u, v)
        hwv = st.weighted_hessian_vec(pos, w, v)
        assert d2.shape == (2,) and np.all(np.isfinite(d2))
        assert hwv.shape == (12,) and np.all(np.isfinite(hwv))
        lhs = float(np.dot(u, hwv))
        rhs = float(np.dot(w, d2))
        assert abs(lhs - rhs) <= tol_dual * (1.0 + abs(lhs))

    with pytest.raises(ValueError):
        st_ql.directional_second_derivative(pos, u[:-1], v)
    with pytest.raises(ValueError):
        st_ql.weighted_hessian_vec(pos, np.ones(3, dtype=np.float64), v)


@pytest.mark.parametrize(
    "case_name",
    [
        "soap_gto_contractive",
        "soap_cheb_pbc_frozen",
        "ace_cheb_species",
        "invdist_frozen",
        "morse_frozen",
        "pair_angular_chiral",
        "steinhardt_ql",
        "steinhardt_qbar",
    ],
)
def test_second_order_fd_symmetry_and_duality(case_name: str) -> None:
    pos = np.array(
        [
            [0.15, 0.20, 0.10],
            [1.48, 0.34, 0.04],
            [0.62, 1.61, 0.43],
            [1.31, 1.18, 1.59],
        ],
        dtype=np.float64,
    )
    species = np.array([6, 7, 1, 1], dtype=np.uint32)
    cell = None
    pbc = None
    mask = None
    use_species: np.ndarray | None = None

    if case_name == "soap_gto_contractive":
        plan = Plan.soap(
            cutoff=4.0,
            n_max=3,
            l_max=3,
            sigma=0.35,
            species=[1, 6, 7],
            pooling="system_mean",
            normalize="contractive_l2",
        )
        use_species = species
    elif case_name == "soap_cheb_pbc_frozen":
        plan = Plan.soap(
            cutoff=3.5,
            n_max=3,
            l_max=2,
            sigma=0.4,
            radial_basis="chebyshev",
            smoothing="polynomial_c2",
            smoothing_width=0.6,
            pooling="system_mean",
            normalize="l2",
        )
        cell = np.array(
            [
                [4.6, 0.0, 0.0],
                [0.5, 4.4, 0.0],
                [0.2, 0.3, 4.5],
            ],
            dtype=np.float64,
        )
        pbc = (True, True, True)
        mask = np.array([True, True, False, True], dtype=np.bool_)
    elif case_name == "ace_cheb_species":
        plan = Plan.ace(
            cutoff=4.0,
            n_max=3,
            l_max=3,
            sigma=0.4,
            radial_basis="chebyshev",
            species=[1, 6, 7],
            pooling="system_mean",
            normalize="contractive_l2",
        )
        use_species = species
    elif case_name == "invdist_frozen":
        plan = Plan.invdist(eps=1e-12, include_moving_frozen=True)
        mask = np.array([True, True, True, False], dtype=np.bool_)
    elif case_name == "morse_frozen":
        plan = Plan.morse(alpha=1.6, r0=1.5, beta=0.02)
        mask = np.array([True, True, True, False], dtype=np.bool_)
    elif case_name == "pair_angular_chiral":
        plan = Plan.pair_angular_chiral(
            cutoff=4.0,
            n_radial_bins=6,
            n_angular_bins=5,
            include_chiral=True,
            smoothing="polynomial_c2",
            smoothing_width=0.6,
        )
    elif case_name == "steinhardt_ql":
        plan = Plan.steinhardt(
            cutoff=2.8,
            l_values=[4, 6],
            averaged_qbar=False,
            pooling="per_atom",
            smoothing="polynomial_c2",
            smoothing_width=1.0,
        )
    elif case_name == "steinhardt_qbar":
        plan = Plan.steinhardt(
            cutoff=2.8,
            l_values=[4, 6],
            averaged_qbar=True,
            pooling="system_mean",
            smoothing="polynomial_c2",
            smoothing_width=1.0,
        )
    else:
        raise AssertionError(f"unexpected case {case_name}")

    n_mov = len(pos) if mask is None else int(np.sum(mask))
    n_dof = 3 * n_mov
    seed = 1000 + sum((idx + 1) * ord(ch) for idx, ch in enumerate(case_name))
    rng = np.random.default_rng(seed)
    u = rng.normal(scale=0.35, size=n_dof)
    v = rng.normal(scale=0.35, size=n_dof)

    d2_uv = plan.directional_second_derivative(
        pos, u, v, atomic_numbers=use_species, cell=cell, pbc=pbc, moving_mask=mask
    )
    d2_vu = plan.directional_second_derivative(
        pos, v, u, atomic_numbers=use_species, cell=cell, pbc=pbc, moving_mask=mask
    )
    assert d2_uv.ndim == 1
    assert np.all(np.isfinite(d2_uv))

    # 1. Schwarz symmetry: D^2 p[u, v] == D^2 p[v, u]
    np.testing.assert_allclose(d2_uv, d2_vu, rtol=1e-11, atol=1e-11)

    # 2. Central finite-difference verification of D^2 p[u, v] against JVP
    h = 1e-6
    pos_pu = _shift_moving_positions(pos, u, mask, +h)
    pos_mu = _shift_moving_positions(pos, u, mask, -h)
    jvp_p = plan.jvp(pos_pu, v, atomic_numbers=use_species, cell=cell, pbc=pbc, moving_mask=mask)
    jvp_m = plan.jvp(pos_mu, v, atomic_numbers=use_species, cell=cell, pbc=pbc, moving_mask=mask)
    d2_fd = (jvp_p - jvp_m) / (2.0 * h)
    np.testing.assert_allclose(d2_uv, d2_fd, rtol=1e-5, atol=1e-5)

    # 3. Exact adjoint duality: <u, (D_v J)^T w> == <w, D^2 p[u, v]>
    w = np.cos(0.41 * np.arange(1, len(d2_uv) + 1, dtype=np.float64))
    hwv = plan.weighted_hessian_vec(
        pos, w, v, atomic_numbers=use_species, cell=cell, pbc=pbc, moving_mask=mask
    )
    assert hwv.shape == (n_dof,)
    assert np.all(np.isfinite(hwv))
    lhs = float(np.dot(u, hwv))
    rhs = float(np.dot(w, d2_uv))
    assert abs(lhs - rhs) < 1e-11 * (1.0 + abs(lhs))

    # 4. Central finite-difference verification of weighted_hessian_vec against VJP
    pos_pv = _shift_moving_positions(pos, v, mask, +h)
    pos_mv = _shift_moving_positions(pos, v, mask, -h)
    vjp_p = plan.vjp(pos_pv, w, atomic_numbers=use_species, cell=cell, pbc=pbc, moving_mask=mask)
    vjp_m = plan.vjp(pos_mv, w, atomic_numbers=use_species, cell=cell, pbc=pbc, moving_mask=mask)
    hwv_fd = (vjp_p - vjp_m) / (2.0 * h)
    np.testing.assert_allclose(hwv, hwv_fd, rtol=1e-5, atol=1e-5)

    # 5. Keyword alias `species=` parity
    if use_species is not None:
        d2_alias = plan.directional_second_derivative(
            pos, u, v, species=use_species, cell=cell, pbc=pbc, moving_mask=mask
        )
        hwv_alias = plan.weighted_hessian_vec(
            pos, w, v, species=use_species, cell=cell, pbc=pbc, moving_mask=mask
        )
        np.testing.assert_array_equal(d2_uv, d2_alias)
        np.testing.assert_array_equal(hwv, hwv_alias)


def test_pullback_metric_koszul_retraction_parallel_transport_and_hvp() -> None:
    pos = np.array(
        [
            [0.0, 0.0, 0.0],
            [1.38, 0.15, -0.09],
            [-0.41, 1.42, 0.36],
        ],
        dtype=np.float64,
    )
    n_dof = 9
    plan = Plan.morse(alpha=1.65, r0=1.45, beta=0.02)
    weights = np.array([1.3, 0.8, 1.7], dtype=np.float64)
    lam = 0.2

    metric = PullbackMetric(
        plan,
        pos,
        weights=weights,
        remove_translation=False,
        damping=lam,
    )
    assert metric.dim == 3
    assert metric.n_dof == n_dof
    assert metric.free_dim == n_dof
    assert metric.oas_rho is None
    assert math.isclose(metric.eff_damping, lam, rel_tol=1e-14)
    assert metric.trace_gram > 0.0
    assert metric.jacobian.shape == (3, n_dof)
    assert metric.reduced_jacobian.shape == (3, n_dof)
    assert metric.gram_lambda.shape == (n_dof, n_dof)
    assert metric.values is not None and metric.values.shape == (3,)
    assert metric.gram_abs_bound is None

    u = np.array([0.21, -0.17, 0.13, -0.14, 0.25, -0.19, 0.18, -0.11, 0.09], dtype=np.float64)
    v = np.array([-0.15, 0.23, -0.08, 0.19, -0.12, 0.27, -0.06, 0.14, -0.22], dtype=np.float64)
    w = np.array([0.11, 0.07, -0.20, -0.16, 0.18, 0.05, 0.24, -0.09, -0.13], dtype=np.float64)

    # Metric inner product & norm consistency
    g_mat = metric.gram_lambda
    assert math.isclose(metric.metric_inner(u, v), float(u @ g_mat @ v), rel_tol=1e-12)
    assert math.isclose(metric.metric_norm(v) ** 2, metric.metric_inner(v, v), rel_tol=1e-12)

    # Exact Koszul finite-difference check for Gamma(x)[u, v]
    gamma_uv = metric.levi_civita_christoffel(u, v)
    gamma_vu = metric.levi_civita_christoffel(v, u)
    np.testing.assert_allclose(gamma_uv, gamma_vu, rtol=1e-13, atol=1e-13)

    def metric_matrix_at(p: np.ndarray) -> np.ndarray:
        return PullbackMetric(plan, p, weights=weights, remove_translation=False, damping=lam).gram_lambda

    h = 1e-6
    gp_u = metric_matrix_at(pos + h * u.reshape(-1, 3))
    gm_u = metric_matrix_at(pos - h * u.reshape(-1, 3))
    gp_v = metric_matrix_at(pos + h * v.reshape(-1, 3))
    gm_v = metric_matrix_at(pos - h * v.reshape(-1, 3))
    dgu_v = ((gp_u - gm_u) / (2.0 * h)) @ v
    dgv_u = ((gp_v - gm_v) / (2.0 * h)) @ u
    grad_ugv = np.zeros(n_dof, dtype=np.float64)
    for c in range(n_dof):
        e_c = np.zeros(n_dof, dtype=np.float64)
        e_c[c] = 1.0
        gp_c = metric_matrix_at(pos + h * e_c.reshape(-1, 3))
        gm_c = metric_matrix_at(pos - h * e_c.reshape(-1, 3))
        grad_ugv[c] = float(u @ ((gp_c - gm_c) / (2.0 * h)) @ v)
    koszul_rhs = 0.5 * (dgu_v + dgv_u - grad_ugv)
    np.testing.assert_allclose(g_mat @ gamma_uv, koszul_rhs, rtol=1e-6, atol=1e-6)

    # Geodesic retraction matches x + v_H - 0.5 * Gamma[v_H, v_H]
    retr = metric.geodesic_retraction(v)
    gamma_vv = metric.levi_civita_christoffel(v, v)
    np.testing.assert_allclose(retr["christoffel"], gamma_vv, rtol=1e-13, atol=1e-13)
    np.testing.assert_allclose(retr["step"], v - 0.5 * gamma_vv, rtol=1e-13, atol=1e-13)
    np.testing.assert_allclose(
        retr["retracted_positions"],
        pos + retr["step"].reshape(-1, 3),
        rtol=1e-13,
        atol=1e-13,
    )
    assert math.isclose(
        retr["acceleration_ratio"],
        retr["acceleration_metric_norm"] / retr["velocity_metric_norm"],
        rel_tol=1e-13,
    )

    # Parallel transport metric compatibility: d/dt|_{t=0} <P_{tv}(u), P_{tv}(w)>_{G(x + tv)} == 0
    pt = metric.parallel_transport(v, w)
    gamma_vw = metric.levi_civita_christoffel(v, w)
    np.testing.assert_allclose(pt, w - gamma_vw, rtol=1e-13, atol=1e-13)

    t = 1e-6
    u_plus = metric.parallel_transport(t * v, u)
    w_plus = metric.parallel_transport(t * v, w)
    u_minus = metric.parallel_transport(-t * v, u)
    w_minus = metric.parallel_transport(-t * v, w)
    m_plus = PullbackMetric(plan, pos + t * v.reshape(-1, 3), weights=weights, damping=lam)
    m_minus = PullbackMetric(plan, pos - t * v.reshape(-1, 3), weights=weights, damping=lam)
    ip_deriv = (m_plus.metric_inner(u_plus, w_plus) - m_minus.metric_inner(u_minus, w_minus)) / (2.0 * t)
    assert abs(ip_deriv) < 1e-6

    # Riemannian HVP self-adjointness and covariant-derivative identity on a smooth non-quadratic PES
    c_diag = np.linspace(1.1, 2.7, n_dof)

    def grad_pes(x_flat: np.ndarray) -> np.ndarray:
        g = c_diag * x_flat + 0.15 * np.cos(x_flat)
        g += 0.08 * (np.roll(x_flat, 1) + np.roll(x_flat, -1))
        return g

    def hvp_pes(x_flat: np.ndarray, vec: np.ndarray) -> np.ndarray:
        hv = (c_diag - 0.15 * np.sin(x_flat)) * vec
        hv += 0.08 * (np.roll(vec, 1) + np.roll(vec, -1))
        return hv

    x0 = pos.ravel()
    g0 = grad_pes(x0)
    rgrad = metric.riemannian_gradient(g0)
    assert math.isclose(metric.metric_inner(u, rgrad), float(np.dot(u, g0)), rel_tol=1e-12)

    rhvp_u = metric.riemannian_hvp(g0, hvp_pes(x0, u), u)
    rhvp_v = metric.riemannian_hvp(g0, hvp_pes(x0, v), v)
    sym_lhs = metric.metric_inner(u, rhvp_v)
    sym_rhs = metric.metric_inner(v, rhvp_u)
    assert abs(sym_lhs - sym_rhs) < 1e-11 * (1.0 + abs(sym_lhs))

    # Covariant derivative identity: Hess_G E[v] == D_v g_R + Gamma[v, g_R]
    gr_p = m_plus.riemannian_gradient(grad_pes((pos + t * v.reshape(-1, 3)).ravel()))
    gr_m = m_minus.riemannian_gradient(grad_pes((pos - t * v.reshape(-1, 3)).ravel()))
    cov_fd = (gr_p - gr_m) / (2.0 * t) + metric.levi_civita_christoffel(v, rgrad)
    np.testing.assert_allclose(rhvp_v, cov_fd, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("family", ["soap", "ace", "morse", "invdist"])
def test_pullback_metric_e3_invariance_sectional_and_normal_curvature(family: str) -> None:
    pos = np.array(
        [
            [0.0, 0.0, 0.0],
            [1.34, 0.11, -0.07],
            [-0.43, 1.39, 0.29],
            [0.26, -0.54, 1.46],
        ],
        dtype=np.float64,
    )
    species = np.array([6, 7, 1, 1], dtype=np.uint32)

    if family == "soap":
        plan = Plan.soap(
            cutoff=4.0,
            n_max=3,
            l_max=2,
            sigma=0.35,
            species=[1, 6, 7],
            pooling="system_mean",
            normalize="contractive_l2",
        )
        sp: np.ndarray | None = species
    elif family == "ace":
        plan = Plan.ace(
            cutoff=4.0,
            n_max=3,
            l_max=2,
            sigma=0.4,
            radial_basis="chebyshev",
            species=[1, 6, 7],
            pooling="system_mean",
        )
        sp = species
    elif family == "morse":
        plan = Plan.morse(alpha=1.7, r0=1.5, beta=0.01)
        sp = None
    elif family == "invdist":
        plan = Plan.invdist(eps=1e-12)
        sp = None
    else:
        raise AssertionError(family)

    u = _center_tangent(
        np.array([0.14, -0.22, 0.09, -0.18, 0.31, -0.11, 0.25, -0.07, 0.16, -0.21, -0.02, -0.14])
    )
    v = _center_tangent(
        np.array([-0.09, 0.17, -0.24, 0.23, -0.13, 0.19, -0.16, 0.28, -0.05, 0.02, -0.32, 0.10])
    )

    metric = plan.pullback_metric(
        pos,
        atomic_numbers=sp,
        remove_translation=True,
        damping=0.0,  # Parameter-free OAS
    )
    assert metric.free_dim == 9
    assert metric.oas_rho is not None and 0.0 < metric.oas_rho <= 1.0
    assert metric.eff_damping > 0.0

    nc_u = metric.normal_curvature(u)
    nc_v = metric.normal_curvature(v)
    sc = metric.sectional_curvature(u, v)

    assert nc_u["kappa_normal"] >= 0.0 and math.isfinite(nc_u["kappa_normal"])
    assert nc_v["kappa_normal"] >= 0.0 and math.isfinite(nc_v["kappa_normal"])
    assert sc["area_sq"] > 0.0 and math.isfinite(sc["sectional_curvature"])
    assert math.isclose(
        sc["sectional_curvature"],
        sc["riemann_u_v_v_u"] / sc["area_sq"],
        rel_tol=1e-12,
        abs_tol=1e-12,
    )
    assert math.isclose(sc["normal_curvature_u"], nc_u["kappa_normal"], rel_tol=1e-12, abs_tol=1e-12)
    assert math.isclose(sc["normal_curvature_v"], nc_v["kappa_normal"], rel_tol=1e-12, abs_tol=1e-12)

    # 2-plane basis invariance of sectional curvature K(u, v)
    sc_basis = metric.sectional_curvature(u + 0.7 * v, -0.35 * u + 1.4 * v)
    assert math.isclose(
        sc_basis["sectional_curvature"],
        sc["sectional_curvature"],
        rel_tol=1e-10,
        abs_tol=1e-10,
    )

    # Degenerate collinear vectors fail cleanly
    with pytest.raises(ValueError):
        metric.sectional_curvature(u, 2.5 * u)

    # Full E(3) invariance: both proper rotation (det=+1) and improper reflection (det=-1) + translation
    rot_proper = _rotation_matrix(0.73, -1.12, 0.41)
    rot_improper = -_rotation_matrix(-0.54, 0.89, -1.27)
    translation = np.array([4.25, -7.8, 3.15], dtype=np.float64)

    for q_mat in (rot_proper, rot_improper):
        pos_e3 = pos @ q_mat.T + translation
        u_e3 = (u.reshape(-1, 3) @ q_mat.T).ravel()
        v_e3 = (v.reshape(-1, 3) @ q_mat.T).ravel()

        metric_e3 = PullbackMetric(
            plan,
            pos_e3,
            atomic_numbers=sp,
            remove_translation=True,
            damping=0.0,
        )
        assert math.isclose(metric_e3.eff_damping, metric.eff_damping, rel_tol=1e-10, abs_tol=1e-12)
        assert metric_e3.oas_rho is not None
        assert math.isclose(metric_e3.oas_rho, metric.oas_rho, rel_tol=1e-10, abs_tol=1e-12)
        assert math.isclose(metric_e3.trace_gram, metric.trace_gram, rel_tol=1e-10, abs_tol=1e-12)

        nc_u_e3 = metric_e3.normal_curvature(u_e3)
        nc_v_e3 = metric_e3.normal_curvature(v_e3)
        sc_e3 = metric_e3.sectional_curvature(u_e3, v_e3)

        assert math.isclose(nc_u_e3["kappa_normal"], nc_u["kappa_normal"], rel_tol=1e-9, abs_tol=1e-10)
        assert math.isclose(nc_v_e3["kappa_normal"], nc_v["kappa_normal"], rel_tol=1e-9, abs_tol=1e-10)
        assert math.isclose(
            nc_v_e3["geodesic_acceleration_ratio"],
            nc_v["geodesic_acceleration_ratio"],
            rel_tol=1e-9,
            abs_tol=1e-10,
        )
        assert math.isclose(
            sc_e3["sectional_curvature"],
            sc["sectional_curvature"],
            rel_tol=1e-9,
            abs_tol=1e-10,
        )
        assert math.isclose(sc_e3["riemann_u_v_v_u"], sc["riemann_u_v_v_u"], rel_tol=1e-9, abs_tol=1e-10)
        assert math.isclose(sc_e3["area_sq"], sc["area_sq"], rel_tol=1e-10, abs_tol=1e-12)

        # Equivariance of Christoffel vector
        gamma = metric.levi_civita_christoffel(u, v)
        gamma_e3 = metric_e3.levi_civita_christoffel(u_e3, v_e3)
        np.testing.assert_allclose(
            gamma_e3,
            (gamma.reshape(-1, 3) @ q_mat.T).ravel(),
            rtol=1e-9,
            atol=1e-10,
        )


def test_pullback_metric_constraints_and_certified_weighted_gram() -> None:
    pos = np.array(
        [
            [0.0, 0.0, 0.0],
            [1.3, 0.1, -0.2],
            [0.3, 1.4, 0.5],
            [-0.8, 0.7, 1.1],
        ],
        dtype=np.float64,
    )
    plan = Plan.soap(cutoff=4.0, n_max=3, l_max=2, pooling="system_mean")
    frozen = np.zeros(12, dtype=np.bool_)
    frozen[11] = True  # freeze z on atom 3

    metric_cert = PullbackMetric(
        plan,
        pos,
        frozen_mask=frozen,
        rigid_group_labels=[0, 0, 0, 1],
        remove_translation=True,
        damping=0.0,
        certified_gram=True,
    )
    metric_std = PullbackMetric(
        plan,
        pos,
        frozen_mask=frozen,
        rigid_group_labels=[0, 0, 0, 1],
        remove_translation=True,
        damping=0.0,
        certified_gram=False,
    )
    # 12 DOF - 3 rigid triangle bonds - 3 translations - 1 frozen coord = 5
    assert metric_cert.free_dim == 5
    assert metric_cert.gram_abs_bound is not None
    assert metric_cert.gram_abs_bound.shape == (5, 5)
    assert np.all(metric_cert.gram_abs_bound >= 0.0)
    assert math.isclose(metric_cert.eff_damping, metric_std.eff_damping, rel_tol=1e-12, abs_tol=1e-14)

    v = np.linspace(-0.3, 0.3, 12)
    v_h = metric_cert.project_horizontal(v)
    assert v_h[11] == 0.0
    retr = metric_cert.geodesic_retraction(v)
    assert retr["step"][11] == 0.0
    assert retr["christoffel"][11] == 0.0

    # Standalone certified_weighted_gram (with explicit weights and default uniform weights)
    _, jac = plan.eval_jacobian(pos)
    weights = np.linspace(0.5, 2.0, jac.shape[0])
    gram, abs_bound, moduli = certified_weighted_gram(jac, weights)
    assert gram.shape == (12, 12)
    assert abs_bound.shape == (12, 12)
    assert isinstance(moduli, int) and moduli > 0
    assert np.all(np.isfinite(gram)) and np.all(np.isfinite(abs_bound))
    assert np.all(abs_bound >= 0.0)
    np.testing.assert_array_equal(gram, gram.T)

    gram_ref = (jac.T * weights) @ jac
    diff = np.abs(gram - gram_ref)
    tol = np.maximum(abs_bound, 1e-12 * np.maximum(np.abs(gram_ref), 1.0))
    assert np.all(diff <= tol)

    # Default weights=None matches uniform ones
    gram_unif, bound_unif, moduli_unif = certified_weighted_gram(jac)
    gram_ones, _, _ = certified_weighted_gram(jac, np.ones(jac.shape[0], dtype=np.float64))
    assert moduli_unif > 0 and bound_unif.shape == (12, 12)
    np.testing.assert_allclose(gram_unif, gram_ones, rtol=1e-14, atol=1e-14)

    # Non-positive weight fails cleanly
    bad_w = weights.copy()
    bad_w[0] = 0.0
    with pytest.raises(ValueError):
        certified_weighted_gram(jac, bad_w)


@pytest.mark.parametrize("family", ["soap", "ace", "morse", "invdist", "steinhardt"])
def test_pullback_metric_adaptive_retract_basis_ricci_and_scalar_curvature(family: str) -> None:
    eps = float(np.finfo(np.float64).eps)
    tol_dual = math.ldexp(eps, 12)
    tol_solve = math.ldexp(eps, 16)
    tol_e3 = math.ldexp(eps, 24)

    pos = np.array(
        [
            [0.0, 0.0, 0.0],
            [1.34, 0.11, -0.07],
            [-0.43, 1.39, 0.29],
            [0.26, -0.54, 1.46],
        ],
        dtype=np.float64,
    )
    species = np.array([6, 7, 1, 1], dtype=np.uint32)

    if family == "soap":
        plan = Plan.soap(
            cutoff=4.0,
            n_max=3,
            l_max=2,
            sigma=0.35,
            species=[1, 6, 7],
            pooling="system_mean",
            normalize="contractive_l2",
        )
        sp: np.ndarray | None = species
    elif family == "ace":
        plan = Plan.ace(
            cutoff=4.0,
            n_max=3,
            l_max=2,
            sigma=0.4,
            radial_basis="chebyshev",
            species=[1, 6, 7],
            pooling="system_mean",
        )
        sp = species
    elif family == "morse":
        plan = Plan.morse(alpha=1.7, r0=1.5, beta=0.01)
        sp = None
    elif family == "invdist":
        plan = Plan.invdist(eps=1e-12)
        sp = None
    elif family == "steinhardt":
        plan = Plan.steinhardt(
            cutoff=2.8,
            l_values=[4, 6],
            averaged_qbar=False,
            pooling="per_atom",
            smoothing="polynomial_c2",
            smoothing_width=1.0,
        )
        sp = None
    else:
        raise AssertionError(family)

    u = _center_tangent(
        np.array([0.14, -0.22, 0.09, -0.18, 0.31, -0.11, 0.25, -0.07, 0.16, -0.21, -0.02, -0.14])
    )
    v = _center_tangent(
        np.array([-0.09, 0.17, -0.24, 0.23, -0.13, 0.19, -0.16, 0.28, -0.05, 0.02, -0.32, 0.10])
    )

    metric = plan.pullback_metric(
        pos,
        atomic_numbers=sp,
        remove_translation=True,
        damping=0.0,
    )
    k_free = metric.free_dim
    n_dof = metric.n_dof
    assert k_free == 9 and n_dof == 12

    # 1. Exact G_lambda-orthonormal horizontal basis
    basis = metric.metric_orthonormal_basis()
    assert basis.shape == (k_free, n_dof)
    assert np.all(np.isfinite(basis))
    for a in range(k_free):
        net_t = basis[a].reshape(-1, 3).sum(axis=0)
        assert np.all(np.abs(net_t) <= tol_solve)
        for b in range(k_free):
            target = 1.0 if a == b else 0.0
            ip = metric.metric_inner(basis[a], basis[b])
            assert abs(ip - target) <= tol_solve

    # 2. Intrinsic Ricci curvature
    ric_u = metric.ricci_curvature(u)
    assert set(ric_u.keys()) >= {
        "ricci_uu",
        "tangent_metric_norm",
        "normalized_ricci",
        "mean_curvature_norm",
    }
    u_norm = metric.metric_norm(u)
    assert abs(ric_u["tangent_metric_norm"] - u_norm) <= tol_dual * (1.0 + u_norm)
    assert ric_u["mean_curvature_norm"] >= 0.0 and math.isfinite(ric_u["mean_curvature_norm"])
    expected_norm_ric = ric_u["ricci_uu"] / (u_norm * u_norm)
    assert abs(ric_u["normalized_ricci"] - expected_norm_ric) <= tol_solve * (
        1.0 + abs(ric_u["normalized_ricci"])
    )

    ric_2u = metric.ricci_curvature(2.0 * u)
    assert abs(ric_2u["ricci_uu"] - 4.0 * ric_u["ricci_uu"]) <= tol_solve * (
        1.0 + abs(ric_2u["ricci_uu"])
    )
    assert abs(ric_2u["normalized_ricci"] - ric_u["normalized_ricci"]) <= tol_solve * (
        1.0 + abs(ric_u["normalized_ricci"])
    )

    ric_zero = metric.ricci_curvature(np.zeros(n_dof, dtype=np.float64))
    assert ric_zero["ricci_uu"] == 0.0
    assert ric_zero["normalized_ricci"] == 0.0
    assert ric_zero["tangent_metric_norm"] == 0.0

    # 3. Intrinsic scalar curvature & exact Gauss trace identity sum_a Ric(e_a, e_a) == S(x)
    scal = metric.scalar_curvature()
    assert set(scal.keys()) >= {
        "scalar_curvature",
        "mean_curvature_norm",
        "frobenius_ii_sq",
        "mean_sectional_curvature",
        "free_dim",
    }
    assert scal["free_dim"] == k_free
    assert scal["mean_curvature_norm"] >= 0.0 and scal["frobenius_ii_sq"] >= 0.0
    assert abs(ric_u["mean_curvature_norm"] - scal["mean_curvature_norm"]) <= tol_solve * (
        1.0 + scal["mean_curvature_norm"]
    )
    gauss_rhs = scal["mean_curvature_norm"] ** 2 - scal["frobenius_ii_sq"]
    assert abs(gauss_rhs - scal["scalar_curvature"]) <= tol_solve * (
        1.0 + abs(scal["scalar_curvature"]) + scal["frobenius_ii_sq"]
    )
    expected_mean_k = scal["scalar_curvature"] / float(k_free * (k_free - 1))
    assert abs(scal["mean_sectional_curvature"] - expected_mean_k) <= tol_dual * (
        1.0 + abs(scal["mean_sectional_curvature"])
    )

    ric_trace = sum(metric.ricci_curvature(basis[a])["ricci_uu"] for a in range(k_free))
    assert abs(ric_trace - scal["scalar_curvature"]) <= tol_solve * (
        1.0 + abs(scal["scalar_curvature"]) + scal["frobenius_ii_sq"]
    )

    # 4. Curvature-adaptive geodesic retraction: unclipped, clipped, zero velocity
    nc_v = metric.normal_curvature(v)
    norm_v = metric.metric_norm(v)
    rate = max(nc_v["kappa_normal"] * norm_v, 0.5 * nc_v["geodesic_acceleration_ratio"])
    oas_flat = metric.oas_rho is not None and metric.oas_rho >= 1.0 - tol_dual
    if oas_flat:
        assert rate <= tol_solve
        adap_flat = metric.curvature_adaptive_retract(v)
        assert abs(adap_flat["step_scale"] - 1.0) <= tol_dual
        assert adap_flat["clipped_by_curvature"] is False
        assert abs(adap_flat["kappa_normal"]) <= tol_solve
        assert math.isinf(adap_flat["curvature_radius"]) and adap_flat["curvature_radius"] > 0.0
        np.testing.assert_allclose(adap_flat["step"], v, rtol=tol_solve, atol=tol_solve)

        adap_damping = 0.25
        adap_metric = plan.pullback_metric(
            pos,
            atomic_numbers=sp,
            remove_translation=True,
            damping=adap_damping,
        )
        nc_v = adap_metric.normal_curvature(v)
        norm_v = adap_metric.metric_norm(v)
        rate = max(nc_v["kappa_normal"] * norm_v, 0.5 * nc_v["geodesic_acceleration_ratio"])
    else:
        adap_damping = 0.0
        adap_metric = metric

    assert rate > eps

    v_small = (0.25 / (1.0 + rate)) * v
    adap_small = adap_metric.curvature_adaptive_retract(v_small)
    plain_small = adap_metric.geodesic_retraction(v_small)
    assert set(adap_small.keys()) >= {
        "displacement",
        "step",
        "retracted_positions",
        "step_scale",
        "clipped_by_curvature",
        "kappa_normal",
        "curvature_radius",
        "velocity_metric_norm",
        "acceleration_metric_norm",
        "acceleration_ratio",
    }
    np.testing.assert_array_equal(adap_small["displacement"], adap_small["step"])
    assert abs(adap_small["step_scale"] - 1.0) <= tol_dual
    assert adap_small["clipped_by_curvature"] is False
    np.testing.assert_allclose(adap_small["step"], plain_small["step"], rtol=tol_solve, atol=tol_solve)

    v_large = (4.0 / rate) * v
    adap_large = adap_metric.curvature_adaptive_retract(v_large)
    assert adap_large["clipped_by_curvature"] is True
    assert 0.0 < adap_large["step_scale"] < 1.0
    assert abs(adap_large["step_scale"] - 0.25) <= tol_solve
    assert adap_large["kappa_normal"] * adap_large["velocity_metric_norm"] <= 1.0 + tol_solve
    assert adap_large["acceleration_ratio"] <= 2.0 + tol_solve
    np.testing.assert_array_equal(adap_large["displacement"], adap_large["step"])
    np.testing.assert_allclose(
        adap_large["retracted_positions"],
        pos + adap_large["step"].reshape(-1, 3),
        rtol=tol_dual,
        atol=tol_dual,
    )
    plain_scaled = adap_metric.geodesic_retraction(adap_large["step_scale"] * v_large)
    step_ref_scale = 1.0 + float(np.linalg.norm(adap_large["horizontal_velocity"]))
    np.testing.assert_allclose(
        adap_large["step"],
        plain_scaled["step"],
        rtol=tol_solve,
        atol=tol_solve * step_ref_scale,
    )

    adap_zero = adap_metric.curvature_adaptive_retract(np.zeros(n_dof, dtype=np.float64))
    assert abs(adap_zero["step_scale"] - 1.0) <= tol_dual
    assert adap_zero["clipped_by_curvature"] is False
    assert math.isinf(adap_zero["curvature_radius"]) and adap_zero["curvature_radius"] > 0.0
    np.testing.assert_array_equal(adap_zero["step"], np.zeros(n_dof, dtype=np.float64))

    # 5. Full E(3) invariance (proper rotation det=+1 and reflection det=-1 + translation)
    rot_proper = _rotation_matrix(0.73, -1.12, 0.41)
    rot_improper = -_rotation_matrix(-0.54, 0.89, -1.27)
    translation = np.array([4.25, -7.8, 3.15], dtype=np.float64)

    for q_mat in (rot_proper, rot_improper):
        pos_e3 = pos @ q_mat.T + translation
        u_e3 = (u.reshape(-1, 3) @ q_mat.T).ravel()
        v_large_e3 = (v_large.reshape(-1, 3) @ q_mat.T).ravel()

        metric_e3 = PullbackMetric(
            plan,
            pos_e3,
            atomic_numbers=sp,
            remove_translation=True,
            damping=0.0,
        )
        adap_metric_e3 = (
            PullbackMetric(
                plan,
                pos_e3,
                atomic_numbers=sp,
                remove_translation=True,
                damping=adap_damping,
            )
            if oas_flat
            else metric_e3
        )
        ric_e3 = metric_e3.ricci_curvature(u_e3)
        scal_e3 = metric_e3.scalar_curvature()
        adap_e3 = adap_metric_e3.curvature_adaptive_retract(v_large_e3)

        assert abs(ric_e3["ricci_uu"] - ric_u["ricci_uu"]) <= tol_e3 * (
            1.0 + abs(ric_u["ricci_uu"]) + scal["frobenius_ii_sq"]
        )
        assert abs(ric_e3["normalized_ricci"] - ric_u["normalized_ricci"]) <= tol_e3 * (
            1.0 + abs(ric_u["normalized_ricci"]) + scal["frobenius_ii_sq"]
        )
        assert abs(ric_e3["mean_curvature_norm"] - ric_u["mean_curvature_norm"]) <= tol_e3 * (
            1.0 + ric_u["mean_curvature_norm"]
        )
        assert scal_e3["free_dim"] == scal["free_dim"]
        assert abs(scal_e3["scalar_curvature"] - scal["scalar_curvature"]) <= tol_e3 * (
            1.0 + abs(scal["scalar_curvature"]) + scal["frobenius_ii_sq"]
        )
        assert abs(scal_e3["frobenius_ii_sq"] - scal["frobenius_ii_sq"]) <= tol_e3 * (
            1.0 + scal["frobenius_ii_sq"]
        )
        assert abs(
            scal_e3["mean_sectional_curvature"] - scal["mean_sectional_curvature"]
        ) <= tol_e3 * (1.0 + abs(scal["mean_sectional_curvature"]) + scal["frobenius_ii_sq"])

        assert adap_e3["clipped_by_curvature"] == adap_large["clipped_by_curvature"]
        assert abs(adap_e3["step_scale"] - adap_large["step_scale"]) <= tol_e3 * (
            1.0 + adap_large["step_scale"]
        )
        assert abs(adap_e3["kappa_normal"] - adap_large["kappa_normal"]) <= tol_e3 * (
            1.0 + adap_large["kappa_normal"]
        )
        assert abs(adap_e3["acceleration_ratio"] - adap_large["acceleration_ratio"]) <= tol_e3 * (
            1.0 + adap_large["acceleration_ratio"]
        )
        expected_step_e3 = (adap_large["step"].reshape(-1, 3) @ q_mat.T).ravel()
        e3_step_scale = 1.0 + float(np.linalg.norm(adap_large["step"]))
        np.testing.assert_allclose(
            adap_e3["step"], expected_step_e3, rtol=tol_e3, atol=tol_e3 * e3_step_scale
        )


def test_pullback_metric_curvature_low_dim_edge_cases() -> None:
    pos = np.array(
        [
            [0.0, 0.0, 0.0],
            [1.3, 0.1, -0.2],
            [0.3, 1.4, 0.5],
        ],
        dtype=np.float64,
    )
    plan = Plan.morse(alpha=1.6, r0=1.5, beta=0.02)
    n_dof = 9
    u = np.linspace(-0.2, 0.2, n_dof, dtype=np.float64)

    # free_dim == 0 (all coordinates frozen)
    frozen_all = np.ones(n_dof, dtype=np.bool_)
    m0 = PullbackMetric(plan, pos, frozen_mask=frozen_all, remove_translation=False, damping=0.1)
    assert m0.free_dim == 0
    assert m0.metric_orthonormal_basis().shape == (0, n_dof)
    sc0 = m0.scalar_curvature()
    assert sc0["free_dim"] == 0 and sc0["scalar_curvature"] == 0.0
    assert sc0["mean_sectional_curvature"] == 0.0
    ric0 = m0.ricci_curvature(u)
    assert ric0["ricci_uu"] == 0.0 and ric0["normalized_ricci"] == 0.0
    adap0 = m0.curvature_adaptive_retract(u)
    assert adap0["step_scale"] == 1.0 and adap0["clipped_by_curvature"] is False
    np.testing.assert_array_equal(adap0["step"], np.zeros(n_dof, dtype=np.float64))

    # free_dim == 1 (only 1 free coordinate -> intrinsic curvature identically 0)
    frozen_k1 = np.ones(n_dof, dtype=np.bool_)
    frozen_k1[0] = False
    m1 = PullbackMetric(plan, pos, frozen_mask=frozen_k1, remove_translation=False, damping=0.1)
    assert m1.free_dim == 1
    b1 = m1.metric_orthonormal_basis()
    assert b1.shape == (1, n_dof)
    assert abs(m1.metric_inner(b1[0], b1[0]) - 1.0) <= math.ldexp(float(np.finfo(np.float64).eps), 16)
    sc1 = m1.scalar_curvature()
    assert sc1["free_dim"] == 1 and sc1["scalar_curvature"] == 0.0
    assert sc1["mean_sectional_curvature"] == 0.0
    ric1 = m1.ricci_curvature(u)
    assert ric1["ricci_uu"] == 0.0 and ric1["normalized_ricci"] == 0.0

