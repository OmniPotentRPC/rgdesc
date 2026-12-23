"""Comprehensive pytest suite for rgdesc Python bindings."""

from __future__ import annotations

from importlib.metadata import version as pkg_version
import json
import math

import numpy as np
import pytest

import rgdesc
from rgdesc import (
    Plan,
    active_atoms,
    eval_atoms,
    fast_matmul,
    from_ase,
    is_enzyme_enabled,
    pullback,
    to_dlpack,
)


def _rotation_matrix(theta: float, phi: float) -> np.ndarray:
    rz = np.array(
        [
            [math.cos(theta), -math.sin(theta), 0.0],
            [math.sin(theta), math.cos(theta), 0.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    rx = np.array(
        [
            [1.0, 0.0, 0.0],
            [0.0, math.cos(phi), -math.sin(phi)],
            [0.0, math.sin(phi), math.cos(phi)],
        ],
        dtype=np.float64,
    )
    return rx @ rz


def _central_fd_jacobian(
    plan: Plan,
    positions: np.ndarray,
    atomic_numbers: np.ndarray | None = None,
    cell: np.ndarray | None = None,
    pbc: tuple[bool, bool, bool] | None = None,
    moving_mask: np.ndarray | None = None,
    h: float = 1e-6,
) -> np.ndarray:
    v0 = plan.eval(positions, atomic_numbers, cell, pbc, moving_mask)
    if moving_mask is None:
        mov_indices = list(range(len(positions)))
    else:
        mov_indices = [i for i, m in enumerate(moving_mask) if m]
    jac_fd = np.zeros((len(v0), 3 * len(mov_indices)), dtype=np.float64)
    for slot, atom in enumerate(mov_indices):
        for axis in range(3):
            pp = positions.copy()
            pm = positions.copy()
            pp[atom, axis] += h
            pm[atom, axis] -= h
            vp = plan.eval(pp, atomic_numbers, cell, pbc, moving_mask)
            vm = plan.eval(pm, atomic_numbers, cell, pbc, moving_mask)
            jac_fd[:, 3 * slot + axis] = (vp - vm) / (2.0 * h)
    return jac_fd


def test_version_and_enzyme_flag() -> None:
    assert rgdesc.__version__ == pkg_version("rgdesc")
    assert isinstance(is_enzyme_enabled(), bool)


def test_soap_invariance_schema_and_fd_jacobian() -> None:
    pos = np.array(
        [
            [0.0, 0.0, 0.0],
            [1.15, 0.05, -0.02],
            [-1.06, 0.12, 0.08],
        ],
        dtype=np.float64,
    )
    species = np.array([6, 7, 1], dtype=np.uint32)

    plan = Plan.soap(
        cutoff=4.0,
        n_max=4,
        l_max=3,
        sigma=0.35,
        species=[1, 6, 7],
        pooling="system_mean",
        normalize="contractive_l2",
    )
    # Digest is deterministic and invariant to species input ordering
    plan_reordered = Plan.soap(
        cutoff=4.0,
        n_max=4,
        l_max=3,
        sigma=0.35,
        species=[7, 1, 6],
        pooling="system_mean",
        normalize="contractive_l2",
    )
    assert len(plan.digest_hex()) == 64
    assert plan.digest_hex() == plan_reordered.digest_hex()
    schema = json.loads(plan.schema_json())
    assert schema["family"] == "soap"
    assert schema["species_vocab"] == [1, 6, 7]

    v0, jac = plan.eval_jacobian(pos, atomic_numbers=species)
    assert v0.ndim == 1
    assert jac.shape == (v0.shape[0], 9)

    # Translation invariance
    vt = plan.eval(pos + np.array([3.7, -2.1, 9.4]), atomic_numbers=species)
    np.testing.assert_allclose(v0, vt, atol=1e-12)

    # SO(3) rotation invariance
    rot = _rotation_matrix(0.87, -1.23)
    vr = plan.eval(pos @ rot.T, atomic_numbers=species)
    np.testing.assert_allclose(v0, vr, atol=1e-11)

    # Central finite-difference Jacobian parity < 1e-6
    jac_fd = _central_fd_jacobian(plan, pos, atomic_numbers=species)
    np.testing.assert_allclose(jac, jac_fd, rtol=1e-6, atol=1e-6)


def test_soap_periodic_triclinic_moving_mask_and_auto_scale() -> None:
    pos = np.array(
        [
            [0.3, 0.4, 0.2],
            [1.8, 0.5, 0.4],
            [0.9, 1.9, 0.7],
            [2.4, 1.7, 2.1],
        ],
        dtype=np.float64,
    )
    cell = np.array(
        [
            [4.5, 0.0, 0.0],
            [0.6, 4.3, 0.0],
            [0.2, 0.3, 4.4],
        ],
        dtype=np.float64,
    )
    mask = np.array([True, True, False, True], dtype=np.bool_)

    plan = Plan.soap(
        cutoff=3.5,
        n_max=3,
        l_max=2,
        sigma=0.4,
        radial_basis="chebyshev",
        smoothing="polynomial_c2",
        smoothing_width=0.6,
        pooling="system_mean",
    )
    v0, jac = plan.eval_jacobian(pos, cell=cell, pbc=(True, True, True), moving_mask=mask)
    assert jac.shape == (len(v0), 9)
    jac_fd = _central_fd_jacobian(plan, pos, cell=cell, pbc=(True, True, True), moving_mask=mask)
    np.testing.assert_allclose(jac, jac_fd, rtol=1e-6, atol=1e-6)

    # Auto-scale SOAP is homothetically scale-invariant
    auto_plan = Plan.soap(
        cutoff=3.0,
        n_max=4,
        l_max=3,
        radial_basis="chebyshev",
        pooling="system_mean",
        normalize="l2",
        auto_scale=True,
    )
    v1 = auto_plan.eval(pos)
    v2 = auto_plan.eval(pos * 2.5)
    np.testing.assert_allclose(v1, v2, atol=1e-11)


@pytest.mark.parametrize("normalize", ["none", "l2", "contractive_l2"])
@pytest.mark.parametrize("periodic", [False, True])
def test_eval_sparse_fills_the_dense_jacobian(normalize: str, periodic: bool) -> None:
    # The second atom is frozen, and the last one is out of range of all others.
    pos = np.array(
        [[0.0, 0.0, 0.0], [1.15, 0.05, -0.02], [-1.06, 0.12, 0.08], [0.0, 9.0, 0.0]],
        dtype=np.float64,
    )
    species = np.array([6, 7, 1, 8], dtype=np.uint32)
    mask = np.array([True, False, True, True])
    system = {
        "atomic_numbers": species,
        "cell": np.diag([3.0, 18.0, 18.0]) if periodic else None,
        "pbc": (True, False, False) if periodic else None,
        "moving_mask": mask,
    }

    def soap(pooling: str) -> Plan:
        return Plan.soap(
            cutoff=3.5, n_max=3, l_max=2, species=[1, 6, 7, 8], pooling=pooling, normalize=normalize
        )

    sparse = soap("system_mean").eval_sparse(pos, **system)
    values, jac = soap("per_atom").eval_jacobian(pos, **system)

    n, d = sparse.features.shape
    assert (n, d * n) == (len(pos), len(values))
    np.testing.assert_array_equal(sparse.features.ravel(), values)
    np.testing.assert_array_equal(sparse.center_indices, np.arange(n))
    np.testing.assert_array_equal(sparse.center_species, species)
    np.testing.assert_array_equal(sparse.support_offsets, [0, 2, 4, 6, 7])
    np.testing.assert_array_equal(sparse.support, [0, 1, 0, 1, 0, 1, 2])
    for index in (sparse.center_indices, sparse.support_offsets, sparse.support):
        assert index.dtype == np.intp

    dense = np.zeros((n, d, int(mask.sum()), 3))
    centers = np.repeat(np.arange(n), np.diff(sparse.support_offsets))
    dense[centers, :, sparse.support] = sparse.blocks.transpose(0, 2, 1)
    np.testing.assert_array_equal(dense.reshape(jac.shape), jac)


def test_eval_sparse_without_atoms_and_for_other_families() -> None:
    empty = Plan.soap(n_max=3, l_max=2).eval_sparse(np.zeros((0, 3)))
    assert empty.features.shape[0] == 0
    assert empty.blocks.shape == (0, 3, empty.features.shape[1])
    np.testing.assert_array_equal(empty.support_offsets, [0])

    with pytest.raises(ValueError, match="morse_pair.*sparse environments"):
        Plan.morse().eval_sparse(np.eye(3))


def test_ace_so3_and_fd_jacobian() -> None:
    pos = np.array(
        [
            [0.0, 0.0, 0.0],
            [1.3, 0.2, -0.1],
            [-0.4, 1.4, 0.5],
            [0.2, -0.6, 1.5],
        ],
        dtype=np.float64,
    )
    plan = Plan.ace(
        cutoff=3.5,
        n_max=3,
        l_max=3,
        sigma=0.4,
        radial_basis="chebyshev",
        pooling="system_mean",
    )
    v0, jac = plan.eval_jacobian(pos)
    rot = _rotation_matrix(1.11, -0.63)
    vr = plan.eval(pos @ rot.T)
    np.testing.assert_allclose(v0, vr, rtol=1e-10, atol=1e-10)

    jac_fd = _central_fd_jacobian(plan, pos)
    np.testing.assert_allclose(jac, jac_fd, rtol=1e-6, atol=1e-6)


def test_invdist_and_morse_fd_jacobians() -> None:
    pos = np.array(
        [
            [0.0, 0.0, 0.0],
            [1.4, 0.2, -0.1],
            [0.5, 1.6, 0.7],
            [-1.1, 0.8, 0.9],
        ],
        dtype=np.float64,
    )
    mask = np.array([True, True, True, False], dtype=np.bool_)

    invd = Plan.invdist()
    v_inv, j_inv = invd.eval_jacobian(pos, moving_mask=mask)
    assert len(v_inv) == 6  # 3 MM + 3 MF
    assert j_inv.shape == (6, 9)
    j_inv_fd = _central_fd_jacobian(invd, pos, moving_mask=mask)
    np.testing.assert_allclose(j_inv, j_inv_fd, rtol=1e-6, atol=1e-6)

    morse = Plan.morse(alpha=1.7, r0=1.5, beta=0.01)
    v_m, j_m = morse.eval_jacobian(pos, moving_mask=mask)
    assert len(v_m) == 6  # C(4, 2)
    assert j_m.shape == (6, 9)
    j_m_fd = _central_fd_jacobian(morse, pos, moving_mask=mask)
    np.testing.assert_allclose(j_m, j_m_fd, rtol=1e-6, atol=1e-6)


@pytest.mark.parametrize("averaged_qbar", [False, True])
def test_steinhardt_ql_and_qbar_fd_jacobian(averaged_qbar: bool) -> None:
    pos = np.array(
        [
            [0.0, 0.0, 0.0],
            [1.1, 0.1, -0.2],
            [-0.9, 0.8, 0.3],
            [0.2, -1.0, 0.7],
            [0.4, 0.5, -1.1],
        ],
        dtype=np.float64,
    )
    plan = Plan.steinhardt(
        cutoff=2.5,
        l_values=[4, 6],
        averaged_qbar=averaged_qbar,
        pooling="system_mean",
        smoothing_width=0.6,
    )
    v0, jac = plan.eval_jacobian(pos)
    assert v0.shape == (2,)
    assert jac.shape == (2, 15)
    jac_fd = _central_fd_jacobian(plan, pos)
    np.testing.assert_allclose(jac, jac_fd, rtol=1e-6, atol=1e-6)


def test_jvp_vjp_adjoint_identity() -> None:
    pos = np.array(
        [
            [0.0, 0.0, 0.0],
            [1.15, 0.12, -0.05],
            [-0.95, 0.78, 0.33],
            [0.42, -1.04, 0.89],
        ],
        dtype=np.float64,
    )
    species = np.array([6, 7, 1, 1], dtype=np.uint32)
    v = np.array(
        [0.13, -0.27, 0.41, -0.09, 0.22, -0.31, 0.07, 0.19, -0.11, -0.23, 0.05, 0.17],
        dtype=np.float64,
    )

    plans = [
        Plan.soap(
            cutoff=4.0,
            n_max=4,
            l_max=3,
            species=[1, 6, 7],
            pooling="system_mean",
            normalize="contractive_l2",
        ),
        Plan.ace(
            cutoff=4.0,
            n_max=3,
            l_max=3,
            radial_basis="chebyshev",
            species=[1, 6, 7],
            pooling="system_mean",
        ),
        Plan.steinhardt(
            cutoff=3.0,
            l_values=[4, 6],
            averaged_qbar=True,
            pooling="system_mean",
            smoothing_width=0.5,
        ),
        Plan.invdist(),
        Plan.morse(alpha=1.6, r0=1.4),
    ]

    for plan in plans:
        val, jac = plan.eval_jacobian(pos, atomic_numbers=species)
        u = np.sin(0.37 * np.arange(len(val), dtype=np.float64))
        jv = plan.jvp(pos, v, atomic_numbers=species)
        jtu = plan.vjp(pos, u, atomic_numbers=species)

        # Consistency with dense Jacobian
        np.testing.assert_allclose(jv, jac @ v, rtol=1e-11, atol=1e-11)
        np.testing.assert_allclose(jtu, jac.T @ u, rtol=1e-11, atol=1e-11)

        # Adjoint identity: <Jv, u> == <v, J^T u> to < 1e-11
        lhs = float(np.dot(jv, u))
        rhs = float(np.dot(v, jtu))
        assert abs(lhs - rhs) < 1e-11 * (1.0 + abs(lhs))


def test_from_capnp_round_trip() -> None:
    pos = np.array(
        [
            [0.0, 0.0, 0.0],
            [1.15, 0.0, 0.0],
            [-1.06, 0.1, 0.0],
        ],
        dtype=np.float64,
    )
    species = np.array([6, 7, 1], dtype=np.uint32)

    p_ref = Plan.soap(
        cutoff=4.5,
        n_max=4,
        l_max=3,
        sigma=0.35,
        smoothing_width=0.6,
        pooling="system_mean",
        normalize="contractive_l2",
        species=[1, 6, 7],
    )
    wire = p_ref.to_capnp()
    assert isinstance(wire, bytes) and len(wire) > 0
    p_rt = Plan.from_capnp(wire)
    assert p_rt.digest_hex() == p_ref.digest_hex()
    np.testing.assert_allclose(
        p_rt.eval(pos, atomic_numbers=species),
        p_ref.eval(pos, atomic_numbers=species),
        atol=1e-14,
    )

    p_morse = Plan.morse(alpha=2.0, r0=1.4, beta=0.02)
    p_morse_rt = Plan.from_capnp(p_morse.to_capnp())
    assert p_morse_rt.digest_hex() == p_morse.digest_hex()
    np.testing.assert_allclose(p_morse_rt.eval(pos), p_morse.eval(pos), atol=1e-14)


def test_pullback_constraints_and_clipping() -> None:
    jac = np.array(
        [
            [1.0, 0.0, 0.0, -1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0, -1.0, 0.0],
        ],
        dtype=np.float64,
    )
    desired = np.array([0.4, -0.2], dtype=np.float64)
    frozen_dof = np.array([False, False, True, False, False, True], dtype=np.bool_)

    step, residual, clipped = pullback(
        jac,
        desired,
        frozen_mask=frozen_dof,
        remove_translation=True,
        damping=1e-4,
        trust_radius=10.0,
        length_scale=1.0,
    )
    assert not clipped
    assert step[2] == 0.0 and step[5] == 0.0
    assert abs(step[0] + step[3]) < 1e-12
    assert abs(step[1] + step[4]) < 1e-12
    assert residual < 1e-3

    # Trust radius clipping engages for small trust_radius
    step_clipped, _, is_clipped = pullback(
        jac,
        desired,
        remove_translation=True,
        damping=1e-4,
        trust_radius=0.05,
        length_scale=1.0,
    )
    assert is_clipped
    np.testing.assert_allclose(np.linalg.norm(step_clipped), 0.05, atol=1e-12)

    # Atom-level frozen_mask (length N = n_dof // 3)
    step_atom_frozen, _, _ = pullback(
        jac,
        desired,
        frozen_mask=np.array([True, False], dtype=np.bool_),
        remove_translation=False,
        damping=1e-4,
        trust_radius=10.0,
    )
    np.testing.assert_allclose(step_atom_frozen[:3], 0.0, atol=1e-15)

    # Parameter-free OAS ridge (damping == 0.0) is finite and scale-invariant
    step_oas, res_oas, _ = pullback(
        jac,
        desired,
        remove_translation=True,
        damping=0.0,
        trust_radius=10.0,
    )
    step_oas_scaled, _, _ = pullback(
        10.0 * jac,
        10.0 * desired,
        remove_translation=True,
        damping=0.0,
        trust_radius=10.0,
    )
    assert np.all(np.isfinite(step_oas)) and math.isfinite(res_oas)
    np.testing.assert_allclose(step_oas, step_oas_scaled, rtol=1e-11, atol=1e-11)


def test_active_atoms_detection() -> None:
    rng = np.random.default_rng(42)
    n_atoms, dim = 20, 8
    base = rng.normal(size=(n_atoms, dim))
    perturbed = base + rng.normal(scale=1e-3, size=(n_atoms, dim))
    # Strongly perturb atoms 3 and 17
    perturbed[3] += 4.0
    perturbed[17] -= 3.5

    mask, scores = active_atoms(base, perturbed, k_sigma=3.0)
    assert mask.shape == (n_atoms,)
    assert scores.shape == (n_atoms,)
    assert mask.dtype == np.bool_
    assert mask[3] and mask[17]
    assert int(mask.sum()) == 2

    # Single-structure mode (per_atom_b=None)
    bulk = np.zeros((20, 4), dtype=np.float64)
    for i in range(19):
        bulk[i, 0] = 1.0 + i * 1e-3
        bulk[i, 1] = 2.0 - i * 1e-3
    bulk[19, 0] = 5.0
    bulk[19, 1] = 6.0
    mask_single, scores_single = active_atoms(bulk, k_sigma=3.0)
    assert mask_single[19]
    assert scores_single[19] > 3.0


def test_fast_matmul_strassen_winograd_parity() -> None:
    # Odd dimensions (67 x 53) * (53 x 71) with 10^8 dynamic range across rows/cols
    m, k, n = 67, 53, 71
    i_idx = np.arange(m)[:, None]
    j_k = np.arange(k)[None, :]
    row_scale = np.where(i_idx % 7 == 0, 1e6, 1e-2)
    a = row_scale * np.sin(i_idx * 13.0 + j_k * 7.0)

    k_idx = np.arange(k)[:, None]
    j_n = np.arange(n)[None, :]
    col_scale = np.where(j_n % 5 == 0, 1e-4, 1e3)
    b = col_scale * np.cos(k_idx * 5.0 + j_n * 11.0)

    c_np = a @ b
    c_std = fast_matmul(a, b, strassen=False)
    c_sw = fast_matmul(a, b, strassen=True, crossover=16, max_depth=3, prescale=True)

    np.testing.assert_allclose(c_std, c_np, rtol=1e-12, atol=1e-12)
    rel_err = np.max(np.abs(c_sw - c_std) / np.maximum(np.abs(c_std), 1.0))
    assert rel_err < 1e-11


def test_dlpack_interop() -> None:
    pos = np.array(
        [
            [0.0, 0.0, 0.0],
            [1.2, 0.1, -0.2],
            [-0.8, 1.0, 0.4],
        ],
        dtype=np.float64,
    )
    plan = Plan.soap(cutoff=4.0, n_max=3, l_max=2, pooling="system_mean")
    val, jac = plan.eval_jacobian(pos)

    dlp_val = to_dlpack(val)
    assert hasattr(dlp_val, "__dlpack__")
    assert hasattr(dlp_val, "__dlpack_device__")
    assert dlp_val.__dlpack_device__() == (1, 0)
    val_roundtrip = np.from_dlpack(dlp_val)
    np.testing.assert_array_equal(val_roundtrip, val)
    assert np.shares_memory(val, val_roundtrip)

    dlp_jac = to_dlpack(jac)
    jac_roundtrip = np.from_dlpack(dlp_jac)
    np.testing.assert_array_equal(jac_roundtrip, jac)
    assert np.shares_memory(jac, jac_roundtrip)


def test_ase_atoms_roundtrip() -> None:
    ase = pytest.importorskip("ase")
    atoms = ase.Atoms(
        symbols="OH2",
        positions=[
            [0.0, 0.0, 0.0],
            [0.757, 0.586, 0.0],
            [-0.757, 0.586, 0.0],
        ],
        cell=[8.0, 8.0, 8.0],
        pbc=[True, True, True],
    )
    positions, numbers, cell, pbc = from_ase(atoms)
    assert positions.shape == (3, 3)
    assert numbers.dtype == np.uint32
    assert list(numbers) == [8, 1, 1]
    assert cell is not None and cell.shape == (3, 3)
    assert pbc == (True, True, True)

    plan = Plan.soap(cutoff=3.5, n_max=3, l_max=2, species=[1, 8], pooling="system_mean")
    v_direct = plan.eval(positions, atomic_numbers=numbers, cell=cell, pbc=pbc)
    v_atoms = eval_atoms(plan, atoms)
    np.testing.assert_allclose(v_atoms, v_direct, atol=1e-14)

    v_j, jac = eval_atoms(plan, atoms, with_jacobian=True)
    np.testing.assert_allclose(v_j, v_direct, atol=1e-14)
    assert jac.shape == (len(v_direct), 9)

    # Open molecule (non-periodic) returns cell=None
    mol = ase.Atoms("H2", positions=[[0.0, 0.0, 0.0], [0.74, 0.0, 0.0]])
    _, _, mol_cell, mol_pbc = from_ase(mol)
    assert mol_cell is None
    assert mol_pbc == (False, False, False)
    assert eval_atoms(Plan.invdist(), mol).shape == (1,)
