"""Pure-Rust differentiable atomistic structural descriptors and analytic Jacobians."""

from __future__ import annotations

from enum import IntEnum
import json
from typing import Any, NamedTuple, Sequence

import numpy as np

from . import _rgdesc
from ._rgdesc import PyPlan, PyPullbackMetric

__version__ = "0.4.5"

__all__ = [
    "__version__",
    "CommonNeighbors",
    "DLPackTensor",
    "Plan",
    "PullbackMetric",
    "PyPlan",
    "PyPullbackMetric",
    "RingCensus",
    "SparseEnvironments",
    "StructureClass",
    "TemplateMatches",
    "active_atoms",
    "adaptive_common_neighbor_analysis",
    "certified_weighted_gram",
    "common_neighbor_analysis",
    "eval_atoms",
    "fast_matmul",
    "from_ase",
    "is_enzyme_enabled",
    "polyhedral_template_matching",
    "pullback",
    "ring_census",
    "to_dlpack",
]


def _as_positions(positions: Any) -> np.ndarray:
    arr = np.ascontiguousarray(positions, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] != 3:
        raise ValueError(f"positions must have shape (N, 3), got {arr.shape}")
    return arr


def _as_atomic_numbers(atomic_numbers: Any | None) -> np.ndarray | None:
    if atomic_numbers is None:
        return None
    arr = np.ascontiguousarray(atomic_numbers, dtype=np.uint32)
    if arr.ndim != 1:
        raise ValueError(f"atomic_numbers must be 1D, got shape {arr.shape}")
    return arr


def _resolve_atomic_numbers(
    atomic_numbers: Any | None,
    species: Any | None,
) -> np.ndarray | None:
    if atomic_numbers is not None and species is not None:
        raise ValueError("pass either atomic_numbers or species, not both")
    return _as_atomic_numbers(species if atomic_numbers is None else atomic_numbers)


def _as_cell(cell: Any | None) -> np.ndarray | None:
    if cell is None:
        return None
    arr = np.ascontiguousarray(cell, dtype=np.float64)
    if arr.shape != (3, 3):
        raise ValueError(f"cell must have shape (3, 3), got {arr.shape}")
    return arr


def _as_pbc(pbc: Sequence[bool] | bool | None) -> tuple[bool, bool, bool] | None:
    if pbc is None:
        return None
    if isinstance(pbc, (bool, np.bool_)):
        flag = bool(pbc)
        return (flag, flag, flag)
    if len(pbc) != 3:
        raise ValueError(f"pbc must have length 3, got {len(pbc)}")
    return (bool(pbc[0]), bool(pbc[1]), bool(pbc[2]))


def _as_mask(mask: Any | None) -> np.ndarray | None:
    if mask is None:
        return None
    arr = np.ascontiguousarray(mask, dtype=np.bool_)
    if arr.ndim != 1:
        raise ValueError(f"mask must be 1D, got shape {arr.shape}")
    return arr


def _as_f64_1d(arr: Any) -> np.ndarray:
    out = np.ascontiguousarray(arr, dtype=np.float64)
    if out.ndim != 1:
        raise ValueError(f"expected 1D array, got shape {out.shape}")
    return out


def _as_f64_2d(arr: Any) -> np.ndarray:
    out = np.ascontiguousarray(arr, dtype=np.float64)
    if out.ndim != 2:
        raise ValueError(f"expected 2D array, got shape {out.shape}")
    return out


class SparseEnvironments(NamedTuple):
    """Features of every atom and their derivatives as sparse blocks.

    Centre ``c`` has the blocks ``support_offsets[c]`` to ``support_offsets[c + 1] - 1``.
    ``blocks[b, xyz, f]`` is the derivative of its feature ``f`` with respect to coordinate
    ``xyz`` of the moving atom ``support[b]``. A derivative without a block is zero.
    """

    features: np.ndarray
    """Features, shape ``(n_centers, d_atom)``."""
    center_indices: np.ndarray
    """Index of the atom at each centre, shape ``(n_centers,)``."""
    center_species: np.ndarray
    """Atomic number of each centre, shape ``(n_centers,)``, 0 without atomic numbers."""
    support_offsets: np.ndarray
    """First block of each centre and the number of all blocks, shape ``(n_centers + 1,)``."""
    support: np.ndarray
    """Index of each block's atom among the moving atoms, shape ``(n_blocks,)``."""
    blocks: np.ndarray
    """Derivative blocks, shape ``(n_blocks, 3, d_atom)``."""


class StructureClass(IntEnum):
    """Structural class of an atom."""

    FCC = 0
    """Face-centred cubic."""
    HCP = 1
    """Hexagonal close packed."""
    BCC = 2
    """Body-centred cubic."""
    ICOSAHEDRAL = 3
    """Centre of an icosahedron."""
    SIMPLE_CUBIC = 4
    """Simple cubic, a class of the template matching only."""
    OTHER = 5
    """None of these."""


class CommonNeighbors(NamedTuple):
    """Structural class of every atom from the bonds around it, and these bonds.

    Atom ``i`` has the bonds ``offsets[i]`` to ``offsets[i + 1] - 1``, nearest first. Bond ``b``
    goes to the image of atom ``neighbors[b]`` that is displaced by ``shifts[b] @ cell``. With one
    cutoff for all atoms every bond is listed at both of its atoms. With a cutoff for every atom
    the bonds go to its 12 or 14 nearest neighbours, and these can have nearer ones and no bond to
    it.
    """

    classes: np.ndarray
    """Class of each atom, shape ``(n_atoms,)``, a value of :class:`StructureClass`."""
    cutoffs: np.ndarray
    """Distance below which two atoms around each atom are bonded, shape ``(n_atoms,)``."""
    offsets: np.ndarray
    """First bond of each atom and the number of all bonds, shape ``(n_atoms + 1,)``."""
    neighbors: np.ndarray
    """Atom at the other end of each bond, shape ``(n_bonds,)``."""
    shifts: np.ndarray
    """Lattice shift of the image at the other end of each bond, shape ``(n_bonds, 3)``."""
    signatures: np.ndarray
    """Signature of each bond, shape ``(n_bonds, 3)``.

    The numbers are the common neighbours of the two atoms, the bonds between these, and the
    bonds in the longest chain of them. The third number is 0 when the second one is above 12.
    Numbers above 255 are given as 255.
    """


class TemplateMatches(NamedTuple):
    """Closest ideal structure of every atom."""

    classes: np.ndarray
    """Class of each atom, shape ``(n_atoms,)``, a value of :class:`StructureClass`."""
    rmsd: np.ndarray
    """Deviation of each atom, shape ``(n_atoms,)``.

    It is the root of the mean squared distance between the atoms and the points of the template,
    in units of the mean distance of the neighbours in it, and infinite for an atom that no
    template fits.
    """
    quaternions: np.ndarray
    """Unit quaternions ``w, x, y, z`` of the rotations from the template to the atoms, shape
    ``(n_atoms, 4)``."""
    nearest_distances: np.ndarray
    """Distance of the nearest neighbours in the scaled template, shape ``(n_atoms,)``, NaN for
    an atom that no template fits."""


class RingCensus(NamedTuple):
    """Triangles, squares and pentagons of bonded atoms in which no other two are bonded."""

    counts: np.ndarray
    """Their numbers in the whole system, shape ``(3,)``."""
    atoms: np.ndarray
    """Numbers of those that go through each atom, shape ``(n_atoms, 3)``."""


class Plan:
    """High-level Python wrapper around a compiled ``rgdesc`` descriptor plan."""

    __slots__ = ("_plan",)

    def __init__(self, plan: PyPlan) -> None:
        if not isinstance(plan, PyPlan):
            raise TypeError(f"expected PyPlan, got {type(plan).__name__}")
        self._plan = plan

    @classmethod
    def soap(
        cls,
        cutoff: float = 4.0,
        n_max: int = 6,
        l_max: int = 4,
        sigma: float = 0.3,
        species: Sequence[int] | None = None,
        pooling: str = "system_mean",
        normalize: str | bool | None = "none",
        auto_scale: bool | tuple[float, float, float] | dict[str, float] | None = False,
        radial_basis: str = "gto",
        smoothing: str = "shifted_cosine",
        smoothing_width: float = 0.5,
        include_l0: bool = True,
        center_atom_weight: float = 1.0,
        off_diagonal_sqrt2: bool = True,
    ) -> Plan:
        species_list = [int(z) for z in species] if species is not None else None
        return cls(
            PyPlan.soap(
                cutoff=cutoff,
                n_max=n_max,
                l_max=l_max,
                sigma=sigma,
                species=species_list,
                pooling=pooling,
                normalize=normalize,
                auto_scale=auto_scale,
                radial_basis=radial_basis,
                smoothing=smoothing,
                smoothing_width=smoothing_width,
                include_l0=include_l0,
                center_atom_weight=center_atom_weight,
                off_diagonal_sqrt2=off_diagonal_sqrt2,
            )
        )

    @classmethod
    def ace(
        cls,
        cutoff: float = 4.0,
        n_max: int = 4,
        l_max: int = 4,
        sigma: float = 0.35,
        species: Sequence[int] | None = None,
        pooling: str = "system_mean",
        normalize: str | bool | None = "none",
        radial_basis: str = "gto",
        smoothing: str = "shifted_cosine",
        smoothing_width: float = 0.5,
    ) -> Plan:
        species_list = [int(z) for z in species] if species is not None else None
        return cls(
            PyPlan.ace(
                cutoff=cutoff,
                n_max=n_max,
                l_max=l_max,
                sigma=sigma,
                species=species_list,
                pooling=pooling,
                normalize=normalize,
                radial_basis=radial_basis,
                smoothing=smoothing,
                smoothing_width=smoothing_width,
            )
        )

    @classmethod
    def invdist(
        cls,
        eps: float = 1e-18,
        include_moving_frozen: bool = True,
    ) -> Plan:
        return cls(
            PyPlan.invdist(
                eps=eps,
                include_moving_frozen=include_moving_frozen,
            )
        )

    @classmethod
    def morse(
        cls,
        alpha: float = 1.7,
        r0: float = 1.5,
        beta: float = 0.01,
    ) -> Plan:
        return cls(PyPlan.morse(alpha=alpha, r0=r0, beta=beta))

    @classmethod
    def steinhardt(
        cls,
        cutoff: float = 3.5,
        l_values: Sequence[int] | None = None,
        averaged_qbar: bool = False,
        pooling: str = "per_atom",
        normalize: str | bool | None = "none",
        smoothing: str = "shifted_cosine",
        smoothing_width: float = 0.4,
        norm_eps: float = 1e-16,
    ) -> Plan:
        l_list = [int(l) for l in l_values] if l_values is not None else None
        return cls(
            PyPlan.steinhardt(
                cutoff=cutoff,
                l_values=l_list,
                averaged_qbar=averaged_qbar,
                pooling=pooling,
                normalize=normalize,
                smoothing=smoothing,
                smoothing_width=smoothing_width,
                norm_eps=norm_eps,
            )
        )

    @classmethod
    def pair_angular_chiral(
        cls,
        cutoff: float = 4.5,
        n_radial_bins: int = 12,
        n_angular_bins: int = 8,
        include_chiral: bool = True,
        smoothing: str = "shifted_cosine",
        smoothing_width: float = 0.5,
    ) -> Plan:
        return cls(
            PyPlan.pair_angular_chiral(
                cutoff=cutoff,
                n_radial_bins=n_radial_bins,
                n_angular_bins=n_angular_bins,
                include_chiral=include_chiral,
                smoothing=smoothing,
                smoothing_width=smoothing_width,
            )
        )

    @classmethod
    def from_capnp(cls, data: bytes) -> Plan:
        return cls(PyPlan.from_capnp(data))

    def to_capnp(self) -> bytes:
        return self._plan.to_capnp()

    @property
    def family(self) -> str:
        return self._plan.family

    def digest_hex(self) -> str:
        return self._plan.digest_hex()

    def schema_json(self) -> str:
        return self._plan.schema_json()

    def schema(self) -> dict[str, Any]:
        return json.loads(self._plan.schema_json())

    def eval(
        self,
        positions: Any,
        atomic_numbers: Any | None = None,
        cell: Any | None = None,
        pbc: Sequence[bool] | bool | None = None,
        moving_mask: Any | None = None,
    ) -> np.ndarray:
        return self._plan.eval(
            _as_positions(positions),
            atomic_numbers=_as_atomic_numbers(atomic_numbers),
            cell=_as_cell(cell),
            pbc=_as_pbc(pbc),
            moving_mask=_as_mask(moving_mask),
        )

    def eval_jacobian(
        self,
        positions: Any,
        atomic_numbers: Any | None = None,
        cell: Any | None = None,
        pbc: Sequence[bool] | bool | None = None,
        moving_mask: Any | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        return self._plan.eval_jacobian(
            _as_positions(positions),
            atomic_numbers=_as_atomic_numbers(atomic_numbers),
            cell=_as_cell(cell),
            pbc=_as_pbc(pbc),
            moving_mask=_as_mask(moving_mask),
        )

    def eval_sparse(
        self,
        positions: Any,
        atomic_numbers: Any | None = None,
        cell: Any | None = None,
        pbc: Sequence[bool] | bool | None = None,
        moving_mask: Any | None = None,
    ) -> SparseEnvironments:
        """Evaluate the features of every atom and their derivatives as sparse blocks.

        The features are those of a plan with ``pooling="per_atom"`` and the normalization of
        this plan, whichever pooling this plan has. Only SOAP plans implement it.
        """
        return SparseEnvironments(
            *self._plan.eval_sparse(
                _as_positions(positions),
                atomic_numbers=_as_atomic_numbers(atomic_numbers),
                cell=_as_cell(cell),
                pbc=_as_pbc(pbc),
                moving_mask=_as_mask(moving_mask),
            )
        )

    def jvp(
        self,
        positions: Any,
        v: Any,
        atomic_numbers: Any | None = None,
        cell: Any | None = None,
        pbc: Sequence[bool] | bool | None = None,
        moving_mask: Any | None = None,
    ) -> np.ndarray:
        return self._plan.jvp(
            _as_positions(positions),
            _as_f64_1d(v),
            atomic_numbers=_as_atomic_numbers(atomic_numbers),
            cell=_as_cell(cell),
            pbc=_as_pbc(pbc),
            moving_mask=_as_mask(moving_mask),
        )

    def vjp(
        self,
        positions: Any,
        u: Any,
        atomic_numbers: Any | None = None,
        cell: Any | None = None,
        pbc: Sequence[bool] | bool | None = None,
        moving_mask: Any | None = None,
    ) -> np.ndarray:
        return self._plan.vjp(
            _as_positions(positions),
            _as_f64_1d(u),
            atomic_numbers=_as_atomic_numbers(atomic_numbers),
            cell=_as_cell(cell),
            pbc=_as_pbc(pbc),
            moving_mask=_as_mask(moving_mask),
        )

    def supports_second_order(self) -> bool:
        """Return ``True`` if this descriptor implements exact analytic second-order derivatives."""
        return self._plan.supports_second_order()

    def directional_second_derivative(
        self,
        positions: Any,
        u: Any,
        v: Any,
        atomic_numbers: Any | None = None,
        cell: Any | None = None,
        pbc: Sequence[bool] | bool | None = None,
        moving_mask: Any | None = None,
        *,
        species: Any | None = None,
    ) -> np.ndarray:
        """Evaluate the exact analytic second directional derivative ``D^2 p(x)[u, v]``."""
        return self._plan.directional_second_derivative(
            _as_positions(positions),
            _as_f64_1d(u),
            _as_f64_1d(v),
            atomic_numbers=_resolve_atomic_numbers(atomic_numbers, species),
            cell=_as_cell(cell),
            pbc=_as_pbc(pbc),
            moving_mask=_as_mask(moving_mask),
        )

    def weighted_hessian_vec(
        self,
        positions: Any,
        w: Any,
        v: Any,
        atomic_numbers: Any | None = None,
        cell: Any | None = None,
        pbc: Sequence[bool] | bool | None = None,
        moving_mask: Any | None = None,
        *,
        species: Any | None = None,
    ) -> np.ndarray:
        """Evaluate the exact analytic weighted Hessian-vector product ``(D_v J(x))^T w``."""
        return self._plan.weighted_hessian_vec(
            _as_positions(positions),
            _as_f64_1d(w),
            _as_f64_1d(v),
            atomic_numbers=_resolve_atomic_numbers(atomic_numbers, species),
            cell=_as_cell(cell),
            pbc=_as_pbc(pbc),
            moving_mask=_as_mask(moving_mask),
        )

    def pullback_metric(
        self,
        positions: Any,
        atomic_numbers: Any | None = None,
        cell: Any | None = None,
        pbc: Sequence[bool] | bool | None = None,
        moving_mask: Any | None = None,
        *,
        species: Any | None = None,
        weights: Any | None = None,
        frozen_mask: Any | None = None,
        rigid_group_labels: Sequence[int] | None = None,
        remove_translation: bool = False,
        damping: float = 0.0,
        certified_gram: bool = False,
    ) -> PullbackMetric:
        """Construct a pre-factored :class:`PullbackMetric` for this plan at ``positions``."""
        return PullbackMetric(
            self,
            positions,
            atomic_numbers=atomic_numbers,
            cell=cell,
            pbc=pbc,
            moving_mask=moving_mask,
            species=species,
            weights=weights,
            frozen_mask=frozen_mask,
            rigid_group_labels=rigid_group_labels,
            remove_translation=remove_translation,
            damping=damping,
            certified_gram=certified_gram,
        )

    def __repr__(self) -> str:
        return f"Plan(family={self.family!r}, digest={self.digest_hex()[:12]!r})"


class PullbackMetric:
    """Pre-factored constrained Riemannian pullback metric ``G_lambda`` at configuration ``x``.

    Wraps :class:`PyPullbackMetric` with automatic NumPy coercion and accepts either
    :class:`Plan` or :class:`PyPlan`. Setting ``damping=0.0`` (default) selects
    parameter-free closed-form Oracle Approximating Shrinkage (OAS).
    """

    __slots__ = ("_metric",)

    def __init__(
        self,
        plan: Plan | PyPlan,
        positions: Any,
        atomic_numbers: Any | None = None,
        cell: Any | None = None,
        pbc: Sequence[bool] | bool | None = None,
        moving_mask: Any | None = None,
        *,
        species: Any | None = None,
        weights: Any | None = None,
        frozen_mask: Any | None = None,
        rigid_group_labels: Sequence[int] | None = None,
        remove_translation: bool = False,
        damping: float = 0.0,
        certified_gram: bool = False,
    ) -> None:
        if isinstance(plan, Plan):
            raw_plan = plan._plan
        elif isinstance(plan, PyPlan):
            raw_plan = plan
        else:
            raise TypeError(f"expected Plan or PyPlan, got {type(plan).__name__}")
        rigid_list: list[int] | None = None
        if rigid_group_labels is not None:
            rigid_list = [int(label) for label in rigid_group_labels]
            if any(label < 0 for label in rigid_list):
                raise ValueError("rigid_group_labels must contain non-negative integers")
        self._metric = PyPullbackMetric(
            raw_plan,
            _as_positions(positions),
            atomic_numbers=_resolve_atomic_numbers(atomic_numbers, species),
            cell=_as_cell(cell),
            pbc=_as_pbc(pbc),
            moving_mask=_as_mask(moving_mask),
            weights=_as_f64_1d(weights) if weights is not None else None,
            frozen_mask=_as_mask(frozen_mask),
            rigid_group_labels=rigid_list,
            remove_translation=bool(remove_translation),
            damping=float(damping),
            certified_gram=bool(certified_gram),
        )

    @property
    def dim(self) -> int:
        return self._metric.dim

    @property
    def n_dof(self) -> int:
        return self._metric.n_dof

    @property
    def free_dim(self) -> int:
        return self._metric.free_dim

    @property
    def eff_damping(self) -> float:
        return self._metric.eff_damping

    @property
    def oas_rho(self) -> float | None:
        return self._metric.oas_rho

    @property
    def trace_gram(self) -> float:
        return self._metric.trace_gram

    @property
    def jacobian(self) -> np.ndarray:
        return self._metric.jacobian

    @property
    def reduced_jacobian(self) -> np.ndarray:
        return self._metric.reduced_jacobian

    @property
    def gram_lambda(self) -> np.ndarray:
        return self._metric.gram_lambda

    @property
    def values(self) -> np.ndarray | None:
        return self._metric.values

    @property
    def gram_abs_bound(self) -> np.ndarray | None:
        return self._metric.gram_abs_bound

    def project_horizontal(self, v: Any) -> np.ndarray:
        """Orthogonally project ``v`` onto the horizontal constraint subspace ``H``."""
        return self._metric.project_horizontal(_as_f64_1d(v))

    def metric_inner(self, u: Any, v: Any) -> float:
        """Exact pullback metric inner product ``<u_H, v_H>_{G_lambda}``."""
        return self._metric.metric_inner(_as_f64_1d(u), _as_f64_1d(v))

    def metric_norm(self, v: Any) -> float:
        """Overflow-safe pullback metric norm ``||v_H||_{G_lambda}``."""
        return self._metric.metric_norm(_as_f64_1d(v))

    def riemannian_gradient(self, euc_grad: Any) -> np.ndarray:
        """Exact constrained Riemannian gradient ``Z G_lambda^{-1} Z^T euc_grad``."""
        return self._metric.riemannian_gradient(_as_f64_1d(euc_grad))

    def levi_civita_christoffel(self, u: Any, v: Any) -> np.ndarray:
        """Exact Levi-Civita Christoffel contraction ``Gamma(x)[u_H, v_H]``."""
        return self._metric.levi_civita_christoffel(_as_f64_1d(u), _as_f64_1d(v))

    def geodesic_retraction(self, v: Any) -> dict[str, Any]:
        """Exact second-order geodesic retraction ``R_x^{(2)}(v) = x + v_H - 0.5 * Gamma[v_H, v_H]``."""
        return self._metric.geodesic_retraction(_as_f64_1d(v))

    def parallel_transport(self, step_v: Any, vec_w: Any) -> np.ndarray:
        """Exact first-order Levi-Civita parallel transport ``w_H - Gamma(x)[step_v_H, vec_w_H]``."""
        return self._metric.parallel_transport(_as_f64_1d(step_v), _as_f64_1d(vec_w))

    def riemannian_hvp(self, euc_grad: Any, euc_hvp: Any, v: Any) -> np.ndarray:
        """Exact matrix-free Riemannian Hessian-vector product ``Hess_{G_lambda} E(x)[v_H]``."""
        return self._metric.riemannian_hvp(
            _as_f64_1d(euc_grad),
            _as_f64_1d(euc_hvp),
            _as_f64_1d(v),
        )

    def normal_curvature(self, v: Any) -> dict[str, Any]:
        """Parameter-free directional normal / chart-fold curvature diagnostics along ``v``."""
        return self._metric.normal_curvature(_as_f64_1d(v))

    def sectional_curvature(self, u: Any, v: Any) -> dict[str, Any]:
        """Exact intrinsic Riemannian sectional curvature ``K(u, v)`` via the Gauss equation."""
        return self._metric.sectional_curvature(_as_f64_1d(u), _as_f64_1d(v))

    def curvature_adaptive_retract(self, v: Any) -> dict[str, Any]:
        """Parameter-free curvature-adaptive second-order geodesic trust-region retraction."""
        return self._metric.curvature_adaptive_retract(_as_f64_1d(v))

    def metric_orthonormal_basis(self) -> np.ndarray:
        """Exact ``G_lambda``-orthonormal horizontal basis of shape ``(free_dim, n_dof)``."""
        return self._metric.metric_orthonormal_basis()

    def ricci_curvature(self, u: Any) -> dict[str, Any]:
        """Exact intrinsic directional Ricci curvature along ``u_H`` via the contracted Gauss equation."""
        return self._metric.ricci_curvature(_as_f64_1d(u))

    def scalar_curvature(self) -> dict[str, Any]:
        """Exact intrinsic Riemannian scalar curvature ``S(x)`` via the Gauss equation."""
        return self._metric.scalar_curvature()

    def __repr__(self) -> str:
        return (
            f"PullbackMetric(dim={self.dim}, n_dof={self.n_dof}, "
            f"free_dim={self.free_dim}, eff_damping={self.eff_damping:.3e})"
        )


def from_ase(
    atoms: Any,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None, tuple[bool, bool, bool]]:
    """Extract ``(positions, numbers, cell, pbc)`` from an ``ase.Atoms`` object.

    Does not require ``ase`` to be imported at module import time.
    """
    positions = np.ascontiguousarray(atoms.get_positions(), dtype=np.float64)
    numbers = np.ascontiguousarray(atoms.get_atomic_numbers(), dtype=np.uint32)
    pbc_raw = atoms.get_pbc()
    pbc = (bool(pbc_raw[0]), bool(pbc_raw[1]), bool(pbc_raw[2]))
    cell_arr = np.ascontiguousarray(np.asarray(atoms.get_cell(), dtype=np.float64))
    cell = cell_arr if any(pbc) else None
    return positions, numbers, cell, pbc


def eval_atoms(
    plan: Plan | PyPlan,
    atoms: Any,
    *,
    moving_mask: Any | None = None,
    with_jacobian: bool = False,
) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
    """Evaluate a descriptor ``plan`` directly on an ``ase.Atoms`` object."""
    positions, numbers, cell, pbc = from_ase(atoms)
    mask = _as_mask(moving_mask)
    if with_jacobian:
        return plan.eval_jacobian(
            positions,
            atomic_numbers=numbers,
            cell=cell,
            pbc=pbc,
            moving_mask=mask,
        )
    return plan.eval(
        positions,
        atomic_numbers=numbers,
        cell=cell,
        pbc=pbc,
        moving_mask=mask,
    )


class DLPackTensor:
    """Zero-copy DLPack exporter wrapping a contiguous NumPy array."""

    __slots__ = ("_array",)

    def __init__(self, array: np.ndarray) -> None:
        self._array = np.ascontiguousarray(array)

    def __dlpack__(self, *args: Any, **kwargs: Any) -> Any:
        return self._array.__dlpack__(*args, **kwargs)

    def __dlpack_device__(self) -> tuple[int, int]:
        return self._array.__dlpack_device__()

    @property
    def shape(self) -> tuple[int, ...]:
        return self._array.shape

    @property
    def dtype(self) -> np.dtype[Any]:
        return self._array.dtype


def to_dlpack(arr: Any) -> DLPackTensor:
    """Wrap an array as a contiguous zero-copy DLPack exporter."""
    return DLPackTensor(np.asarray(arr))


def pullback(
    jacobian: Any,
    desired: Any,
    weights: Any | None = None,
    frozen_mask: Any | None = None,
    remove_translation: bool = True,
    damping: float = 1e-4,
    trust_radius: float = 0.25,
    length_scale: float = 1.0,
) -> tuple[np.ndarray, float, bool]:
    """Solve the constrained weighted Tikhonov Jacobian pullback.

    Returns ``(step, residual, clipped)``.
    """
    return _rgdesc.pullback(
        _as_f64_2d(jacobian),
        _as_f64_1d(desired),
        weights=_as_f64_1d(weights) if weights is not None else None,
        frozen_mask=_as_mask(frozen_mask),
        remove_translation=remove_translation,
        damping=damping,
        trust_radius=trust_radius,
        length_scale=length_scale,
    )


def certified_weighted_gram(
    jacobian: Any,
    weights: Any | None = None,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Compute ``J.T @ diag(weights) @ J`` via Ozaki Scheme II certified modular arithmetic.

    Returns ``(gram, abs_bound, moduli)`` where ``gram`` and ``abs_bound`` have
    shape ``(k, k)`` and ``moduli`` is the number of CRT prime moduli used.
    """
    return _rgdesc.certified_weighted_gram(
        _as_f64_2d(jacobian),
        weights=_as_f64_1d(weights) if weights is not None else None,
    )


def active_atoms(
    per_atom_a: Any,
    per_atom_b: Any | None = None,
    k_sigma: float = 2.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Detect structurally active/outlier atoms via Wilson-Hilferty split-MAD z-scores.

    Returns ``(mask, scores)``.
    """
    return _rgdesc.active_atoms(
        _as_f64_2d(per_atom_a),
        _as_f64_2d(per_atom_b) if per_atom_b is not None else None,
        k_sigma=k_sigma,
    )


def fast_matmul(
    a: Any,
    b: Any,
    strassen: bool = True,
    crossover: int = 128,
    max_depth: int = 3,
    prescale: bool = True,
) -> np.ndarray:
    """Multiply dense matrices using ``rgdesc-core``'s Strassen-Winograd / faer GEMM."""
    return _rgdesc.fast_matmul(
        _as_f64_2d(a),
        _as_f64_2d(b),
        strassen=strassen,
        crossover=crossover,
        max_depth=max_depth,
        prescale=prescale,
    )


def is_enzyme_enabled() -> bool:
    """Return ``True`` when compiled with LLVM Enzyme ``autodiff`` support."""
    return _rgdesc.is_enzyme_enabled()


def common_neighbor_analysis(
    positions: Any,
    cutoff: float,
    cell: Any | None = None,
    pbc: Sequence[bool] | bool | None = None,
) -> CommonNeighbors:
    """Classify every atom by the bonds around it, where atoms closer than ``cutoff`` are bonded.

    For a close-packed crystal the cutoff belongs between the first and the second shell of
    neighbours, for a body-centred one between the second and the third.
    """
    return CommonNeighbors(
        *_rgdesc.common_neighbors(
            _as_positions(positions), float(cutoff), cell=_as_cell(cell), pbc=_as_pbc(pbc)
        )
    )


def adaptive_common_neighbor_analysis(
    positions: Any,
    cell: Any | None = None,
    pbc: Sequence[bool] | bool | None = None,
) -> CommonNeighbors:
    """Classify every atom by the bonds around it, with a cutoff from its nearest neighbours.

    The cutoff of an atom follows from the distances of its 12 or 14 nearest neighbours. An atom
    with fewer than 12 neighbours has no bond, the cutoff 0 and the class
    :attr:`StructureClass.OTHER`.
    """
    return CommonNeighbors(
        *_rgdesc.common_neighbors(_as_positions(positions), cell=_as_cell(cell), pbc=_as_pbc(pbc))
    )


def polyhedral_template_matching(
    positions: Any,
    rmsd_max: float,
    cell: Any | None = None,
    pbc: Sequence[bool] | bool | None = None,
) -> TemplateMatches:
    """Compare the neighbours of every atom with ideal structures.

    An atom gets the class of the closest template when its deviation is at most ``rmsd_max``,
    which is not negative and can be infinite. The cubic templates have the axes of the unit cell
    along the coordinates. The layers of the hexagonal one are normal to ``z``, with a neighbour
    along ``x``.
    """
    return TemplateMatches(
        *_rgdesc.polyhedral_template_matching(
            _as_positions(positions), float(rmsd_max), cell=_as_cell(cell), pbc=_as_pbc(pbc)
        )
    )


def ring_census(
    positions: Any,
    cutoff: float,
    cell: Any | None = None,
    pbc: Sequence[bool] | bool | None = None,
) -> RingCensus:
    """Count the rings of three, four and five bonded atoms in which no other two are bonded.

    Two atoms closer than ``cutoff`` are bonded. A periodic system raises ``ValueError``.
    """
    return RingCensus(
        *_rgdesc.ring_census(
            _as_positions(positions), float(cutoff), cell=_as_cell(cell), pbc=_as_pbc(pbc)
        )
    )
