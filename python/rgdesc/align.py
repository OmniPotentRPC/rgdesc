"""Rigid alignment, RMSD, atom assignment and structure matching.

Coordinates are row vectors. A rotation ``R`` maps a mobile point by
``placed = scale * ((x - mobile_center) @ R) + reference_center``.
``R[i, j]`` is the weight of input component ``i`` in output component ``j``.

The quaternion is the right-handed unit quaternion of ``R``, or of ``-R`` when
reflected. A quarter turn about ``z`` is ``[sqrt(1/2), 0, 0, sqrt(1/2)]``.

Options are strings. A fit accepts ``center`` (``centroid``, ``origin``, ``fixed``),
``motion`` (``rigid``, ``translation_only``), ``tie`` (``nearest_identity``, ``tolerance``,
``rank``, ``arbitrary``), ``parity`` (``proper``, ``improper``, ``either``), ``scale``
(``fixed``, ``least_squares``, ``symmetric``), ``periodic`` (``translate``, ``rotate``,
``ignore``) with ``placement`` (``shift``, ``nearest_image``), ``summation``
(``compensated``, ``exact``), ``residual`` (``weighted``, ``unweighted``), ``solver``
(``adaptive``, ``spectrum``) and ``degenerate`` (``identity``, ``reject``).
The default solver is ``adaptive``.
Improper parity with ``translation_only`` raises ``ValueError``.
The message names ``Motion::Rigid``.
With a cell, ``translate`` names ``Periodic::Rotate``.
Without a cell, ``translate`` stays a free fit.
``proper`` and ``either`` are unchanged.
Direct RMSD stays a distance of the given coordinates.
An assignment takes ``method``. A match takes ``assignment``. ``identical`` takes ``rule``,
``optimal`` or ``index_first``.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from . import _rgdesc


def _positions(value: Any) -> np.ndarray:
    """Row of coordinates, shape ``(N, 3)``. An empty list is ``(0, 3)``."""
    array = np.asarray(value, dtype=np.float64)
    if array.ndim == 1 and array.size == 0:
        array = np.zeros((0, 3), dtype=np.float64)
    if array.ndim != 2 or array.shape[1] != 3:
        raise ValueError(f"positions must have shape (N, 3), got {array.shape}")
    return np.ascontiguousarray(array)


def _optional_f64(value: Any, name: str) -> np.ndarray | None:
    if value is None:
        return None
    array = np.asarray(value, dtype=np.float64)
    if array.ndim != 1:
        raise ValueError(f"{name} must be 1D, got shape {array.shape}")
    return np.ascontiguousarray(array)


def _optional_species(value: Any, name: str) -> np.ndarray | None:
    if value is None:
        return None
    array = np.asarray(value)
    if array.ndim == 1 and array.size == 0:
        return np.zeros((0,), dtype=np.uint32)
    if array.ndim != 1:
        raise ValueError(f"{name} must be 1D, got shape {array.shape}")
    if array.dtype == np.bool_ or not np.issubdtype(array.dtype, np.integer):
        raise ValueError(f"{name} must be integers")
    if array.size and (np.any(array < 0) or np.any(array > np.iinfo(np.uint32).max)):
        raise ValueError(f"{name} must fit in a 32-bit unsigned integer")
    return np.ascontiguousarray(array, dtype=np.uint32)


def _optional_cell(value: Any, name: str) -> np.ndarray | None:
    if value is None:
        return None
    array = np.asarray(value, dtype=np.float64)
    if array.shape != (3, 3):
        raise ValueError(f"{name} must have shape (3, 3), got {array.shape}")
    return np.ascontiguousarray(array)


def _optional_pbc(value: Any, name: str) -> tuple[bool, bool, bool] | None:
    if value is None:
        return None
    if isinstance(value, (bool, np.bool_)):
        flag = bool(value)
        return (flag, flag, flag)
    array = np.asarray(value, dtype=bool).reshape(-1)
    if array.shape != (3,):
        raise ValueError(f"{name} must have length 3, got {array.shape[0]}")
    return (bool(array[0]), bool(array[1]), bool(array[2]))


__all__ = [
    "apply",
    "assign",
    "endpoints",
    "fit",
    "fit_batch",
    "identical",
    "local_endpoints",
    "match",
    "published",
    "rmsd",
    "rmsd_matrix",
]


def endpoints() -> dict[str, Any]:
    """Seeded alignment of scrambled endpoints. The cell is ignored."""
    return {
        "search": "seeded",
        "guard": "fixed_order",
        "fit": {"parity": "proper", "periodic": "ignore"},
    }


def local_endpoints() -> dict[str, Any]:
    """Local alignment of endpoints that share a frame."""
    return {
        "search": "local",
        "assignment": "optimal",
        "guard": "fixed_order",
        "refine": "alternate",
        "rounds": 8,
        "fit": {
            "parity": "proper",
            "periodic": "translate",
            "placement": "nearest_image",
        },
    }


def published() -> dict[str, Any]:
    """One refit, no guard, either parity, and no cell."""
    return {
        "refine": "once",
        "guard": "off",
        "fit": {"parity": "either", "periodic": "ignore"},
    }


def _options(options: dict[str, Any]) -> dict[str, Any]:
    return options


def fit(
    reference: Any,
    mobile: Any,
    *,
    species_reference: Any = None,
    species_mobile: Any = None,
    masses_reference: Any = None,
    masses_mobile: Any = None,
    cell_reference: Any = None,
    cell_mobile: Any = None,
    pbc_reference: Any = None,
    pbc_mobile: Any = None,
    **options: Any,
) -> dict[str, Any]:
    """Fit ``mobile`` onto ``reference`` and return the map."""
    return _rgdesc.align_fit(
        _positions(reference),
        _positions(mobile),
        _optional_species(species_reference, "species_reference"),
        _optional_species(species_mobile, "species_mobile"),
        _optional_f64(masses_reference, "masses_reference"),
        _optional_f64(masses_mobile, "masses_mobile"),
        _optional_cell(cell_reference, "cell_reference"),
        _optional_cell(cell_mobile, "cell_mobile"),
        _optional_pbc(pbc_reference, "pbc_reference"),
        _optional_pbc(pbc_mobile, "pbc_mobile"),
        _options(options),
    )


def apply(fit_result: dict[str, Any], mobile: Any) -> np.ndarray:
    """Places of the mobile points under a fit."""
    return _rgdesc.align_apply(fit_result, _positions(mobile))


def rmsd(
    reference: Any,
    mobile: Any,
    *,
    pair_mode: str = "aligned",
    species_reference: Any = None,
    species_mobile: Any = None,
    masses_reference: Any = None,
    masses_mobile: Any = None,
    cell_reference: Any = None,
    cell_mobile: Any = None,
    pbc_reference: Any = None,
    pbc_mobile: Any = None,
    **options: Any,
) -> float:
    """RMSD of the two clouds. ``pair_mode`` is ``aligned`` or ``direct``."""
    return _rgdesc.align_rmsd(
        _positions(reference),
        _positions(mobile),
        pair_mode,
        _optional_species(species_reference, "species_reference"),
        _optional_species(species_mobile, "species_mobile"),
        _optional_f64(masses_reference, "masses_reference"),
        _optional_f64(masses_mobile, "masses_mobile"),
        _optional_cell(cell_reference, "cell_reference"),
        _optional_cell(cell_mobile, "cell_mobile"),
        _optional_pbc(pbc_reference, "pbc_reference"),
        _optional_pbc(pbc_mobile, "pbc_mobile"),
        _options(options),
    )


def fit_batch(
    reference: Any,
    frames: Any,
    *,
    species: Any = None,
    masses: Any = None,
    cell: Any = None,
    pbc: Any = None,
    **options: Any,
) -> list[dict[str, Any]]:
    """Fit every frame onto ``reference``. ``frames`` has shape ``(n_frames * n_atoms, 3)``."""
    return _rgdesc.align_fit_batch(
        _positions(reference),
        _positions(frames),
        _optional_species(species, "species"),
        _optional_f64(masses, "masses"),
        _optional_cell(cell, "cell"),
        _optional_pbc(pbc, "pbc"),
        _options(options),
    )


def rmsd_matrix(
    frames: Any,
    n_atoms: int,
    *,
    pair_mode: str = "aligned",
    **options: Any,
) -> np.ndarray:
    """Row-major RMSD matrix. ``pair_mode`` is ``aligned`` or ``direct``."""
    return _rgdesc.align_rmsd_matrix(
        _positions(frames),
        n_atoms,
        pair_mode,
        _options(options),
    )


def assign(
    reference: Any,
    mobile: Any,
    *,
    species_reference: Any = None,
    species_mobile: Any = None,
    cell_reference: Any = None,
    cell_mobile: Any = None,
    pbc_reference: Any = None,
    pbc_mobile: Any = None,
    **options: Any,
) -> dict[str, Any]:
    """Pair atoms within each species."""
    return _rgdesc.align_assign(
        _positions(reference),
        _positions(mobile),
        _optional_species(species_reference, "species_reference"),
        _optional_species(species_mobile, "species_mobile"),
        _optional_cell(cell_reference, "cell_reference"),
        _optional_cell(cell_mobile, "cell_mobile"),
        _optional_pbc(pbc_reference, "pbc_reference"),
        _optional_pbc(pbc_mobile, "pbc_mobile"),
        _options(options),
    )


def identical(
    reference: Any,
    mobile: Any,
    tolerance: float,
    *,
    rule: str = "optimal",
    species_reference: Any = None,
    species_mobile: Any = None,
    cell_reference: Any = None,
    cell_mobile: Any = None,
    pbc_reference: Any = None,
    pbc_mobile: Any = None,
) -> bool:
    """Whether the clouds hold the same atoms within ``tolerance``. ``rule`` is ``optimal`` or ``index_first``."""
    return _rgdesc.align_identical(
        _positions(reference),
        _positions(mobile),
        tolerance,
        rule,
        _optional_species(species_reference, "species_reference"),
        _optional_species(species_mobile, "species_mobile"),
        _optional_cell(cell_reference, "cell_reference"),
        _optional_cell(cell_mobile, "cell_mobile"),
        _optional_pbc(pbc_reference, "pbc_reference"),
        _optional_pbc(pbc_mobile, "pbc_mobile"),
    )


def match(
    reference: Any,
    mobile: Any,
    *,
    species_reference: Any = None,
    species_mobile: Any = None,
    masses_reference: Any = None,
    masses_mobile: Any = None,
    cell_reference: Any = None,
    cell_mobile: Any = None,
    pbc_reference: Any = None,
    pbc_mobile: Any = None,
    preset: str | None = None,
    **options: Any,
) -> dict[str, Any]:
    """Match ``mobile`` onto ``reference``.

    ``preset`` is ``endpoints``, ``local_endpoints`` or ``published``.
    A keyword in ``options`` replaces the same field of the preset.
    """
    chosen = {
        "endpoints": endpoints,
        "local_endpoints": local_endpoints,
        "published": published,
    }
    merged: dict[str, Any] = {}
    if preset is not None:
        if preset not in chosen:
            raise ValueError("preset must be endpoints, local_endpoints or published")
        merged.update(chosen[preset]())
    merged.update(options)
    return _rgdesc.align_match(
        _positions(reference),
        _positions(mobile),
        _optional_species(species_reference, "species_reference"),
        _optional_species(species_mobile, "species_mobile"),
        _optional_f64(masses_reference, "masses_reference"),
        _optional_f64(masses_mobile, "masses_mobile"),
        _optional_cell(cell_reference, "cell_reference"),
        _optional_cell(cell_mobile, "cell_mobile"),
        _optional_pbc(pbc_reference, "pbc_reference"),
        _optional_pbc(pbc_mobile, "pbc_mobile"),
        _options(merged),
    )
