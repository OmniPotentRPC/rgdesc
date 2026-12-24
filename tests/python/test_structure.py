"""Structure classes, bonds and rings as NumPy arrays."""

from __future__ import annotations

import math

import numpy as np
import pytest

import rgdesc
from rgdesc import StructureClass

# A hexagonal close-packed crystal with the nearest distance 1 and two atoms in its cell.
HEXAGONAL = np.array([[0.0, 0.0, 0.0], [0.0, math.sqrt(1 / 3), math.sqrt(2 / 3)]])
CELL = np.array([[1.0, 0.0, 0.0], [-0.5, math.sqrt(3 / 4), 0.0], [0.0, 0.0, math.sqrt(8 / 3)]])
# Two triangles share the edge of the atoms 0 and 2, and a square is far away from them.
PLANAR = np.array(
    [
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.5, 0.8, 0.0],
        [-0.5, 0.8, 0.0],
        [9.0, 0.0, 0.0],
        [10.0, 0.0, 0.0],
        [10.0, 1.0, 0.0],
        [9.0, 1.0, 0.0],
    ]
)


def bond_vectors(
    positions: np.ndarray, cell: np.ndarray, found: rgdesc.CommonNeighbors
) -> np.ndarray:
    centers = np.repeat(np.arange(len(positions)), np.diff(found.offsets))
    return positions[found.neighbors] + found.shifts @ cell - positions[centers]


@pytest.mark.parametrize("adaptive", [False, True], ids=["fixed", "adaptive"])
def test_bonds_connect_the_images_of_the_atoms(adaptive: bool) -> None:
    if adaptive:
        found = rgdesc.adaptive_common_neighbor_analysis(HEXAGONAL, cell=CELL, pbc=True)
        # Half way between the first and the second shell.
        cutoff = 0.5 * (1.0 + math.sqrt(2.0))
    else:
        cutoff = 1.2
        found = rgdesc.common_neighbor_analysis(HEXAGONAL, cutoff, cell=CELL, pbc=True)
    assert found.classes.tolist() == [StructureClass.HCP] * 2
    np.testing.assert_allclose(found.cutoffs, cutoff, rtol=0, atol=1e-12)
    assert found.offsets.tolist() == [0, 12, 24]
    lengths = np.linalg.norm(bond_vectors(HEXAGONAL, CELL, found), axis=1)
    np.testing.assert_allclose(lengths, 1.0, rtol=0, atol=1e-12)
    # The numbers can be combined without running out of the range of a byte.
    for first in found.offsets[:-1]:
        codes, counts = np.unique(
            found.signatures[first : first + 12] @ [100, 10, 1], return_counts=True
        )
        assert codes.tolist() == [421, 422]
        assert counts.tolist() == [6, 6]
    assert (100 * found.signatures[:, 0]).tolist() == [400] * 24
    assert found.offsets.dtype == found.neighbors.dtype == np.intp


def test_an_open_direction_has_no_images() -> None:
    for pbc in ([True, True, False], (1, 1, 0)):
        found = rgdesc.common_neighbor_analysis(HEXAGONAL, 1.2, CELL, pbc)
        # Six neighbours in the layer of the atom and three in the other one.
        assert np.diff(found.offsets).tolist() == [9, 9]
        assert not found.shifts[:, 2].any()
        assert found.classes.tolist() == [StructureClass.OTHER] * 2


def test_templates_are_turned_to_the_atoms() -> None:
    matches = rgdesc.polyhedral_template_matching(HEXAGONAL, 0.1, cell=CELL, pbc=True)
    assert matches.classes.tolist() == [StructureClass.HCP] * 2
    assert matches.rmsd.max() < 1e-12
    np.testing.assert_allclose(matches.nearest_distances, 1.0, rtol=0, atol=1e-12)
    # The neighbours of the two atoms are turned by 60 degrees about z against each other.
    w, x, y, z = matches.quaternions.T
    np.testing.assert_allclose([x, y], 0.0, atol=1e-12)
    np.testing.assert_allclose(w**2 + z**2, 1.0, rtol=0, atol=1e-12)
    assert w.sum() == pytest.approx(1.0 + math.sqrt(3 / 4), abs=1e-12)

    # A crystal of twice the size that is turned by 0.2 about z.
    c, s = math.cos(0.2), math.sin(0.2)
    turn = 2.0 * np.array([[c, s, 0.0], [-s, c, 0.0], [0.0, 0.0, 1.0]])
    turned = rgdesc.polyhedral_template_matching(HEXAGONAL @ turn, 0.1, CELL @ turn, True)
    np.testing.assert_allclose(turned.nearest_distances, 2.0, rtol=0, atol=1e-12)
    angles = 2.0 * np.arctan2([z, turned.quaternions[:, 3]], [w, turned.quaternions[:, 0]])
    # The template looks the same after a turn by 120 degrees.
    difference = (angles[1] - angles[0]) * 3.0
    np.testing.assert_allclose(np.exp(1j * difference), np.exp(0.6j), rtol=0, atol=1e-11)


def test_an_atom_above_the_limit_keeps_the_numbers_of_its_template() -> None:
    positions = HEXAGONAL + [[0.0, 0.0, 0.0], [0.05, 0.0, 0.0]]
    strict = rgdesc.polyhedral_template_matching(positions, 1e-6, CELL, True)
    loose = rgdesc.polyhedral_template_matching(positions, math.inf, CELL, True)
    assert strict.classes.tolist() == [StructureClass.OTHER] * 2
    assert loose.classes.tolist() == [StructureClass.HCP] * 2
    assert strict.rmsd.min() > 1e-3
    for strict_values, loose_values in zip(strict[1:], loose[1:]):
        np.testing.assert_array_equal(strict_values, loose_values)


def test_rings_are_counted_in_a_cluster() -> None:
    census = rgdesc.ring_census(PLANAR, 1.2)
    assert census.counts.tolist() == [2, 1, 0]
    assert census.atoms[:, 0].tolist() == [2, 1, 2, 1, 0, 0, 0, 0]
    assert census.atoms[:, 1].tolist() == [0, 0, 0, 0, 1, 1, 1, 1]
    assert census.atoms[:, 2].tolist() == [0] * 8
    # Differences of the numbers of rings can be negative.
    assert (census.atoms[:, 0] - census.atoms[:, 1]).tolist() == [2, 1, 2, 1, -1, -1, -1, -1]


def test_atoms_without_neighbours() -> None:
    alone = np.zeros((1, 3))
    found = rgdesc.adaptive_common_neighbor_analysis(alone)
    assert found.classes.tolist() == [StructureClass.OTHER]
    assert found.cutoffs.tolist() == [0.0]
    assert (found.offsets.tolist(), len(found.neighbors)) == ([0, 0], 0)
    assert found.shifts.shape == found.signatures.shape == (0, 3)
    matches = rgdesc.polyhedral_template_matching(alone, 0.1)
    assert matches.classes.tolist() == [StructureClass.OTHER]
    assert matches.rmsd.tolist() == [math.inf]
    assert math.isnan(matches.nearest_distances[0])

    nothing = np.empty((0, 3))
    assert rgdesc.common_neighbor_analysis(nothing, 1.2).offsets.tolist() == [0]
    assert rgdesc.polyhedral_template_matching(nothing, 0.1).quaternions.shape == (0, 4)
    census = rgdesc.ring_census(nothing, 1.2)
    assert (census.counts.tolist(), census.atoms.shape) == ([0, 0, 0], (0, 3))


def test_errors_are_exceptions() -> None:
    with pytest.raises(ValueError, match="shape"):
        rgdesc.common_neighbor_analysis(np.zeros((2, 2)), 1.2)
    with pytest.raises(ValueError, match="cutoff"):
        rgdesc.common_neighbor_analysis(HEXAGONAL, -1.0, CELL, True)
    with pytest.raises(TypeError):
        rgdesc.common_neighbor_analysis(HEXAGONAL, None, CELL, True)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="rmsd_max"):
        rgdesc.polyhedral_template_matching(HEXAGONAL, math.nan, CELL, True)
    with pytest.raises(ValueError, match="periodic"):
        rgdesc.ring_census(HEXAGONAL, 1.2, CELL, True)
    with pytest.raises(ValueError, match="pbc"):
        rgdesc.common_neighbor_analysis(HEXAGONAL, 1.2, pbc=True)


@pytest.mark.parametrize(
    ("name", "expected"),
    [
        ("Cu", StructureClass.FCC),
        ("Ti", StructureClass.HCP),
        ("Fe", StructureClass.BCC),
        ("Si", StructureClass.OTHER),
    ],
)
def test_crystals_of_ase(name: str, expected: StructureClass) -> None:
    build = pytest.importorskip("ase.build")
    positions, _, cell, pbc = rgdesc.from_ase(build.bulk(name))
    found = rgdesc.adaptive_common_neighbor_analysis(positions, cell, pbc)
    assert set(found.classes.tolist()) == {expected}
    matches = rgdesc.polyhedral_template_matching(positions, 0.1, cell, pbc)
    assert set(matches.classes.tolist()) == {expected}
