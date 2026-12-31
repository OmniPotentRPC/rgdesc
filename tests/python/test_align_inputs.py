"""Array-like species, masses and cells reach the extension."""

import numpy as np
import pytest

from rgdesc.align import fit


def test_ordinary_integer_species_and_list_inputs_are_accepted():
    reference = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    mobile = reference + np.array([1.0, 0.0, 0.0])
    species = np.array([1, 1, 8])
    cell = [[10.0, 0.0, 0.0], [0.0, 10.0, 0.0], [0.0, 0.0, 10.0]]
    result = fit(
        reference,
        mobile,
        species_reference=species,
        species_mobile=species,
        masses_reference=[12.0, 12.0, 16.0],
        masses_mobile=[12.0, 12.0, 16.0],
        cell_reference=cell,
        cell_mobile=cell,
        periodic="ignore",
    )
    assert result["rmsd"] < 1e-8
    with pytest.raises(ValueError, match="integers"):
        fit(
            reference,
            mobile,
            species_reference=np.array([1.5, 1.0, 8.0]),
            periodic="ignore",
        )


def test_empty_lists_are_empty_clouds():
    result = fit([], [], species_reference=[], species_mobile=[])
    assert result["rmsd"] == 0.0
    kept = fit(np.zeros((0, 3)), np.zeros((0, 3)))
    assert kept["rmsd"] == 0.0


def test_a_wide_row_is_still_rejected():
    wide = np.zeros((2, 4))
    with pytest.raises(ValueError, match="shape"):
        fit(wide, wide)
