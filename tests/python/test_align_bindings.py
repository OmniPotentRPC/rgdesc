"""The bindings forward the library configuration errors."""

import math

import numpy as np
import pytest

from rgdesc.align import fit, fit_batch, match, rmsd, rmsd_matrix

MOTION = r"Motion::TranslationOnly"
CELL = r"Periodic::Translate and a cell"


def test_bindings_forward_the_library_refusal():
    reference = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    mobile = reference + np.array([1.0, 0.0, 0.0])
    cell = np.eye(3) * 10.0
    with pytest.raises(ValueError, match=MOTION):
        fit(reference, mobile, parity="improper", motion="translation_only")
    with pytest.raises(ValueError, match=MOTION):
        fit([], [], parity="improper", motion="translation_only")
    with pytest.raises(ValueError, match=MOTION):
        fit_batch(
            np.zeros((0, 3)),
            np.zeros((0, 3)),
            parity="improper",
            motion="translation_only",
        )
    with pytest.raises(ValueError, match=MOTION):
        rmsd(reference, mobile, parity="improper", motion="translation_only")
    direct = rmsd(
        reference,
        mobile,
        pair_mode="direct",
        parity="improper",
        motion="translation_only",
    )
    assert direct > 0.0
    with pytest.raises(ValueError, match=MOTION):
        rmsd_matrix(
            np.vstack([reference, reference]),
            3,
            parity="improper",
            motion="translation_only",
        )
    matrix = rmsd_matrix(
        np.vstack([reference, reference]),
        3,
        pair_mode="direct",
        parity="improper",
        motion="translation_only",
    )
    assert matrix.shape == (2, 2)
    assert matrix[0, 0] == 0.0
    with pytest.raises(ValueError, match=MOTION):
        rmsd_matrix(
            np.zeros((0, 3)),
            0,
            parity="improper",
            motion="translation_only",
        )
    empty = rmsd_matrix(
        np.zeros((0, 3)),
        0,
        pair_mode="direct",
        parity="improper",
        motion="translation_only",
    )
    assert empty.shape == (0, 0)
    with pytest.raises(ValueError, match=CELL):
        fit(
            reference,
            mobile,
            cell_reference=cell,
            pbc_reference=True,
            parity="improper",
            periodic="translate",
        )
    free = fit(reference, mobile, parity="improper", periodic="translate")
    assert math.isfinite(free["rmsd"])
    proper = fit(reference, mobile, parity="proper", motion="translation_only")
    assert proper["rmsd"] < 1e-8
    with pytest.raises(ValueError, match=MOTION):
        match(
            reference,
            mobile,
            fit={"parity": "improper", "motion": "translation_only"},
        )
