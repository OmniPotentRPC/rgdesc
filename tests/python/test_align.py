"""The alignment submodule rejects bad input and maps a translated triangle."""

import numpy as np
import pytest

from rgdesc.align import apply, fit


def test_an_unknown_option_is_rejected():
    points = np.zeros((2, 3))
    with pytest.raises(ValueError, match="unknown solver"):
        fit(points, points, solver="jacobi")


def test_a_bad_shape_is_rejected():
    with pytest.raises(ValueError, match="shape"):
        fit(np.zeros((2, 2)), np.zeros((2, 3)))


def test_a_translation_has_no_residual():
    reference = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    mobile = reference + np.array([1.0, 0.0, 0.0])
    result = fit(reference, mobile, periodic="ignore")
    assert result["rmsd"] < 1e-8
    assert result["reflected"] is False
    placed = apply(result, mobile)
    assert np.allclose(placed, reference)
