"""Correspondence indices stay signed, so they can be added to other indices."""

import numpy as np

from rgdesc.align import assign


def test_assignment_indices_stay_signed_integers():
    reference = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
    found = assign(reference, reference)
    mixed = found["mobile"] + np.arange(2, dtype=np.int64)
    assert np.issubdtype(mixed.dtype, np.integer)
    assert reference[found["mobile"]].shape == (2, 3)
