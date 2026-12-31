"""`rounds` changes the default alternate refinement."""

import numpy as np
import pytest

from rgdesc.align import match


def test_rounds_applies_when_refine_is_left_at_its_default():
    reference = np.array(
        [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [1.1, 0.9, 0.05],
            [0.05, 1.2, -0.02],
            [0.4, 0.3, 0.8],
        ]
    )
    mobile = np.array(
        [
            [0.6783677743173111, 1.2073696933493099, 0.22467155726103805],
            [-0.4102873980120117, 0.8873574637012955, 0.14729377118911524],
            [0.4946534568453043, 0.2883989693435811, 0.8843038592731787],
            [1.1920530784658396, 0.47158935217354425, 0.19008174349330625],
            [0.3657551882367185, -0.1821309794670522, 0.03958406838589143],
        ]
    )
    default = match(reference, mobile, search="local")
    alone = match(reference, mobile, search="local", rounds=0)
    explicit = match(reference, mobile, search="local", refine="alternate", rounds=0)
    assert alone["fit"]["rmsd"] == pytest.approx(explicit["fit"]["rmsd"])
    assert np.array_equal(
        alone["correspondence"]["mobile"], explicit["correspondence"]["mobile"]
    )
    assert alone["fit"]["rmsd"] > default["fit"]["rmsd"] + 0.1
    with pytest.raises(ValueError, match="rounds"):
        match(reference, mobile, refine="once", rounds=1)
    with pytest.raises(ValueError, match="rounds"):
        match(reference, mobile, refine="none", rounds=1)
    with pytest.raises(ValueError, match="rounds"):
        match(reference, mobile, preset="published", rounds=1)
