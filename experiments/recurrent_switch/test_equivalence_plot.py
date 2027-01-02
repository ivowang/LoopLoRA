import numpy as np
import pytest

pytest.importorskip("matplotlib")


@pytest.mark.parametrize("mode", ["zero", "independent", "skewed"])
def test_equivalence_panels(mode):
    from .equivalence import tables
    from .frontier_math import SHAPE
    from .equivalence_plot import bars, control
    from .role_figures import paint

    rng = np.random.default_rng(20270102)
    y = rng.integers(0, 2, SHAPE)
    if mode == "zero":
        y[:] = 0
    elif mode == "skewed":
        y[:, :, :150, :] = 0
    for fn in (bars, control):
        raw = paint(fn, tables(y))
        assert raw.startswith(b"\x89PNG") and len(raw) > 20000
