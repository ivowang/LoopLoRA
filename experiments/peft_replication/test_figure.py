"""Exercise the publication layout in the optional Matplotlib environment."""
from math import isnan, nan

import pytest

from .figure import draw
from .protocol import GRID, settings


@pytest.mark.parametrize("tag,packed", [("ouro-trace", False), ("ouro-trace", True),
                                        ("inkling-crg", False), ("inkling-trace", False)])
@pytest.mark.parametrize("points", [GRID[:1] + GRID[2:3], GRID])
def test_single_panel_footnote_and_gaps(tag, packed, points):
    mpl = pytest.importorskip("matplotlib")
    mpl.use("Agg")
    from matplotlib import pyplot as plt
    _, _, tasks, _ = settings(tag)
    values = [[float(i) if n in points else nan for n in GRID] for i in range(len(tasks))]
    with mpl.rc_context({"font.family": "DejaVu Sans", "font.size": 11}):
        fig = draw(tag, points, {"mixed": values}, ("mixed",), packed=packed)
        try:
            note = fig.texts[0]
            assert ("budgets verified" in note.get_text()) == (points != GRID)
            if tag == "ouro-trace":
                assert ("Packed comparison" if packed else "Native SDPA") in note.get_text()
            assert note.get_window_extent().y1 < fig.legends[0].get_window_extent().y0
            curves = fig.axes[0].lines[1:]  # Omit the one-epoch marker.
            assert len(curves) == len(tasks)
            assert all(tuple(n for n,y in zip(GRID, line.get_ydata(), strict=True)
                             if not isnan(y)) == points for line in curves)
        finally:
            plt.close(fig)
