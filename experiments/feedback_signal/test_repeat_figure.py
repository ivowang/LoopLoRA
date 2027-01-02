"""Cover empty conditionals and public-only figure generation."""

import pytest

pytest.importorskip("matplotlib")


def test_plot_ignores_missing_conditionals():
    from .test_repeated import fixtures
    from .repeated import summarize
    from .repeat_figure import render

    png = render(summarize(*fixtures()))
    assert png.startswith(b"\x89PNG") and len(png) > 20_000
    assert png == render(summarize(*fixtures()))
