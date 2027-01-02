"""Render with fully synthetic comparisons, including zero denominators."""

import pytest

pytest.importorskip("matplotlib")


def test_advantage_image():
    from .test_advantage import dummy
    from .advantage_report import movement
    from .advantage_figure import render

    counts, arms = dummy()
    v = render(arms, movement(counts, arms))
    assert v.startswith(b"\x89PNG") and len(v) > 30000
