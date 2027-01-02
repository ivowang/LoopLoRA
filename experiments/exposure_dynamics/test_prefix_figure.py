"""The plots use aggregate-only histories without model access."""

import pytest

pytest.importorskip("matplotlib")


def test_views_from_public_counts():
    from .prefix import build, existing
    from .prefix_figure import render

    images = render(build(existing()))
    assert set(images) == {"prefix-origins", "prefix-control", "prefix-common"}
    assert all(v.startswith(b"\x89PNG") and len(v) > 20000 for v in images.values())
