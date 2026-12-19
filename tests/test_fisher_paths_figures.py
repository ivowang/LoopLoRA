"""Source and sign checks for the static paper figures."""

from importlib import import_module

import pytest

figures = import_module("experiments.fisher-paths-seed11.figures")


def test_both_generation_and_drift_intervals_have_display_units():
    group = {
        "effects": {"refinement": {"A": -0.5, "R": -0.001}},
        "score_intervals": {"refinement": {"A": {"delta": -0.5, "lower": -1.0, "upper": 0.3}}},
        "paired": {"refinement": {"all": {"R": {"delta": -0.001, "lower": -0.002, "upper": 0.002}}}},
    }
    assert figures.contrast(group, "refinement", "A") == pytest.approx((-0.5, -1.0, 0.3))
    assert figures.contrast(group, "refinement", "R") == pytest.approx((-1.0, -2.0, 2.0))
    group["score_intervals"]["refinement"]["A"]["delta"] = -0.05
    with pytest.raises(ValueError):
        figures.contrast(group, "refinement", "A")


def test_shared_axis_limits_include_every_whisker_in_original_units():
    intervals = {
        "A": [(0.2, -0.1, 0.3)],
        "I": [(0.5, 0.1, 0.9)],
        "BWT": [(-1.2, -3.8, 1.5)],
        "M": [(-10.0, -65.0, -3.2)],
        "R": [(-0.1, -0.2, 0.1)],
    }
    limits = figures.axis_limits(intervals)
    assert limits["A"] == limits["I"] == limits["BWT"]
    assert 3.8 < limits["A"] < 5
    assert limits["R"] == limits["M"] and limits["R"] > 65
    intervals["M"] = [(1, 0, float("inf"))]
    with pytest.raises(ValueError):
        figures.axis_limits(intervals)


def test_figure_preserves_sign_and_paired_omission():
    group = {
        "model": "ouro",
        "bench": "trace",
        "order": ["a", "b", "last"],
        "effects": {"refinement": {"BWT": -2.0, "R": 0.002, "M": 0.006}},
    }
    rows = [
        {
            "model": "ouro",
            "bench": "trace",
            "reference": "ours-rank8",
            "subtract": "prediction-only",
            "contrast": "refinement",
            "task": t,
            "acquired": 4.0,
            "score": 4.0 - i,
            "forgetting": i,
            "M": 0.006,
            "R": i / 1000.0,
            "R_without_task": (4.0 - i) / 1000.0,
        }
        for i, t in [(3, "b"), (1, "a")]
    ]
    matrix = figures.old_tasks(group, rows)
    assert matrix[0] == pytest.approx([4.0, 3.0, -1.0, 6.0, 1.0, 3.0])
    assert matrix[1] == pytest.approx([4.0, 1.0, -3.0, 6.0, 3.0, 1.0])
    for broken in (rows[:1], rows + rows, rows[:1] + [rows[1] | {"R_without_task": 0.12}]):
        with pytest.raises(ValueError):
            figures.old_tasks(group, broken)
    with pytest.raises(ValueError):
        figures.old_tasks(group | {"effects": {"refinement": {"BWT": 2.0, "R": 0.002, "M": 0.006}}}, rows)
