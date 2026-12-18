"""Source and sign checks for the static paper figures."""

from importlib import import_module

import pytest

figures = import_module("experiments.fisher-paths-seed11.figures")


def test_figure_preserves_sign_and_paired_omission():
    group = {"model":"ouro", "bench":"trace", "order":["a","b","last"],
             "effects":{"refinement":{"BWT":-2., "R":.002, "M":.006}}}
    rows = [{"model":"ouro","bench":"trace","reference":"ours-rank8","subtract":"prediction-only",
             "contrast":"refinement", "task":t, "acquired":4., "score":4.-i, "forgetting":i,
             "M":.006,"R":i/1000., "R_without_task":(4.-i)/1000.} for i,t in [(3,"b"),(1,"a")]]
    matrix = figures.old_tasks(group,rows)
    assert matrix[0] == pytest.approx([4.,3.,-1.,6.,1.,3.])
    assert matrix[1] == pytest.approx([4.,1.,-3.,6.,3.,1.])
    for broken in (rows[:1], rows + rows, rows[:1]+[rows[1]|{"R_without_task":.12}]):
        with pytest.raises(ValueError):
            figures.old_tasks(group,broken)
    with pytest.raises(ValueError):
        figures.old_tasks(group | {"effects":{"refinement":{"BWT":2., "R":.002, "M":.006}}},rows)
