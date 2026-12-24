from copy import deepcopy

import numpy as np
import pytest


def test_signed_path_average_and_identity():
    from experiments.shared_loop.sd_report import effects
    from experiments.shared_loop.sd_intervention import CELLS
    row = dict(zip(CELLS, (80., 70., 77., 50.), strict=True))
    result = effects(row)
    assert result == pytest.approx({"net": -30, "old": -18.5, "new": -11.5, "restore": 27,
                                    "disable": 20, "interaction": 17})
    for key in row:
        with pytest.raises(ValueError):
            effects(row | {key: float("nan")})
    with pytest.raises(ValueError):
        effects({"current_on": 42.})


def test_equal_switch_then_equal_task_reuses_repeated_prompts():
    from experiments.shared_loop.sd_report import aggregate_series
    series = [
        {"first": (["a", "b"], np.array([[1., 5.], [3., 7.]]))},
        {"first": (["a", "b"], np.array([[-2., -10.], [-6., -14.]])),
         "second": (["c"], np.array([[10., 2.]]))}
    ]
    out = aggregate_series(series, draws=300)
    assert out == pytest.approx(np.array([[2.5, 2.5, 2.5], [.5, .5, .5]]))
    bad = deepcopy(series)
    bad[1]["first"][0].reverse()
    with pytest.raises(ValueError):
        aggregate_series(bad, draws=300)


def test_sd_regrades_and_rejects_mutated_cells():
    from experiments.shared_loop.sd_report import regrade
    from experiments.shared_loop.sd_intervention import CELLS, grade, paired
    target = {"id": "i", "target": "a"}
    item = dict(id="i", generation={}, cells={})
    for key in CELLS:
        item["generation"][key] = {"prediction": "a", "finish_reason": "stop", "token_ids": [0]}
        item["cells"][key] = grade("C-STANCE", target, "a", "stop") | dict(nll=.2, kl=0., nll_first=.5, kl_first=0.)
    item["paired"] = paired(item["cells"])
    regrade("C-STANCE", target, item)
    for field, bad in (("score", -1), ("kl", 1.), ("nll_first", float("inf"))):
        copy = deepcopy(item)
        copy["cells"][CELLS[0]][field] = bad
        with pytest.raises(ValueError):
            regrade("C-STANCE", target, copy)
