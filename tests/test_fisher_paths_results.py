"""Reconstruct published results independently of checkpoints, including old reference scores."""
from copy import deepcopy
from importlib import import_module

import pytest

pkg = "experiments.fisher-paths-seed11"
results = import_module(pkg + ".results")


@pytest.mark.parametrize("model,bench", results.GROUPS)
def test_existing_arms_rebuild_published_budgets_and_scores(model, bench):
    for arm in results.ARCHIVED:
        data = results.existing(model, bench, arm)
        metrics = results.check_grid(data, model, bench, arm)
        assert metrics["average"] == data["run"]["metrics"]["average"]
        assert len(metrics["per_task"]) == (8 if bench == "trace" else 10)
        results.check_exposure(data, model, bench, arm)


def test_wrong_scores_order_token_budget_and_ids_are_rejected():
    data = results.existing("ouro", "crg", results.MAIN)
    for key in ("score", "order", "count", "budget"):
        broken = deepcopy(data)
        if key == "budget":
            broken["run"]["training"]["1"]["tokens"] += 1
            with pytest.raises(ValueError):
                results.check_exposure(broken, "ouro", "crg", results.MAIN)
            continue
        if key == "order":
            broken["order"].reverse()
        else:
            broken["run"]["matrix"]["1"][broken["order"][0]][key] += 1
        with pytest.raises(ValueError):
            results.check_grid(broken, "ouro", "crg", results.MAIN)


def test_development_file_chain():
    proof = results.development()
    assert len(proof["runs"]) == 12
    assert sum(sum(x["counts"]) for x in proof["runs"].values()) == 240


def test_history_uses_training_updates_not_average_of_stages():
    stage = {"task":"a", "updates":2, "seconds":3.2, "mean_weighted_regularizer":0.}
    cal = {"trace_sum":3., "captured_trace_sum":2., "tokens":8, "seconds":1.}
    steps = {"1":stage | {"calibration":cal}, "2":stage | {"updates":6, "mean_weighted_regularizer":1.,
                                                      "calibration":cal | {"captured_trace_sum":1.}},
             "3":stage | {"mean_weighted_regularizer":2., "calibration":cal}}
    h = results.history(steps)
    assert h["regularizer"] == 1.25
    assert h["trace"] == 3. and h["retained"] == pytest.approx(5/9)
    assert h["calibration_seconds"] == 3.
    assert results.history({"1":stage,"2":stage})["trace"] is None
