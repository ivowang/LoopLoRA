"""Paired intervals must preserve each benchmark's score definitions and task weights."""

from importlib import import_module

import numpy as np
import pytest

u = import_module("experiments.fisher-paths-seed11.uncertainty")


def test_pair_both_stages_and_all_arms_with_equal_task_weights():
    # Each array is (examples, 2), with acquisition and final scores on [0,1].
    a = {"a": np.array([[1.0, 0.0]]), "b": np.zeros((20, 2)), "c": np.ones((5, 2))}
    b = {"a": np.array([[0.0, 1.0]]), "b": np.zeros((20, 2)), "c": np.zeros((5, 2))}
    groups = [np.arange(n) for n in (1, 20, 5)]
    result = u.intervals(list(a), {"x": a, "y": b}, groups, {"c": ("x", "y")})
    assert result["c"]["A"]["delta"] == pytest.approx(0.0)
    assert result["c"]["I"]["delta"] == pytest.approx(200 / 3)
    for v in result["c"]["BWT"].values():
        assert v == pytest.approx(-100.0)
    expected = {"c": {"A": 0.0, "I": 200 / 3, "BWT": -100.0}}
    u.check(result, expected)
    with pytest.raises(ValueError):
        u.check(result, {"c": expected["c"] | {"BWT": 100.0}})
    result["c"]["A"]["prompt_upper"] = float("nan")
    with pytest.raises(ValueError):
        u.check(result, expected)
    a["c"][0, 1] = 0.0
    with pytest.raises(ValueError):
        u.intervals(list(a), {"x": a, "y": b}, groups, {"c": ("x", "y")})


def test_pairs_keep_question_identity_and_measure_interaction():
    same = {"small": np.eye(2), "last": np.zeros((3, 2))}
    other = {"small": np.array([[0.0, 0.0], [1.0, 1.0]]), "last": np.zeros((3, 2))}
    groups = [np.zeros(2, dtype=int), np.arange(3)]
    pairs = {"multi-path": ("a", "b"), "final-path": ("c", "b")}
    result = u.intervals(list(same), {"a": same, "b": same, "c": other}, groups, pairs)
    assert all(value == 0 for metrics in result["multi-path"].values() for value in metrics.values())
    assert result["interaction"]["I"]["lower"] < 0 < result["interaction"]["I"]["upper"]
    assert result["interaction"]["I"]["prompt_lower"] == result["interaction"]["I"]["prompt_upper"] == 0
    assert result["interaction"]["A"]["lower"] == result["interaction"]["A"]["upper"] == 0.0


def test_each_score_uses_the_saved_order_and_reproduces_the_full_task(tmp_path):
    rows = [{"id": "1", "target": "A"}, {"id": "2", "target": "B"}]
    answers = [{"id": "1", "prediction": "A yes"}, {"id": "2", "prediction": "C no"}]
    path = tmp_path / "ScienceQA.json"
    u.run.write_json(path, answers)
    data = {
        "count": 2,
        "score": 0.5,
        "predictions_sha256": u.run.dataset_hash(path),
        "ids_sha256": u.protocol.digest(["1", "2"]),
    }
    assert np.array_equal(u.individual(path, "ScienceQA", rows, data), [1.0, 0.0])
    for bad in ({"score": 0.25}, {"count": 3}, {"ids_sha256": "0" * 64}):
        with pytest.raises(ValueError):
            u.individual(path, "ScienceQA", rows, data | bad)
    with pytest.raises(ValueError):
        u.individual(path, "ScienceQA", rows[::-1], data)
