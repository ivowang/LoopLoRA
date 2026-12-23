"""Post hoc paired score intervals and direction of CRG answer changes."""

import numpy as np
import pytest

from experiments.working_memory import paired


def test_paired_old_task_history_preserves_the_denominator():
    old = np.array([[1, 0], [1, 1], [0, 1], [1, 0]], dtype=float)
    assert paired.transitions(old) == dict(n=4, before=3, after=2, lost=2, gained=1, net=-1)
    assert paired.transitions(old[:, ::-1])["net"] == 1


@pytest.mark.parametrize("bad", [np.empty((0, 2)), np.ones((5, 1)), np.array([[1, .5]]),
                                 np.array([[np.nan, 0.]])])
def test_transitions_require_aligned_binary_questions(bad):
    with pytest.raises(ValueError):
        paired.transitions(bad)


def test_joint_minus_control_intervals_and_separate_last_task():
    order = ["old", "end"]
    clusters = [np.array([0, 0]), np.array([0, 1])]
    treated = {"old": np.array([[1., 0.], [0., 1.]]), "end": np.ones((2, 2))}
    original = {"old": np.array([[1., 0.], [1., 0.]]), "end": np.zeros((2, 2))}
    arms = {"wm": original, "wm-inflora": original, "inflora": original,
            "wm-lora": treated, "lora": original}
    stats = {a: dict(average=.0, immediate=.5, bwt=-1.) for a in arms}
    stats["wm-lora"] = dict(average=.75, immediate=.75, bwt=0.)
    terms = paired.contrasts(order, arms, clusters, stats)
    assert len(terms) == 4
    joint = terms["wm-lora/lora"]
    assert joint["A"]["delta"] == 75
    assert joint["I"]["delta"] == 25
    assert joint["BWT"]["delta"] == 100
    assert joint["A"]["lower"] < joint["A"]["upper"]
    assert joint["A"]["prompt_lower"] == joint["A"]["prompt_upper"] == 75
    changes = paired.final_changes(order, treated, original)
    assert changes["old"]["net"] == 1 and changes["last"]["net"] == 2
    stats["wm-lora"]["average"] = .65
    with pytest.raises(ValueError, match="point estimate"):
        paired.contrasts(order, arms, clusters, stats)


def test_prompt_cluster_ids_match_the_actual_evaluated_token_lists():
    ids = [[2, 3], [2, 5], [2, 3]]
    labels = paired.uncertainty.analysis.clusters(ids)
    assert labels.tolist() == [0, 1, 0]


def test_old_final_intervals_exclude_last_and_use_equal_task_weights():
    older = {"one": np.array([[0., 1.], [0., 0.]]), "two": np.zeros((1, 2)), "end": np.ones((3, 2))}
    reference = {task: np.zeros_like(values) for task, values in older.items()}
    inputs = {arm: (older if arm == "wm-inflora" else reference) for arm in paired.SERIES}
    clusters = [np.array([0, 0]), np.array([0]), np.array([0, 1, 2])]
    result = paired.old_intervals(list(older), inputs, clusters)
    info = result["wm-inflora/inflora"]
    assert info["delta"] == 25.
    assert info["lower"] == 0. and info["upper"] == 50.
    assert info["prompt_lower"] == info["prompt_upper"] == 25.
    older["end"][:] = 0.
    assert paired.old_intervals(list(older), inputs, clusters) == result


def test_published_old_intervals_match_the_unrounded_task_breakdown():
    import csv
    import json

    def values(name):
        with (paired.OUTPUT / name).open(newline="") as src:
            rows = list(csv.DictReader(src))
        assert len(rows) == 16
        return {(r["model"], r["benchmark"], r["treatment"], r.get("control", r.get("baseline"))): r for r in rows}

    old = values("old-tasks.csv")
    bands = values("old-final-intervals.csv")
    assert len(bands) == 16 and bands.keys() == old.keys()
    data = json.loads((paired.OUTPUT / "paired.json").read_bytes())["settings"]
    for key, r in bands.items():
        m, b, a, base = key
        term = data[f"{m}-{b}"]["old_final"][f"{a}/{base}"]
        assert term == {k: float(r[k]) for k in term}
        assert term["delta"] == pytest.approx(float(old[key]["old_final"]), abs=1e-9)
        assert term["lower"] <= term["upper"] and term["prompt_lower"] <= term["prompt_upper"]
