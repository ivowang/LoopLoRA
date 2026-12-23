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
