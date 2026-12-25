"""The exploratory whitespace check must not change any official scores."""
import numpy as np
import pytest

from experiments.shared_loop import whitespace as ws


def test_whitespace_requires_letter_for_letter_after_stripping_only_the_ends():
    t = ["A", "B ", "10 0", "C", "9", "D"]
    y = [" A\n", "B", "100", "", "9", "D because"]
    raw = np.array([0, 0, 0, 0, 1, 0])
    assert ws.trimmed("FOMC", y, t, raw).tolist() == [1, 1, 0, 0, 1, 0]
    with pytest.raises(ValueError):
        ws.trimmed("ScienceQA", y, t, raw)
    with pytest.raises(ValueError):
        ws.trimmed("FOMC", y, t, np.ones(len(raw)))
    with pytest.raises(ValueError):
        ws.trimmed("FOMC", ["  "], ["  "], np.array([1]))


def test_joint_bootstrap_columns_exclude_last_item_from_old_tasks_only():
    # Older task goes from .9 to .4 via .6, the last score is .8.
    older = ws.columns(np.array([.9]), np.array([.6]), np.array([.4]), 2, False)
    last = ws.columns(np.array([.8]), None, np.array([.8]), 2, True)
    result = ((older + last) / 2)[0]
    assert dict(zip(ws.METRICS, result, strict=True)) == pytest.approx(
        dict(F=60., I=85., L=50., oldF=40., oldI=90., last=80., boundary=-20.))
    with pytest.raises(ValueError):
        ws.columns(np.array([.8]), None, np.array([.1]), 2, True)
    with pytest.raises(ValueError):
        ws.columns(np.array([.8]), None, np.array([.1]), 2, False)


def test_same_clusters_and_draws_for_the_change_in_contrasts():
    # Scores change by exactly 1/2 of the old contrast on each item.
    x = np.array([[0., 1.], [1., 1.], [1., 0.]])
    clusters = [np.array([0, 0, 1]), np.array([0, 1, 1])]
    result = ws.bootstrap([x, x], [x/2, x/2], clusters, draws=50)
    assert result.shape == (3, 2, 3)  # scoring rule, flattened metric, estimate and bounds
    assert result[0, :, 0] == pytest.approx([2/3, 2/3])
    assert result[0] == pytest.approx(2 * result[1])
    assert result[1] == pytest.approx(result[2])
    original = ws.bootstrap([x, x], [x, x], clusters, draws=50)
    assert np.count_nonzero(original[2]) == 0
    with pytest.raises(ValueError):
        ws.bootstrap([x, x], [x], clusters)


def test_previous_intersection_is_frozen_at_strict_correct_even_under_rescoring():
    # Previous, strict final, and trimmed final. The third row was not jointly acquired.
    x = np.array([[1, 0, 1], [1, 0, 0], [0, 0, 1]])
    y = np.array([[1, 1, 1], [1, 0, 1], [1, 1, 1]])
    raw, revised = ws.retained(x, y)
    assert raw == dict(common=2, retained_both=0, only_treatment=0, only_control=1, lost_both=1)
    assert revised == dict(common=2, retained_both=1, only_treatment=0, only_control=1, lost_both=0)
