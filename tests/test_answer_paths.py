from itertools import product

import numpy as np
import pytest

from experiments.long_training_retention import answer_paths as paths


def test_binary_scores_recover_each_mixed_acquired_final_outcome():
    scores = np.array(list(product((0, 100), repeat=3)))
    np.testing.assert_array_equal(paths.partition(scores), np.eye(8) * 100)


def test_partial_scores_match_threshold_integration_without_discretizing_real_results():
    scores = np.array([[80, 70, 20], [30, 100, 60], [0, 0, 0], [25, 30, 90], [20, 10, 35]])
    masks = (scores[:, None, :] > np.arange(100)[None, :, None]) @ [4, 2, 1]
    brute = np.array([np.bincount(row, minlength=8) for row in masks])
    np.testing.assert_allclose(paths.partition(scores), brute)


def test_loss_on_a_mixed_success_distinguishes_preexisting_from_newly_earned_points():
    # Mixed 80, immediate 70, final 20. Lost interval (20,70], of which (40,70] was new.
    scores = np.array([[80.0, 70.0, 20.0], [100, 100, 0], [0, 100, 0], [50, 0, 100]])
    before = np.array([40, 100, 0, 0])
    np.testing.assert_allclose(paths.newly_lost(scores, before), [30, 0, 0, 0])


def test_denominator_is_gross_mixed_advantage_with_equal_task_weights():
    # Task 1 has nine losses. Task 2 has one mixed-only item and nine sequential-only.
    first = np.array([[100, 100, 0]] * 9)
    second = np.array([[100, 0, 0]] + [[0, 100, 100]] * 9)
    mix = np.mean([paths.partition(block).mean(axis=0) for block in (first, second)], axis=0)
    assert paths.share(mix) == pytest.approx(100 * 50 / 55)
    assert np.isnan(paths.share(paths.partition(np.array([[100, 0, 100]]))[0]))


def test_per_item_best_keeps_both_existing_gains_and_losses_without_creating_other_scores():
    scores = np.array([[70.5, 61.5, 20], [100, 0, 10], [0, 100, 0], [0, 5, 70]])
    best, residual = paths.two_readouts(paths.partition(scores))
    np.testing.assert_allclose(best, [61.5, 10, 100, 70])
    np.testing.assert_allclose(residual, [9, 90, -100, -70])
    avg = paths.describe(paths.partition(scores).mean(0))
    assert avg["best_AP"] == pytest.approx(np.maximum(scores[:, 1], scores[:, 2]).mean())
    assert avg["M_best_AP"] == pytest.approx(scores[:, 0].mean() - best.mean())


@pytest.mark.parametrize("bad", [np.zeros((1, 2)), np.zeros((0, 3)), [[100, 0, np.nan]], [[100.1, 0, 0]]])
def test_reject_invalid_scores(bad):
    with pytest.raises(ValueError):
        paths.partition(np.array(bad))


def test_comparing_models_on_identical_questions_does_not_confuse_retention_and_relearning():
    base = np.array(
        [
            [100, 100, 0, 0, 0, 100, 0, 0],
            [100, 100, 0, 0, 1, 100, 0, 100],
            [0, 0, 0, 0, 2, 0, 0, 0],
            [0, 100, 100, 100, 3, 100, 100, 0],
        ]
    )
    protected = base.copy()
    protected[:, 1:3] = [[100, 100], [0, 100], [100, 100], [100, 0]]
    row = paths.matched_binary(base, protected)
    assert (row["both"], row["left_only"], row["right_only"]) == (2, 1, 1)
    assert row["both_lost_left"] == row["both_lost_right"] == 1
    assert row["left_110"] == row["right_final_on_left_110"] == 2
    assert row["right_both_on_left_110"] == row["left_new_110"] == 1
    with pytest.raises(ValueError):
        paths.matched_binary(base, protected[::-1])
