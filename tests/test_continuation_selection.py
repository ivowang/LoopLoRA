"""Choosing a minimum must not let a candidate select its own reference."""
import numpy as np
import pytest


def test_candidate_minimum_precedes_reference_and_ties_choose_earliest():
    from experiments.loop_continuation.selection import compare
    pool = [{"k": 5, "lowrank": 2, "upper": 2}, {"k": 4, "lowrank": 2, "upper": 5},
            {"k": 3, "lowrank": 6, "upper": 1}]
    x = compare(pool, "lowrank", "upper")
    assert (x["chosen"], x["best"], x["n"], x["regret"]) == (4, 3, 3, 4)
    assert x["chosen_error"] == -3 and x["chosen_abs"] == 3
    assert np.isclose(x["pool_error"], 2 / 3) and np.isclose(x["pool_abs"], 8 / 3)
    pool[0]["upper"] = 5
    pool[-1]["upper"] = 7
    y = compare(pool, "lowrank", "upper")
    assert (y["chosen"], y["best"], y["hit"]) == (4, 4, 1)


@pytest.mark.parametrize("scores", [[], [1.], [2., np.nan], [np.inf, 1.]])
def test_no_singleton_or_nonfinite_choice(scores):
    from experiments.loop_continuation.selection import compare
    with pytest.raises(ValueError):
        compare([{"k": j, "x": x, "y": 1} for j,x in enumerate(scores)], "x", "y")


def test_step_uses_both_exit_paths_and_weights_tasks_equally():
    from experiments.loop_continuation.selection import step
    # Pool 2 questions at 1 and 4 at 3. Correct equally weighted mean 2, std 1.
    hist = {}
    for i, n, a in ((1, 2, 1), (2, 4, 3)):
        x = np.zeros((2,n,14))
        x[:,:,10] = a
        x[0,:,11], x[1,:,11] = 4, 6
        hist[i] = {"erosion": x}
    rows = np.zeros((2,33,14))
    rows[0,0,10:12] = [1,3]
    rows[1,0,10:12] = [-2,0]
    hist[2].update(merged_hashed=rows, merged_lowrank=rows * -1)
    x = step(hist)
    np.testing.assert_allclose([x["upper_before"], x["upper_after"]], [5,6])
    assert x["upper_sign"] == 1 and x["hashed_sign"] == 0
    assert x["lowrank_sign"] == -1 and x["lowrank_delta"] == -4
