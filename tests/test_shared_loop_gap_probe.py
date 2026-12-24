import pytest
import torch


def test_gap_locations_include_all_outliers_without_resampling():
    from experiments.shared_loop.gap_probe import locations
    row = dict(tokens=[0]*8, top=[list(range(10))]*8, gaps=[0., 0., .2, .8, 1.01, .1, .05, 0.])
    rec = dict(records={"trained":[row, row | {"gaps":[.05]*8, "tokens":[15]+[0]*7}]})
    assert locations(rec) == [("trained", 0, 4), ("trained", 1, 0)]
    with pytest.raises(ValueError):
        locations(dict(records={"trained":[row | {"tokens":[0]*7}]}))


def test_gap_exact_replay_and_ranking():
    from experiments.shared_loop.gap_probe import ranking, replay
    row = torch.arange(21, dtype=torch.float32)
    result = ranking(row, 13)
    assert result["top"] == list(range(20, 10, -1))
    assert result["rank"] == 8 and result["gap"] == 7.
    with pytest.raises(ValueError):
        ranking(row*float("inf"), 0)
    prompt = [2,3,4]
    assert replay(prompt, list(range(8)), 4) == [2,3,4,0,1,2,3]
    with pytest.raises(ValueError):
        replay(prompt, list(range(8)), 8)
