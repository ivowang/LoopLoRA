from importlib import import_module
import numpy as np
import pytest

r = import_module("experiments.cross-loop-prediction-seed11.resolution")


def synthetic():
    task = np.repeat([0, 1, 2], 16)
    fold = np.arange(len(task)) % 4

    def value(x):
        a = np.where(task < 2, 0.04 * (1 - np.exp(-1e5 * x)), 10 * x)
        return a

    obs = np.stack([value(x) for x in r.GRID])
    return task, fold, value, obs


def test_grid_extends_without_moving_the_original_knots():
    assert r.GRID[0] == 0 and r.GRID[-len(r.ev.GRID) + 1 :] == r.ev.GRID[1:]
    assert 0 < r.GRID[1] <= 2.0**-30
    assert (np.diff(r.GRID) > 0).all()
    assert len(r.GRID) == len(r.ev.GRID) + len(r.SMALL)


def test_zoom_cost_selection_is_old_only_and_replayable():
    task, fold, value, obs = synthetic()
    original = np.stack([value(a) for a in r.ev.GRID])
    assert r.ev.choose(original, task, fold, 0, lambda x, fs: value(x))["alpha"] == 0

    def evaluate(x, fs):
        y = value(x)
        assert len(fs) == 3
        return np.where((task < 2) & np.isin(fold, fs), y, np.nan)

    matches = r.select(obs, task, fold, evaluate)
    assert all(0 < m["alpha"] < 1.0e-4 for m in matches)
    assert max(abs(m["achieved"] - 0.01) for m in matches) < 0.002
    r.replay(obs, task, fold, matches)
    obs[:, task == 2] += np.arange(len(obs))[:, None] * 1.0e7
    assert matches == r.select(obs, task, fold, evaluate)
    matches[2]["alpha"] = 0.0
    with pytest.raises(ValueError):
        r.replay(obs, task, fold, matches)


def test_unreachable_folds_are_never_filled_even_in_the_supplement():
    task, fold, _, obs = synthetic()
    obs[...] = 0
    matches = r.select(obs, task, fold, lambda *a: 1 / 0)
    assert not any(m["alpha"] is not None for m in matches)
    r.replay(obs, task, fold, matches)
    matches[0]["trials"] = [(0.1, 0.03)]
    with pytest.raises(ValueError):
        r.replay(obs, task, fold, matches)


def test_flags_depend_on_original_scale_selection_only():
    masks = {a: [0.2] * 4 for a in r.PRIMARY}
    assert not r.flagged(masks)
    masks["state"] = [None] * 4
    assert not r.flagged(masks)
    masks["all"] = [0.0, 0.01, 0.01, 0.01]
    assert r.flagged(masks)
    masks.pop("diff")
    with pytest.raises(ValueError):
        r.flagged(masks)


def test_zero_hook_must_really_run_instead_of_serving_cached_anchors():
    import torch
    from types import SimpleNamespace
    from unittest.mock import patch
    import contextlib

    calls = []

    class Batch:
        def hidden(self, be, depth):
            calls.append(depth)
            return torch.zeros(2)

    panel = SimpleNamespace(
        groups={j: (None, Batch()) for j in range(4)}, depth=3, ref={j: torch.zeros(2) for j in range(4)}
    )
    with patch.object(r.ev, "inject", return_value=contextlib.nullcontext()) as injected:
        r.zero_check(None, panel, None)
        injected.assert_called_once_with(None, None, 0.0, 3)
        assert calls == [3] * 4
        panel.ref[2][0] = 1
        with pytest.raises(ValueError):
            r.zero_check(None, panel, None)


def test_folds_share_the_trigger_across_arms_without_using_other_folds():
    masks = {name: [0.1] * 4 for name in r.PRIMARY}
    masks["diff"][2] = 0.0
    assert r.triggers(masks) == [False, False, True, False]
    task, fold, value, obs = synthetic()
    m = r.select(obs, task, fold, lambda x, fs: value(x), r.triggers(masks))
    assert [z["alpha"] > 0 for z in m] == r.triggers(masks)
    r.replay(obs, task, fold, m, r.triggers(masks))
