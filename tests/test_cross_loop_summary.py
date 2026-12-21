from importlib import import_module
from types import SimpleNamespace
import numpy as np
import pytest

s = import_module("experiments.cross-loop-prediction-seed11.summary")
es = import_module("experiments.cross-loop-prediction-seed11.estimates")


def design(draws=20):
    return es.Design(
        "demo", ["x", "y", "z"], [str(i) for i in range(12)], np.repeat(range(3), 4), draws=draws
    )


def test_partial_folds_never_contribute_to_an_equal_cost_contrast():
    available = {1: {"state", "paired"}, 2: set(es.CORE), 3: {"paired", "diff", "shuffle"}, 4: {"state"}}
    assert es.paired_indices(available, "state", "pair") == [1, 2]
    assert es.paired_indices(available, "state", "core") == [2]
    assert es.paired_indices(available, "diff", "pair") == [2, 3]


def test_conditionals_treat_the_old_tasks_equally_and_preserve_units():
    idx = design()
    labels = idx.task
    base = np.full(12, 0.5)
    scores = np.where(labels == 0, 1.0, np.where(labels == 1, 0.25, 0.0))
    vals = es.effects(base, scores, np.ones(12) * 0.01, np.arange(12) / 100.0)
    a = s.conditional(idx, vals, scores[-4:])
    assert np.allclose(a["old_change_pp"], 12.5)
    assert np.allclose(a["old_loss_pp"], 12.5)
    assert np.allclose(a["old_gain_pp"], 25.0)
    assert np.allclose(a["recent_change_pp"], -25.0)
    assert np.allclose(a["new_change_pp"], -50.0)
    assert np.allclose(a["new_half_score"], 0.0)
    assert a["new_nll_gain"][0] == pytest.approx(0.095)
    assert a["old_kl"][0] == pytest.approx(0.01)


def test_recompute_projection_metrics_with_answer_masks_and_age():
    idx = design()
    base = np.array([[1.0, 2.0], [2.0, 4.0], [8.0, 1.0]])
    den = np.repeat(base, 4, axis=0)[:, :, None]
    numerator = np.repeat(base * np.array([0.25, 0.5, 0.75])[:, None], 4, axis=0)[:, :, None]
    pair = SimpleNamespace(keys=["core.6.q_proj", "core.6.v_proj"], depth=2)
    m, details = s.energy_rows(idx, pair, numerator, den)
    assert m["eta_old"] == pytest.approx((0.25 + 1) / 3)
    assert m["eta_recent"] == pytest.approx(0.5)
    assert m["eta_new"] == pytest.approx(0.75)
    assert m["gap"] == pytest.approx(0.75 - 1.25 / 3)
    assert [x["projection"] for x in details] == ["q", "v"]
    assert details[0]["transition"] == "1-2"
    assert details[1]["layer"] == 6


@pytest.mark.parametrize("selected", [[0, 1, 2, 3], [0, 2], []])
def test_half_batches_and_missing_folds_reconcile_in_every_row(selected):
    from collections import defaultdict

    r = object.__new__(s.Report)
    r.idx = design()
    r.pair = SimpleNamespace(i=2)
    r.key = dict(group="example", i=2, recent="y", new="z")
    r.fold = np.arange(12) % 4
    r.new = np.arange(8, 12)
    r.signal, r.coverage, r.matched, r.out = {}, {2: set()}, {}, defaultdict(list)
    base = dict(primary=np.zeros(12), half=np.zeros(4), stripped=np.zeros(4))
    keep = np.isin(r.fold, selected)
    point = dict(
        primary=np.where(keep, 0.4, np.nan),
        half=np.where(keep[-4:], 0.5, np.nan),
        stripped=np.where(keep[-4:], 0.3, np.nan),
        changed=np.ones(4),
    )
    rec = dict(
        matches=[
            dict(
                fold=k,
                alpha=0.5 if k in selected else None,
                achieved=0.01 if k in selected else None,
                nonmonotone=False,
                curve=[0.0, 0.01],
                trials=[],
            )
            for k in range(4)
        ]
    )
    arr = dict(held_kl=np.where(keep, 0.012, np.nan), held_gain=np.where(keep, 0.1, np.nan))
    r.panel("paired", base, point, rec, arr)
    row = r.out["switches"][0]
    assert row["matched_folds"] == len(selected)
    for x in r.out["folds"]:
        if x["fold"] in selected:
            assert x["new_change_pp"] == pytest.approx(40)
        else:
            assert x["new_change_pp"] is None
    if len(selected) == 4:
        assert row["new_half_change_pp"] == pytest.approx(50)
        assert row["new_change_pp"] == pytest.approx(40)
        assert row["old_loss_pp"] == 0
    else:
        assert row["new_half_change_pp"] is row["new_change_pp"] is None
    assert bool(r.coverage[2]) == (len(selected) == 4)


def test_format_counts_separate_unchanged_normalized_text_and_rest():
    original = [" a", " b ", " c", "d"]
    edited = ["a", " b ", "d ", "f"]
    base = np.array([0.0, 0.0, 0.0, 1.0])
    point = np.array([1.0, 0.0, 0.0, 0.0])
    stripped = np.array([1.0, 0.0, 0.0, 0.0])
    r = s.format_counts(original, edited, base, point, stripped)
    assert r["boundary_changes"] == 1
    assert r["same_stripped"] == 2 and r["same_text"] == 1
    assert r["leading_or_trailing"] == 2
    assert r["same_stripped_gain_pp"] == 25 and r["other_gain_pp"] == -25
    assert r["score"] == 25
    with pytest.raises(ValueError):
        s.format_counts(original, edited, base, point[:2], stripped)
    with pytest.raises(ValueError):
        s.format_counts(original, edited, base, np.full(4, np.nan), stripped)
