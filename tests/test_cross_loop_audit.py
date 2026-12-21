from importlib import import_module

import numpy as np
import pandas as pd
import pytest

audit = import_module("experiments.cross-loop-prediction-seed11.audit")


def inputs():
    folds, switches, receipts = [], [], []
    for name, k in [("state", 4), ("paired", 2)]:
        label = dict(i=1, arm=name)
        for f in range(4):
            folds.append(
                label
                | dict(
                    fold=f,
                    alpha=0.2 if f < k else np.nan,
                    calibrated=0.0101 if f < k else np.nan,
                    old_kl=0.012 if f < k else np.nan,
                    peak_old_kl=0.08 if f < k else 0.008,
                    trials=4 if f < k else 0,
                    nonmonotone=0,
                    old_questions=32,
                    new_questions=10 + int(f == 0),
                )
            )
        switches.append(
            label
            | dict(
                complete=int(k == 4),
                matched_folds=k,
                old_kl=0.012 if k == 4 else np.nan,
                new_change_pp=2.5 if k == 4 else np.nan,
            )
        )
        receipts.append(label | dict(n_generated=k * 42 + 1, n_old=32 * k, n_new=10 * k + 1))
    return [pd.DataFrame(x) for x in (folds, switches, receipts)]


def test_audit_counts_actual_responses_in_partial_folds():
    assert audit.alignment(*inputs()) == (6, 1, 192, 62)


@pytest.mark.parametrize(
    "index, row, col, value",
    [
        (0, 7, "alpha", 0),
        (0, 7, "peak_old_kl", 0.011),
        (0, 7, "fold", 1),
        (0, 4, "new_questions", 10),
        (1, 1, "new_change_pp", 0),
        (1, 0, "matched_folds", 3),
        (2, 1, "n_old", 128),
        (2, 1, "n_generated", 169),
    ],
)
def test_mixed_manifests_must_fail(index, row, col, value):
    data = inputs()
    data[index].at[row, col] = value
    with pytest.raises(ValueError):
        audit.alignment(*data)


def test_score_units_and_turnover_arithmetic():
    df = pd.DataFrame([dict(anchor=56, score=55, change_pp=-1, loss_pp=4, gain_pp=3)])
    audit.scores(df)
    for field in df.columns:
        bad = df.copy()
        bad.loc[0, field] += 1
        with pytest.raises(ValueError):
            audit.scores(bad)


def test_count_selected_old_cost_without_cancellation():
    a, b = [np.array(x) for x in [[0.008, 0.012], [0.012, 0.008]]]
    q = audit.cost_difference(a, b)
    assert q["signed"] == pytest.approx(0)
    assert q["absolute"] == pytest.approx(0.004)
    assert q["max_absolute"] == pytest.approx(0.004)
    with pytest.raises(ValueError):
        audit.cost_difference(a, [np.nan, 0.009])
    assert audit.cost_difference([], [])["absolute"] is None
