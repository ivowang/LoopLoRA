from importlib import import_module

import numpy as np
import pandas as pd
import pytest

m = import_module("experiments.cross-loop-prediction-seed11.matched_report")


def example():
    main = dict(
        arms=np.array(["state", "paired"]),
        task=np.repeat([0, 1, 2], [4, 8, 4]),
        fold=np.tile(np.arange(4), 4),
    )
    main["held_kl"] = np.stack(
        [np.array([0.01] * 4 + [0.04] * 8 + [0.25] * 4), np.array([0.02] * 4 + [0.06] * 8 + [0.2] * 4)]
    )
    main["held_gain"] = main["held_kl"] * 2
    cnt = np.zeros((2, 4, 2, 4), np.int64)
    cnt[..., 1] = np.arange(1, 5).reshape(1, 4, 1) * 48
    cnt[..., 3] = np.arange(1, 5).reshape(1, 4, 1) * 98304
    cnt[..., 0] = 3
    data = dict(kl=main["held_kl"][::-1], gain=main["held_gain"][::-1], counts=cnt)
    data["fixed_kl"] = data["kl"] / 5
    data["fixed_gain"] = data["gain"] / 3
    paths = pd.DataFrame(
        [dict(arm=a, fold=f, alpha=(j + 1) * (f + 1) * 1e-5) for j, a in enumerate(m.ARMS) for f in range(4)]
    )
    return main, data, paths


def test_selected_routes_align_arms_and_keep_task_and_coordinate_weights_separate():
    x, y, p = example()
    rows, folds = m.aggregate("inkling-trace", 2, x, y, p)
    assert len(rows) == 4 and len(folds) == 16
    row = rows[0]
    assert row["arm"] == "paired" and row["side"] == "old"
    assert row["kl"] == pytest.approx(0.04)
    assert row["fixed_kl"] == pytest.approx(0.008)
    assert row["fraction_expert_sets"] == pytest.approx(12 / 480)
    assert row["alpha_min"] == pytest.approx(0.00001)
    assert row["alpha_max"] == pytest.approx(0.00004)
    assert rows[1]["gain"] == pytest.approx(0.4)
    assert rows[2]["kl"] == pytest.approx(0.025)


def test_selected_routes_reject_reordered_responses_wrong_counts_and_missing_doses():
    x, y, p = example()
    for bad in [
        dict(kl=y["kl"][::-1]),
        dict(fixed_kl=-y["kl"]),
        dict(counts=y["counts"] + 1),
        dict(gain=y["gain"] + 1e-11),
    ]:
        with pytest.raises(ValueError):
            m.aggregate("inkling-trace", 2, x, y | bad, p)
    for q in (p.iloc[1:], p.assign(alpha=0), p.assign(fold=0)):
        with pytest.raises(ValueError):
            m.aggregate("inkling-trace", 2, x, y, q)
