import numpy as np
import pytest
from .test_compare import example
from .branches import joint, paths, pair_stats, tables


def test_reversal_no_recovery_excluded_and_ties_in_denominator():
    # X correct at every start. Middle 10,01,00,11. End 01,01,10,00.
    z = np.array([[1, 1, 1, 1], [1, 0, 0, 1], [0, 1, 0, 1], [0, 0, 1, 0], [1, 1, 0, 0]])
    cells = joint(z)
    assert cells.shape == (2, 2, 2, 2, 2) and cells.sum() == 4
    a = paths(cells[1], 1)
    assert (
        a["reverse"] == a["persist"] == a["new_split"] == 1
        and a["closed_both_miss"] == 0
    )
    assert a["lost"] == 4 and a["recovered"] == 2 and a["recover_pct_lost"] == 50
    assert a["recover_pct_all"] == 25
    assert paths(cells[0], 0)["recover_pct_lost"] == ""
    assert paths(cells[0], 0)["recover_pct_all"] == ""
    with pytest.raises(ValueError):
        joint(z * 2)
    with pytest.raises(ValueError):
        joint(z[:4])


def test_changing_seed_pairing_changes_reversal_and_null_product():
    u = np.array([1, -1, 0, 0] * 2)
    x = np.stack((u, -u, u))
    records = pair_stats(x, -x)
    assert len(records) == 11
    assert records[-2]["pairs"] == "same" and records[-2]["net"] == 50
    assert records[-1]["pairs"] == "cross" and records[-1]["net"] == pytest.approx(
        -50 / 3
    )
    assert records[-1]["means"] == 0
    assert records[-1]["cross_item"] == records[-1]["net"]
    r = pair_stats(np.ones_like(x), -np.ones_like(x))[-1]
    assert r["net"] == 100 and r["means"] == 100 and r["cross_item"] == 0
    assert r["align_middle"] == 100 and r["align_final"] == 100
    with pytest.raises(ValueError):
        pair_stats(x[:2], -x)
    with pytest.raises(ValueError):
        pair_stats(x * 2, -x)


def test_full_scaffolding_reversible_and_clustered():
    s = example()
    cells, history, direction = tables(s)
    assert len(cells) == 3 * 3 * 32
    assert len(history) == (3 + 1) * 3 * 2
    assert len(direction) == (3 * 7 + 1) * 11
    assert all(r["n"] == 108 for r in direction if r["first"] == "all")
    assert any(r["n"] == 71 for r in direction if r["task"] == "mmlu_grouped")
    for r in history:
        if r["start"] == 0:
            assert (
                r["recover_pct_lost"]
                == r["recover_pct_all"]
                == r["recovered"]
                == r["lost"]
                == ""
            )
        else:
            assert r["recovered"] == r["mid0_final1"]
        assert r["n_paths"] == r["n"] * 2
        assert (
            r["mid1_final1"] + r["mid0_final1"] + r["mid1_final0"] + r["mid0_final0"]
            == 2 * r["n"]
        )
        assert r["persistent_splits"] + r["new_split"] == r["end_split"]


def test_grouping_preserves_within_group_covariance():
    u = np.array([[1, -1, 0]] * 3)
    grouped = pair_stats(u, -u, [0, 0, 1])[-1]
    assert grouped["net"] == grouped["cross_item"] == 50
    assert grouped["means"] == 0
    assert pair_stats(u, -u)[-1]["net"] == pytest.approx(200 / 3)
    u = np.array([[[1, 1], [-1, -1]]] * 3)
    macro = pair_stats(u, -u)[-1]
    assert macro["net"] == macro["means"] == 100
    assert macro["cross_item"] == 0
