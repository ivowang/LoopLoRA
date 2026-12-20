"""Check sensitivity rankings without a model forward pass."""

from importlib import import_module

import numpy as np
import pytest


def module():
    return import_module("experiments.loop-interventions-seed11.ordering")


def test_quadratic_response_is_per_projection_and_scales_before_summing():
    o = module()
    a = np.array([[1., 2., 0.], [0., -1., 1.]])
    b = np.array([[1., -1.], [2., 3.]])
    basis = np.eye(3)[:, [0, 2]]
    s = np.array([3., 4.])
    f = (basis * s) @ basis.T
    expected = np.trace((b @ a) @ f @ (b @ a).T)
    assert o.block(a, b, basis, s) == pytest.approx(expected)
    energy = np.array([expected, 7.])
    assert o.total(energy, [0.5, 1.]) == pytest.approx(expected * 0.25 + 7)
    with pytest.raises(ValueError):
        o.total(energy, [0.5])
    with pytest.raises(ValueError):
        o.total(energy, [0.5, 1.1])


def test_consistency_counts_all_pairs_and_splits_ties():
    o = module()
    # (1, 2) and (1, 3) agree, (2, 3) disagrees.
    assert o.agreement([1, 2, 3], [4, 9, 6]) == dict(pairs=3, agree=2, ties=0, rate=2/3)
    assert o.agreement([1, 2, 3], [4, 6, 6]) == dict(pairs=3, agree=2, ties=1, rate=2.5/3)
    assert o.agreement([1, 2, 2], [4, 6, 6])["ties"] == 1
    assert o.agreement([1, 2], [0, 0])["rate"] == 0.5
    assert o.agreement([2, 1], [1, 2])["rate"] == 0
    for bad in ([0, np.nan], [0], [0, 2, 3]):
        with pytest.raises(ValueError):
            o.agreement([1, 2], bad)


def test_old_net_score_uses_opposite_sign_and_subsets_stay_in_one_switch():
    o = module()
    rows = [dict(i=1, mode="layer", arm=arm, L=j, loss=1, old=-j,
                 **{label: (j if j < 4 else 9 - j) for label in o.DIRECTIONS})
            for j, arm in enumerate(o.ARMS)]
    rows.reverse()
    results = list(o.compare(rows))
    def result(pool, metric):
        return next(x for x in results if x["pool"] == pool and x["metric"] == metric and x["label"] == "joint")
    assert result("all", "L")["pairs"] == 15
    assert result("all", "L")["rate"] == pytest.approx(14 / 15)
    assert result("all", "net_loss")["rate"] == pytest.approx(14 / 15)
    assert result("other", "L")["pairs"] == 6
    assert result("other", "L")["rate"] == 1
    assert result("two", "L")["rate"] == 0
    assert result("all", "loss")["rate"] == 0.5
    with pytest.raises(ValueError):
        list(o.compare(rows[:-1]))
    rows[0]["i"] = 2
    with pytest.raises(ValueError):
        list(o.compare(rows))


def test_online_ordering_has_one_value_per_direction_for_kl_and_loss():
    t = import_module("experiments.loop-interventions-seed11.tracking")
    rows = [dict(i=2, pool="all", mode=mode, metric=k, label=label, rate=0.6)
            for label in t.design.DIRECTIONS for mode in ["layer", "global"]
            for k in ["L", "loss", "net_loss"]]
    vals = t.ordering_values(2, rows)
    assert len(vals) == 16 and vals["rank_loss/joint"] == 0.6 and vals["rank_L/own"] == 0.6
    with pytest.raises(ValueError):
        t.ordering_values(2, rows[1:])


def test_reports_ties_alongside_rates_and_keeps_switch_weights():
    o = module()
    rows = [dict(i=i, mode="layer", pool="two", metric="loss", label="joint",
                 **o.agreement([1, 2], [4, x])) for i, x in enumerate((4, 9, 3, 4), 1)]
    assert o.entry(rows, "layer", "two", "loss", "joint") == "50.0% (2/4)"
    with pytest.raises(ValueError):
        o.entry(rows + rows, "layer", "two", "loss", "joint")
