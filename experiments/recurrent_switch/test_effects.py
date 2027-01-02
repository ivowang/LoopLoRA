from itertools import permutations
import numpy as np
import pytest
from .effects import (
    attribution,
    margins,
    contrasts,
    by_mask,
    old_groups,
    digit_comparison,
    sensitivity,
)


def test_shapley():
    rng = np.random.default_rng(100)
    z = rng.normal(size=(13, 16))
    observed = attribution(z)
    manual = np.zeros_like(observed)
    for route in permutations(range(4)):
        mask = 0
        for j in route:
            new = mask + 2 ** (3 - j)
            manual[:, j] += (z[:, new] - z[:, mask]) / 24
            mask = new
    assert np.allclose(manual, observed)
    assert np.allclose(observed.sum(1), z[:, -1] - z[:, 0])
    with pytest.raises(ValueError):
        attribution(z[:, :15])


def test_additive():
    weights = np.array([-3, -1, 2, 5])
    a = np.array([list(map(int, format(j, "04b"))) for j in range(16)])
    z = (a @ weights)[None, :] + np.arange(20)[:, None]
    assert np.allclose(attribution(z), weights)
    x = margins(z)
    assert np.allclose(x["early_late"], -11) and np.allclose(x["interaction"], 0)
    for j in range(4):
        assert np.allclose(x["only" + str(j + 1)], weights[j]) and np.allclose(
            x["last" + str(j + 1)], weights[j]
        )
    r = contrasts(z)
    assert r["early_late"] == r["early_late_lo"] == r["early_late_hi"] == -11
    assert r["first_half"] == -4 and r["second_half"] == 7
    assert r["high"] - r["before"] == 7 and r["low"] - r["before"] == -4
    assert r["low_mask"] == "1100" and r["high_mask"] == "0011"
    assert 0 <= r["position_pct"] <= 100
    assert sensitivity(np.zeros(16)) is None


def test_interaction():
    z = np.zeros((8, 16))
    z[:, 15] = 1
    r = contrasts(z)
    assert r["interaction"] == 1 and r["shapley1"] == 0.25 and r["position_pct"] == 0
    assert r["last1"] == 1 and r["only1"] == 0


def test_mask_rates():
    z = np.array([[1, 1, 0, 0], [1, 0, 1, 0], [0, 1, 1, 0], [0, 0, 0, 1]])
    d = dict(correct=np.repeat(z, 4, axis=1).astype(bool))
    bits = old_groups(d["correct"])
    assert bits[0]["old_hit_new_miss"] == 2
    assert bits[15]["old_hit_new_miss"] == 0
    assert bits[0]["old_miss_new_hit"] == 0
    assert bits[15]["old_miss_new_hit"] == 1
    assert sum(v for k, v in bits[0].items() if k.endswith("_n")) == 4
    d.update(
        format_valid=np.ones_like(d["correct"]),
        stop=np.ones_like(d["correct"]),
        generated_tokens=np.full_like(d["correct"], 3, dtype=int),
    )
    rows = by_mask("binary_alternation", d)
    assert rows[15]["success"] == 1 and rows[15]["valid"] == 4
    a = np.arange(16 * 4).reshape(4, 16) / 64.0
    a[1, 3] = np.nan
    d["element_fraction"] = a
    rec = digit_comparison(d)
    assert (
        rec["n_aligned"] == 3
        and abs(rec["before"] - 100 * np.mean(a[[0, 2, 3], 0])) < 1e-6
    )
    d["element_fraction"][:] = np.nan
    assert digit_comparison(d)["n_aligned"] == 0
