import numpy as np
import pytest
from .permutation import permutations, foreign, gold_slots
from .measure import state
from .permutation_effects import fit, exchange, margins, score, decision

N = 40


def case(seed, slot_scale=1):
    rng = np.random.default_rng(seed)
    a = rng.normal(size=(N + 16, 10))
    pos = rng.normal(size=(N + 16, 10)) * slot_scale
    cal = np.stack([np.roll(a, r, axis=-1) + pos for r in range(10)], axis=1)
    slots = np.stack([permutations(f"id-{i}") for i in range(N)])
    y = a[16:].argmax(-1)
    assigned = np.take_along_axis(a[16:, None, :], slots, axis=-1) + pos[16:, None, :]
    s = fit(state(cal, 16), assigned, slots)
    donors = foreign(["a", "b"] * (N // 2))
    return s, gold_slots(slots, y), donors


def test_exact_additive_case():
    s, g, other = case(101, 2.5)
    assert np.allclose(s.remainder, 0)
    m = margins(s, g, other)
    assert np.all(m["local"] == 1) and np.all(m["aligned"] == 1)
    assert m["raw"].mean() < 0.5 and m["global"].mean() < 0.5
    assert m["local_minus_other"].mean() > 0.4
    assert np.all(m["mse_gain"] >= 0)
    assert np.allclose(m["local_minus_global"], m["local"] - m["global"])
    with pytest.raises(ValueError):
        margins(s, g, np.repeat(np.arange(N)[:, None], 8, axis=1))


def test_swaps_reverse_and_close_with_and_without_scaling():
    s, g, _ = case(151, 3)
    t, _, _ = case(313, 1)
    for scaled in [True, False]:
        for ties in [True, False]:
            a = exchange(s, t, g, scaled, ties)
            b = exchange(t, s, g, scaled, ties)
            assert np.allclose(a, -b)
            assert np.allclose(a.sum(1), score(s.z, g, ties) - score(t.z, g, ties))
            assert np.allclose(exchange(s, s, g, scaled, ties), 0)


def test_tie_and_slot():
    z = np.zeros((3, 3, 10))
    z[:, 1, 9] = 1e-12
    z[:, 2, 9] = 1e-8
    g = np.full((3, 3), 9)
    assert (decision(z)[0] == [0, 0, 9]).all()
    assert np.allclose(score(z, g, False), 1 / 3)
    assert np.allclose(score(z, g, True), 0.4)
    with pytest.raises(ValueError):
        score(z, g[:, :2], False)
