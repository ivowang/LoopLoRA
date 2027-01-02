import numpy as np
import pytest
from .design import K
from .measure import state
from .matched import tell_apart, combine, held_rows, native_pairs
from .test_permutation_effects import case


def test_letter_and_slot_axes_are_distinguishable():
    n = 21
    c = np.zeros((n + 1, K))
    c[:, 3] = 1
    g = np.full(n, 3, dtype=int)
    p = np.zeros_like(c)
    p[:, 0] = 2
    rot = np.stack([np.roll(c, r, axis=-1) for r in range(K)], axis=1)
    x = state(rot + p[:, None, :], 1)
    content = np.stack([np.roll(rot[1:], t, axis=-1) for t in range(K)], axis=2)
    by_letter = content + p[1:, None, None, :]
    by_slot = np.stack(
        [np.roll(rot[1:] + p[1:, None, :], t, axis=-1) for t in range(K)], axis=2
    )
    a = tell_apart(x, by_letter, g)
    b = tell_apart(x, by_slot, g)
    assert np.allclose(a["letter"], 1.0) and np.allclose(b["slot"], 1.0)
    assert np.all(a["letter_minus_slot"] > 0) and np.all(b["letter_minus_slot"] < 0)
    assert np.all(a["mse_slot_minus_letter"] > 0) and np.all(
        b["mse_slot_minus_letter"] < 0
    )
    with pytest.raises(ValueError):
        tell_apart(x, by_slot[:, :, :, 1:], g)


def test_common_membership_unchanged_and_starts_on_loop3():
    z, g, _ = case(58)
    u, _, _ = case(60)
    p = native_pairs([z, z, z, u], [u, u, u, z], g)
    assert p.shape == (3, len(g), 6, 5)
    assert np.array_equal(p[0, :, :, 0], p[1, :, :, 0])
    output = held_rows(p)
    assert len(output) == 18
    stacked = combine([p, p, p])
    assert np.array_equal(stacked, 3 * p)
    with pytest.raises(ValueError):
        combine([p, p])
    p[1, 6, 0, 0] += 1
    with pytest.raises(ValueError):
        held_rows(p)


def test_subgroup_counts_sum_without_double_counting_same_error():
    from .matched import contributions
    from .corrections import CLASSES

    test = []
    for view in ("raw", "local"):
        for i, label in enumerate(CLASSES):
            n = [30, 20, 10, 40, 10, 20][i]
            left = [3, 2, 1, 0, 4, 0][i] if view == "local" else 0
            r = [0, 0, 0, 11, 0, 13][i] if view == "local" else 0
            b = [0, 0, 0, 5, 2, 1][i] if view == "raw" else 0
            test.append(
                dict(view=view, subset=label, n=n, seq_only=left, mix_only=r, both=b)
            )
    n, s, m = contributions(test)
    assert (
        list(n) == [30, 40, 10, 20]
        and list(s) == [3, -5, 2, -1]
        and list(m) == [0, 6, -2, 12]
    )
    assert sum(s - m) == -17
    test[-1]["n"] = 68
    with pytest.raises(ValueError):
        contributions(test)
