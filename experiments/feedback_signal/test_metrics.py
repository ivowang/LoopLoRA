"""Synthetic eight-draw groups with known margins."""

import pytest


def groups(wins):
    return [
        dict(uid=f"private-{i}", domain="math", wins=w, tokens=40 + i, limit=0)
        for i, w in enumerate(wins)
    ]


def test_response_and_group_denominators_are_distinct():
    from experiments.feedback_signal.metrics import histogram, signal

    data = groups([*range(9), 0])
    data[3].update(limit=2, tokens=2054)
    counts = histogram(data)
    assert [counts[f"c{i}"] for i in range(9)] == [2, *([1] * 8)]
    s = signal(counts)
    assert (s["groups"], s["responses"], s["successes"]) == (10, 80, 36)
    assert (s["zero_pct"], s["varied_pct"], s["full_pct"]) == (20, 70, 10)
    assert (s["success_pct"], s["limit_pct"]) == (45, 2.5)
    assert s["mean_tokens"] == sum(g["tokens"] for g in data) / 80


def test_pairing_counts_opposite_disappearance_mechanisms_even_at_zero_net_gap():
    from experiments.feedback_signal.metrics import comparison, joint

    left = groups([0, 0, 0, 3, 6, 5, 8, 8, 8, 2, 8])
    mix = groups([0, 3, 8, 0, 2, 8, 0, 7, 8, 8, 4])
    cells = joint(left, mix)
    assert len(cells) == 9 and sum(cells.values()) == 11
    s = comparison(cells)
    assert (s["both"], s["neither"], s["only_left"], s["only_mix"]) == (1, 4, 3, 3)
    assert (s["only_left_mix0"], s["only_left_mix8"]) == (1, 2)
    assert (s["only_mix_left0"], s["only_mix_left8"]) == (1, 2)
    assert s["net_pp"] == 0
    assert s["changed_pct"] == pytest.approx(600 / 11)
    assert comparison(joint(groups([1, 0]), groups([0, 0])))["net_pp"] == 50


def test_compute_mass_and_limits_do_not_use_groups_as_tokens():
    from .metrics import histogram, signal, validate_mass
    data = groups([0, 0, 5, 8])
    data[0].update(limit=2, tokens=2110)
    data[2].update(limit=1, tokens=1050)
    h = histogram(data)
    assert h["zero_limit"] == 2
    assert h["zero_any"] == h["varied_any"] == 1
    assert h["full_any"] == 0
    s = signal(h)
    assert s["zero_token_pct"] == pytest.approx(100 * 2151 / (2151 + 1050 + 43))
    assert s["zero_token_pct"] + s["varied_token_pct"] + s["full_token_pct"] == pytest.approx(100)
    assert s["zero_no_cap"] == 1
    validate_mass(h)
    for bad in (dict(h, zero_any=0), dict(h, zero_tokens=80), dict(h, full_any=1)):
        with pytest.raises(ValueError):
            validate_mass(bad)


@pytest.mark.parametrize("field", ["uid", "domain"])
def test_exact_pair_membership_and_order_required(field):
    from experiments.feedback_signal.metrics import joint

    left, right = groups([1, 2]), groups([1, 2])
    right[1][field] = "code"
    with pytest.raises(ValueError, match="pair"):
        joint(left, right)


@pytest.mark.parametrize(
    "alter",
    [
        {"wins": -1},
        {"wins": 9},
        {"wins": True},
        {"wins": 0.5},
        {"limit": 9},
        {"limit": -1},
        {"limit": 1, "tokens": 1030},
        {"tokens": 8193},
        {"tokens": 7},
    ],
)
def test_impossible_groups_are_rejected(alter):
    from experiments.feedback_signal.metrics import histogram

    data = groups([0])
    data[0].update(alter)
    with pytest.raises(ValueError):
        histogram(data)
