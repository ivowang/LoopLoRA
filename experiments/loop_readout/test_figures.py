import pytest
import numpy as np

pytest.importorskip("matplotlib")

from .figures import keyset, series, compose, order_effects, slot_values
from .report import LOOPS
from .design import readout_names


def sample(group):
    q = readout_names(group)
    rng = np.random.default_rng(2828)
    levels = []
    for k in q:
        for d in range(1, 5):
            rate = 10 + 45 * (d - 1) / 3 + rng.normal()
            levels.append(
                dict(
                    key=k,
                    loop=str(d),
                    hit=rate,
                    first_error=max(0, 100 - rate),
                    canonical_hit=rate + 5,
                )
            )
    pairs = []
    for obj in ("sft", "rl"):
        for order in ("MCI",) if group == "pilot" else ("MCI", "RR"):
            for loop in LOOPS:
                row = dict(
                    objective=obj,
                    order=order,
                    seed="101" if group == "pilot" else "mean",
                    loop=str(loop),
                )
                for name, v in [("gap", -5.4), ("offset", -6.9), ("rest", 1.5)]:
                    row.update({name: v, name + "_lo": v - 1.2, name + "_hi": v + 1.6})
                pairs.append(row)
    cross = [
        dict(
            key=k,
            loop=str(d),
            n=128,
            letter=11 + 5 * d,
            slot=10 + d,
            label_effect=1 + 4 * d,
            lo=0,
            hi=21,
            odd_hit=3 + 3 * d,
            usual_hit=15 + 3 * d,
            tied_letter=11 + 5 * d,
            tied_slot=10 + d,
        )
        for d in range(1, 5)
        for k in readout_names("pilot")
    ]
    return levels, pairs, cross if group == "pilot" else None


@pytest.mark.parametrize("group,n", [("pilot", 1), ("main", 3)])
def test_scopes(group, n):
    rows, p, c = sample(group)
    ks = keyset(group, "sft", "MCI")
    assert len(ks) == n
    assert series(rows, ks, "hit").shape == (n, 4)
    assert order_effects(p, group, "rl", "MCI").shape == (3, 5, 3)
    figures = compose(group, rows, p, c)
    assert len(figures) == (3 if group == "pilot" else 2)
    assert all(v.startswith(b"\x89PNG") for v in figures.values())
    with pytest.raises(ValueError):
        series(rows + rows, ks, "hit")
    with pytest.raises(ValueError):
        order_effects(p[1:], group, "sft", "MCI")


def test_wrong_grid():
    levels, pairs, cross = sample("pilot")
    assert slot_values(cross).shape == (5, 4, 6)
    with pytest.raises(ValueError):
        slot_values(cross[1:])
    cross[0]["letter"] = 75
    with pytest.raises(ValueError):
        slot_values(cross)
    pairs[0]["gap"] = 0.1
    with pytest.raises(ValueError):
        order_effects(pairs, "pilot", "sft", "MCI")
    with pytest.raises(ValueError):
        keyset("pilot", "sft", "RR")
