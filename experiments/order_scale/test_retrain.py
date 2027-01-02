import numpy as np
import pytest
from .panels import QuestionPanel, SUITES
from .retrain import keys, paired, compare, readouts


def test_point_names():
    k = keys()
    assert len(k) == len(set(k)) == 20
    assert all(x.startswith("primary/") for x in k[:10])
    assert k[9] == "primary/211-rl-MCI@192"
    assert k[-1] == "repeat/211-rl-MCI@192"


def test_same_seed_and_opposite_change():
    x = np.array([1, 0, 1, 0], np.uint8)
    y = np.array([0, 1, 1, 0], np.uint8)
    a = paired(x, y)
    assert (a["n"], a["loss"], a["gain"], a["net"], a["flipped"]) == (4, 1, 1, 0, 50)
    z = paired(x, np.zeros(4))
    assert z["first"] == 50 and z["second"] == 0 and z["net"] == -50
    with pytest.raises(ValueError):
        paired(y, y[:2])
    with pytest.raises(ValueError):
        paired(x, x + 2)


def test_order_difference_and_seed_difference_are_not_confused():
    m = len(keys()) // 2
    y = np.array([[1, 0, 0, 0], [1, 1, 0, 0], [0, 0, 0, 0]] * 3 + [[1, 1, 1, 1]])
    out = np.vstack([y, 1 - y])
    t, w, g = compare(out)
    assert len(t) == 10 and all(r["flipped"] == 100 for r in t)
    assert len(w) == 9
    example = next(r for r in w if r["contrast"] == "MCI-MIX" and r["seed"] == 211)
    assert (
        example["primary"] == -25 and example["repeat"] == 25 and example["shift"] == 50
    )
    assert (
        example["same_direction"] == 0
        and example["opposite_direction"] == 1
        and example["both_zero"] == 3
    )
    assert g["different_seed"] == 0 and g["technical"] == 100
    assert g["different_schedule"] == pytest.approx(100 / 3)
    assert m == len(y)
    with pytest.raises(ValueError):
        compare(out[:10])


def test_full_tables_and_scope():
    z = np.random.default_rng(10).integers(0, 2, size=(len(keys()), 13))
    panels = {k: QuestionPanel(k, [], [], z, z, np.zeros(13)) for k in SUITES}
    r, c, d = readouts(panels)
    assert len(r) == 10 * 8 and len(c) == 9 * 8 and len(d) == 8
    assert all(q["n"] == 39 for q in r if q["suite"] == "mean")


def test_online_audit():
    from .retrain import certify_rollouts, points

    key = points()[-1]
    cols = ("tokens", "stop", "reward", "logp", "any")
    rows = [
        dict(key=key, step=i, **{c: int(i > 3) for c in cols}) for i in range(1, 193)
    ]
    stats = dict(
        key=key,
        responses=192 * 96,
        **{"changed_" + c: 189 for c in cols},
        **{"first_diff_" + c: 4 for c in cols},
    )
    certify_rollouts(rows, stats)
    for bad in (
        rows[:-1],
        rows[::-1],
        [dict(rows[0], any=10000), *rows[1:]],
        [dict(rows[0], step=4), *rows[1:]],
        [dict(rows[0], logp=1), *rows[1:]],
    ):
        with pytest.raises(ValueError):
            certify_rollouts(bad, stats)
    for bad in (dict(stats, changed_reward=12), dict(stats, first_diff_logp=0)):
        with pytest.raises(ValueError):
            certify_rollouts(rows, bad)
