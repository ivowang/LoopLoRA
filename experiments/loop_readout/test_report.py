import numpy as np
from .measure import state
from .report import matched, pair_rows, distillation, recover, cross_tables


def toy():
    rng = np.random.default_rng(29)
    gold = rng.integers(0, 10, 24)
    a, b, w = [
        [state(rng.normal(size=(32, 10, 10)), 8) for _ in range(4)] for _ in range(3)
    ]
    return a, b, w, gold


def test_paired_depth():
    a, b, w, gold = toy()
    result, counts = matched(a, b, w, gold)
    assert np.allclose(result["offset"] + result["rest"], result["gap"])
    assert len(counts) == 4 and all(c["total"] == 240 for c in counts)
    assert np.allclose(result["gap"], -matched(b, a, w, gold)[0]["gap"])
    args = {"objective": "rl", "order": "MCI", "seed": "211"}
    raw, distribution = pair_rows(args, result, counts)
    assert len(raw) == 5 and raw[-1]["loop"] == "4-3"
    assert abs(raw[-1]["gap"] - (raw[3]["gap"] - raw[2]["gap"])) < 1e-5
    r = recover(distribution)
    assert all(
        row[field] == r[i][field]
        for i, row in enumerate(raw)
        for field in ("gap", "gap_lo", "gap_hi", "offset", "offset_lo", "offset_hi")
    )
    assert len(distribution) == 40


def test_anchors():
    z = np.zeros((3, 10, 10))
    z[..., 7] = 1
    p = np.full((3, 10), 7)
    p[0, 1] = 2
    p[1, 0] = 1
    z[1, 0, 1] = 1
    am = distillation(z, p)
    assert (
        am["n"] == 30
        and am["changed"] == 1
        and am["tie"] == 1
        and am["not_maximum"] == 1
    )
    z[:] = 0
    am = distillation(z[:, :1], p[:, :1])
    assert am["n"] == 3 and am["changed"] == 3 and am["not_maximum"] == 0


def test_cross():
    rng = np.random.default_rng(0)
    a = rng.integers(-2, 2, (4, 8, 10, 10, 10)).astype(float)
    b = a[:, :, :, 0].copy()
    out = cross_tables("pilot", a, b, np.arange(8))
    assert len(out) == 4
    assert all(r["overlap_changed"] == 0 and r["overlap_mae"] == 0 for r in out)
    assert all(abs(r["letter"] - r["slot"] - r["label_effect"]) < 1e-5 for r in out)
