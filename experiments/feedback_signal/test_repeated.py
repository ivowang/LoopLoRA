"""Repeated direction on fresh draws, disjoint halves and other training seeds."""

import math
import pytest

from .schema import DOM


def test_stable_swaps_and_neutral():
    from .repeated import draws, comparisons

    # All successful on left and none on right, so neither has reward variation.
    a, b = [True] * 8, [False] * 8
    assert draws(a, b) == (8, 0, 0)
    out = comparisons(draws(a, b))
    assert out["single"] == {(1, 1): 56}
    assert out["half"] == {(0, 0): 70}
    assert out["full"] == (8, 0)


def test_one_signal_can_never_survive_the_other_half():
    from .repeated import comparisons

    out = comparisons((1, 0, 0))
    assert out["single"] == {(1, 0): 7, (0, 1): 7, (0, 0): 42}
    assert out["half"] == {(1, 0): 35, (0, 1): 35}
    assert out["full"] == (1, 1)


def test_despite_same_number_of_wins_pairing_matters():
    from .repeated import comparisons

    equal = comparisons((0, 0, 2))
    swap = comparisons((2, 2, 0))
    assert equal["single"] == {(0, 0): 56}
    assert equal["full"] == swap["full"] == (0, 0)
    assert swap["single"][(1, -1)] == 4
    assert swap["half"][(1, -1)] > 0


def test_all_possible_draw_counts_and_averaging_identity():
    from .repeated import comparisons

    for lhs in range(9):
        for r in range(9 - lhs):
            for b in range(9 - lhs - r):
                out = comparisons((lhs, r, b))
                for measure, n in [("single", 56), ("half", 70)]:
                    h = out[measure]
                    assert sum(h.values()) == n
                    assert all(h[x, y] == h[y, x] for x, y in h)
                    assert h == {
                        (-x, -y): a for (x, y), a in comparisons((r, lhs, b))[measure].items()
                    }
                h = out["single"]
                H = sum(x * y * v for (x, y), v in h.items()) / 56
                S = sum(x * x * v for (x, y), v in h.items()) / 56
                assert math.isclose(((lhs - r) / 8) ** 2, H + (S - H) / 8, abs_tol=1e-12)


@pytest.mark.parametrize("x", [(8, 1, 0), (-1, 1, 0), (1, 2, 3.0)])
def test_bad_draw_counts_fail(x):
    from .repeated import comparisons

    with pytest.raises(ValueError):
        comparisons(x)


def fixtures():
    from .repeated import CONTRASTS, SEEDS, joint

    counts = []
    cross = []
    for contrast in CONTRASTS:
        seeds = SEEDS[:1] if contrast == "repeat" else SEEDS
        for d in DOM:
            sides = {
                s: (
                    [(1, 0, 0)] * 24 + [(0, 0, 0)] * 744
                    if s != 401
                    else [(0, 1, 0)] * 24 + [(0, 0, 0)] * 744
                )
                for s in seeds
            }
            if contrast == "RR-MIX":
                sides = {s: [(0, 0, int(s == 401))] * 24 + [(0, 0, 0)] * 744 for s in seeds}
            a, b = joint(contrast, d, sides)
            counts += a
            cross += b
    return counts, cross


def test_conditional_direction_and_negative_persistence():
    from .repeated import summarize

    counts, cross = fixtures()
    results = summarize(counts, cross)

    def row(table, **keys):
        (one,) = [row for row in results[table] if all(row[k] == v for k, v in keys.items())]
        return one

    c = dict(contrast="MCI-MIX", domain="all", seed="all")
    v = row("directions", **c, scale="eight")
    assert v["pairs"] == 2304 * 6
    assert v["changed"] == 72 * 6
    assert v["same"] == 72 * 2
    assert v["reverse"] == 72 * 4
    assert v["neutral"] == 0
    assert v["net_pp"] == pytest.approx(-100 * 24 / 768 / 3)
    assert v["same_given_change"] == pytest.approx(100 / 3)
    half = row("directions", **c, scale="half")
    assert half["changed_pct"] == pytest.approx(100 * 12 / 768)
    assert half["neutral_given_change"] == 100
    p = row("success", **c)
    assert p["cross"] == pytest.approx(-100 * 24 / 768 / 3 / 64)
    assert p["between_draws"] == 0
    assert p["single_change"] == pytest.approx(100 * 24 / 768 / 8)
    assert p["mean_square"] == pytest.approx(100 * 24 / 768 / 64)


def test_no_change_has_undefined_conditionals():
    from .repeated import joint, CONTRASTS, SEEDS, summarize

    counts, cross = [], []
    for contrast in CONTRASTS:
        for d in DOM:
            ss = SEEDS[:1] if contrast == "repeat" else SEEDS
            a, b = joint(contrast, d, {s: [(0, 0, 0)] * 768 for s in ss})
            counts += a
            cross += b
    out = summarize(counts, cross)
    assert all(row["same_given_change"] is None for row in out["directions"])
    assert all(row["cross"] is None for row in out["success"] if row["contrast"] == "repeat")


@pytest.mark.parametrize(
    "bad",
    [
        "missing",
        "wrong count",
        "unmatched",
        "unknown",
        "duplicate",
        "seed",
        "impossible",
        "incompatible",
    ],
)
def test_public_counts_cannot_be_misaligned(bad):
    from .repeated import summarize

    counts, cross = fixtures()
    if bad == "missing":
        cross.pop()
    if bad == "wrong count":
        counts[0]["n"] += 1
    if bad == "unmatched":
        cross[0]["delta1"] += 2
    if bad == "unknown":
        counts[0]["contrast"] = "XX"
    if bad == "duplicate":
        cross.append(dict(cross[0]))
    if bad == "seed":
        cross[0]["seed2"] = 999
    if bad == "impossible":
        counts[0]["x"] = 9
    if bad == "incompatible":
        r = next(v for v in counts if v["contrast"] == "RR-MIX" and v["seed"] == 211)
        r["both"] = 6
    with pytest.raises(ValueError):
        summarize(counts, cross)


def test_marginal_uses_mean_product_of_different_seeds_not_pooled_mean_square():
    from .repeated import summarize

    tables = summarize(*fixtures())
    (row,) = [
        r
        for r in tables["directions"]
        if (r["contrast"], r["domain"], r["seed"], r["scale"])
        == ("MCI-MIX", "all", "211+401", "eight")
    ]
    assert row["marginal_pp"] == pytest.approx(-100 * (24 / 768) ** 2)
    (row,) = [
        r
        for r in tables["cross_success"]
        if (r["contrast"], r["domain"], r["seed"]) == ("MCI-MIX", "all", "211+401")
    ]
    assert row["marginal"] == pytest.approx(-100 * (24 / 768 / 8) ** 2)


def test_eight_counts_and_single_sample_dependence():
    from .repeated import full, summarize

    rows = full(
        [
            ((1, 0, 0), 3),
            ((0, 7, 0), 6),
            ((0, 7, 1), 5),
            ((8, 0, 0), 4),
            ((2, 0, 0), 7),
            ((0, 0, 4), 10),
        ]
    )
    assert (
        rows["questions"],
        rows["left_only"],
        rows["right_only"],
        rows["both"],
        rows["neither"],
    ) == (35, 15, 6, 10, 4)
    assert rows["k1"] == 14 and rows["k2"] == 7
    assert rows["one_success"] == 8 and rows["one_failure"] == 6
    assert rows["gap"] == pytest.approx(900 / 35)
    d = summarize(*fixtures())
    (t,) = [
        r
        for r in d["full"]
        if r["domain"] == "if" and r["seed"] == "211" and r["contrast"] == "repeat"
    ]
    assert t["left_only"] == 24 and t["k1"] == 24 and t["k1_pct"] == 100
    (v,) = [
        r
        for r in d["margin"]
        if r["domain"] == "all"
        and r["seed"] == "all"
        and r["contrast"] == "MCI-MIX"
        and r["k"] == 1
    ]
    assert (v["trials"], v["same"], v["reverse"], v["neutral"]) == (432, 144, 288, 0)
    assert v["reverse_given_change"] == pytest.approx(200 / 3)


def test_pooled_conditionals_weight_only_initial_changes():
    from .repeated import margin

    # 1 same, 1 opposite, 1 changes only first, 4 only second, 3 neither
    pairs = {
        ("trial", "math", 211, 307): {
            (1, 1, 1, 1): 1,
            (1, 1, -1, -1): 1,
            (1, 1, 0, 0): 1,
            (0, 0, 1, 1): 4,
            (0, 0, 0, 0): 3,
        }
    }
    rows, raw = margin(pairs, "trial", ("math",), [(211, 307)])
    assert raw == dict(questions=10, same=1, reverse=1, first_only=1, second_only=4, neither=3)
    assert rows[0]["trials"] == 9 and rows[0]["neutral"] == 5
    assert rows[0]["same_given_change"] == pytest.approx(200 / 9)
