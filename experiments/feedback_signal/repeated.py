"""Does a direction on training prompts repeat across draws and across training seeds?"""

from collections import Counter, defaultdict
from functools import lru_cache
from itertools import combinations, permutations
from math import isclose

from experiments.order_scale.design import SEEDS
from .metrics import require
from .schema import DOM

CONTRASTS = ("MCI-MIX", "RR-MIX", "MCI-RR", "repeat")
SEED_PAIRS = tuple(combinations(SEEDS, 2))
DRAW_COLS = ("contrast", "domain", "seed", "x", "y", "both", "n")
CROSS_COLS = (
    "contrast",
    "domain",
    "seed1",
    "seed2",
    "delta1",
    "varied1",
    "delta2",
    "varied2",
    "n",
)


def draws(a, b):
    require(
        len(a) == len(b) == 8 and all(type(z) is bool for z in (*a, *b)),
        "Expected eight paired rewards",
    )
    return (
        sum(x and not y for x, y in zip(a, b)),
        sum(y and not x for x, y in zip(a, b)),
        sum(x and y for x, y in zip(a, b)),
    )


def comparisons(frequencies):
    x, y, both = frequencies
    require(
        all(type(n) is int and n >= 0 for n in frequencies) and sum(frequencies) <= 8,
        "Invalid response histogram",
    )
    return _enumerate(x, y, both)


@lru_cache(None)
def _enumerate(x, y, both):
    pairs = [(1, 0)] * x + [(0, 1)] * y + [(1, 1)] * both + [(0, 0)] * (8 - x - y - both)

    def varied(lhs, r, size):
        return int(0 < lhs < size) - int(0 < r < size)

    left = x + both
    right = y + both
    single = Counter((a - b, c - d) for (a, b), (c, d) in permutations(pairs, 2))
    half = Counter()
    for subset in combinations(pairs, 4):
        lhs, r = map(sum, zip(*subset))
        half[varied(lhs, r, 4), varied(left - lhs, right - r, 4)] += 1
    return dict(single=single, half=half, full=(x - y, varied(left, right, 8)))


def joint(contrast, domain, values):
    """values maps each seed to paired reward histograms in identical private prompt order."""
    counts = []
    cross = []
    family = dict(contrast=contrast, domain=domain)
    seq = {}
    for s, v in values.items():
        for (x, y, both), n in sorted(Counter(v).items()):
            counts.append(dict(**family, seed=s, x=x, y=y, both=both, n=n))
        seq[s] = [comparisons(f)["full"] for f in v]
    for s, t in combinations(sorted(values), 2):
        for ((delta1, varied1), (delta2, varied2)), n in sorted(
            Counter(zip(seq[s], seq[t], strict=True)).items()
        ):
            cross.append(
                dict(
                    **family,
                    seed1=s,
                    seed2=t,
                    delta1=delta1,
                    varied1=varied1,
                    delta2=delta2,
                    varied2=varied2,
                    n=n,
                )
            )
    return counts, cross


def read_tables(counts, cross):
    def group(rows, cols, keys):
        result = defaultdict(Counter)
        for v in rows:
            require(
                v.keys() == set(cols)
                and all(type(v[k]) is int for k in cols[2:])
                and v["n"] > 0,
                "Invalid frequency",
            )
            key = tuple(v[k] for k in cols[:keys])
            cell = tuple(v[k] for k in cols[keys:-1])
            require(cell not in result[key], "Repeated frequency")
            result[key][cell] = v["n"]
        require(all(sum(h.values()) == 768 for h in result.values()), "Unexpected group count")
        return result

    h = group(counts, DRAW_COLS, 3)
    pairs = group(cross, CROSS_COLS, 4)
    expected = {
        (k, d, s)
        for k in CONTRASTS
        for d in DOM
        for s in (SEEDS[:1] if k == "repeat" else SEEDS)
    }
    need = {(k, d, s, t) for k in CONTRASTS[:-1] for d in DOM for s, t in SEED_PAIRS}
    require(h.keys() == expected and pairs.keys() == need, "Unregistered cell")
    full = {}
    marginals = {}
    for key, freq in h.items():
        k, domain, seed = key
        arms = ("MCI", "copy") if k == "repeat" else k.split("-")
        for index, arm in enumerate(arms):
            side = Counter()
            for f, n in freq.items():
                side[f[index] + f[2]] += n
            require(
                marginals.setdefault((seed, domain, arm), side) == side,
                "Inconsistent win marginal for repeated schedule",
            )
        full[key] = Counter()
        for f, n in freq.items():
            full[key][comparisons(f)["full"]] += n
    for (k, d, s, t), freq in pairs.items():
        for index, seed in ((0, s), (2, t)):
            side = Counter()
            for cell, n in freq.items():
                side[cell[index : index + 2]] += n
            require(side == full[k, d, seed], "Mismatch between draw and seed tables")
    return h, pairs


def combine(cells):
    together = Counter()
    expected = 0
    for cell in cells:
        together.update(cell)
        expected += (
            sum(x * n for (x, y), n in cell.items())
            * sum(y * n for (x, y), n in cell.items())
            / sum(cell.values())
        )
    return together, expected / sum(together.values())


def directions(scale, cells, **meta):
    h, expected = combine(cells)
    N = sum(h.values())
    same = h[1, 1] + h[-1, -1]
    opposite = h[1, -1] + h[-1, 1]
    neutral = h[1, 0] + h[-1, 0]
    changed = same + opposite + neutral
    net = 100 * (same - opposite) / N

    def ratio(n):
        return 100 * n / changed if changed else None

    return dict(
        **meta,
        scale=scale,
        pairs=N,
        changed=changed,
        same=same,
        reverse=opposite,
        neutral=neutral,
        changed_pct=100 * changed / N,
        same_pct=100 * same / N,
        reverse_pct=100 * opposite / N,
        net_pp=net,
        marginal_pp=100 * expected,
        centered_pp=net - 100 * expected,
        same_given_change=ratio(same),
        reverse_given_change=ratio(opposite),
        neutral_given_change=ratio(neutral),
    )


def full(values):
    c = Counter()
    for (x, y, b), n in values:
        left, right = x + b, y + b
        a, h = 0 < left < 8, 0 < right < 8
        c["questions"] += n
        c["both" if a and h else "left_only" if a else "right_only" if h else "neither"] += n
        if a != h:
            wins = left if a else right
            c[f"k{min(wins, 8 - wins)}"] += n
            if wins == 1:
                c["one_success"] += n
            if wins == 7:
                c["one_failure"] += n
    count = c["left_only"] + c["right_only"]
    require(
        count == sum(c[f"k{i}"] for i in range(1, 5))
        and c["one_failure"] + c["one_success"] == c["k1"],
        "Inconsistent support",
    )
    keys = (
        "questions",
        "left_only",
        "right_only",
        "both",
        "neither",
        "k1",
        "k2",
        "k3",
        "k4",
        "one_success",
        "one_failure",
    )
    return dict(
        **{key: c[key] for key in keys},
        changed=count,
        changed_pct=100 * count / c["questions"],
        gap=100 * (c["left_only"] - c["right_only"]) / c["questions"],
        k1_pct=100 * c["k1"] / count if count else None,
    )


def margin(pairs, contrast, domains, where):
    hist = defaultdict(Counter)
    raw = dict(questions=0, same=0, reverse=0, first_only=0, second_only=0, neither=0)
    for d in domains:
        for s, t in where:
            for (u, a, v, b), n in pairs[contrast, d, s, t].items():
                raw["questions"] += n
                label = (
                    "same"
                    if a * b == 1
                    else "reverse"
                    if a * b == -1
                    else "first_only"
                    if a
                    else "second_only"
                    if b
                    else "neither"
                )
                raw[label] += n
                for delta, original in ((u, a), (v, b)):
                    if original:
                        support = min(abs(delta), 8 - abs(delta))
                        hist[support][a * b] += n
    result = []
    for k in range(1, 5):
        h = hist[k]
        total = sum(h.values())

        def pct(n):
            return 100 * n / total if total else None

        result.append(
            dict(
                k=k,
                trials=total,
                same=h[1],
                reverse=h[-1],
                neutral=h[0],
                same_given_change=pct(h[1]),
                reverse_given_change=pct(h[-1]),
                neutral_given_change=pct(h[0]),
            )
        )
    return result, raw


def summarize(counts, cross):
    h, pairs = read_tables(counts, cross)
    result = {
        "directions": [],
        "success": [],
        "cross_success": [],
        "full": [],
        "margin": [],
        "seed_pairs": [],
    }
    for k in CONTRASTS:
        seeds = SEEDS[:1] if k == "repeat" else SEEDS
        inside = defaultdict(Counter)
        between = defaultdict(Counter)
        for d in DOM:
            for s in seeds:
                for freq, n in h[k, d, s].items():
                    for scale in ("single", "half"):
                        for key, m in comparisons(freq)[scale].items():
                            inside[d, s, scale][key] += n * m
            if k != "repeat":
                for s, t in SEED_PAIRS:
                    for (u, a, v, b), n in pairs[k, d, s, t].items():
                        for scale, x, y in (("eight", a, b), ("success", u, v)):
                            between[d, s, t, scale][x, y] += n
                            between[d, t, s, scale][y, x] += n
        for domain in (*DOM, "all"):
            domains = DOM if domain == "all" else (domain,)
            other = None
            if k != "repeat":
                for label, where in [(f"{s}+{t}", ((s, t),)) for s, t in SEED_PAIRS] + [
                    ("all", SEED_PAIRS)
                ]:

                    def cells(mode):
                        return [
                            between[d, s, t, mode]
                            for d in domains
                            for a, b in where
                            for s, t in ((a, b), (b, a))
                        ]

                    arg = dict(contrast=k, domain=domain, seed=label)
                    row = directions("eight", cells("eight"), **arg)
                    margins, raw = margin(pairs, k, domains, where)
                    require(
                        row["pairs"] == 2 * raw["questions"]
                        and row["same"] == 2 * raw["same"]
                        and row["reverse"] == 2 * raw["reverse"]
                        and row["changed"] == sum(m["trials"] for m in margins),
                        "Mismatched directions",
                    )
                    result["directions"].append(row)
                    result["margin"].extend(dict(**arg, **m) for m in margins)
                    result["seed_pairs"].append(dict(**arg, **raw))
                    joint_counts, baseline = combine(cells("success"))
                    total = sum(joint_counts.values())
                    val = (
                        100
                        * sum(x * y * n for (x, y), n in joint_counts.items())
                        / (64 * total)
                    )
                    result["cross_success"].append(
                        dict(
                            **arg,
                            ordered_questions=total,
                            cross=val,
                            marginal=100 * baseline / 64,
                            centered=val - 100 * baseline / 64,
                        )
                    )
                    if label == "all":
                        other = val
            for label, where in [(str(s), (s,)) for s in seeds] + [("all", seeds)]:
                arg = dict(contrast=k, domain=domain, seed=label)
                splits = {}
                for scale in ("half", "single"):
                    cells_one = [inside[d, s, scale] for d in domains for s in where]
                    row = directions(scale, cells_one, **arg)
                    result["directions"].append(row)
                    splits[scale] = row
                n = 768 * len(domains) * len(where)
                values = [(f, m) for d in domains for s in where for f, m in h[k, d, s].items()]
                result["full"].append(dict(**arg, **full(values)))
                square = 100 * sum((x - y) ** 2 * m for (x, y, b), m in values) / (64 * n)
                net = 100 * sum((x - y) * m for (x, y, b), m in values) / (8 * n)
                H = splits["single"]["net_pp"]
                S = splits["single"]["changed_pct"]
                require(
                    isclose(square, H + (S - H) / 8, abs_tol=1e-10),
                    "Paired rewards do not reconcile",
                )
                result["success"].append(
                    dict(
                        **arg,
                        questions=n,
                        mean_gap=net,
                        single_change=S,
                        mean_square=square,
                        between_draws=H,
                        diagonal=(S - H) / 8,
                        cross=other if label == "all" else None,
                    )
                )
    return result
