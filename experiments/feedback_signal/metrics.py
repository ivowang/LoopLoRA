"""A question is informative here if both binary rewards occur among its eight draws."""

from itertools import product

DRAWS = 8
LIMIT = 1024
WINS = tuple(f"c{i}" for i in range(DRAWS + 1))
STATES = ("zero", "varied", "full")
MASS = tuple(f"{a}_{b}" for a, b in product(STATES, ("tokens", "limit", "any")))
HIST = (*WINS, "limit", "tokens", *MASS)
CELLS = tuple(f"{a}_{b}" for a, b in product(STATES, repeat=2))


def require(condition, message):
    if not condition:
        raise ValueError(message)


def valid_amounts(n, limit, tokens):
    return (
        type(limit) is int
        and type(tokens) is int
        and 0 <= limit <= n
        and limit * LIMIT + (n - limit) <= tokens <= n * LIMIT
    )


def histogram(groups):
    counts = dict.fromkeys(HIST, 0)
    for g in groups:
        w = g["wins"]
        require(
            type(w) is int and 0 <= w <= DRAWS and valid_amounts(DRAWS, g["limit"], g["tokens"]),
            "Invalid eight-draw group",
        )
        counts[WINS[w]] += 1
        counts["tokens"] += g["tokens"]
        counts["limit"] += g["limit"]
        condition = {0: "zero", DRAWS: "full"}.get(w, "varied")
        counts[condition + "_tokens"] += g["tokens"]
        counts[condition + "_limit"] += g["limit"]
        counts[condition + "_any"] += int(g["limit"] > 0)
    validate_mass(counts)
    return counts


def validate_mass(counts):
    size = (counts["c0"], sum(counts[k] for k in WINS[1:-1]), counts["c8"])
    for k, n in zip(STATES, size, strict=True):
        a, limit, tokens = (counts[k + "_" + field] for field in ("any", "limit", "tokens"))
        require(
            0 <= a <= n and a <= limit <= a * DRAWS and valid_amounts(n * DRAWS, limit, tokens),
            "Invalid cap or token distribution",
        )
    for field in ("tokens", "limit"):
        require(
            sum(counts[k + "_" + field] for k in STATES) == counts[field],
            "Signal groups have unequal total cost",
        )


def signal(counts):
    n = sum(counts[k] for k in WINS)
    total = DRAWS * n
    successes = sum(i * counts[k] for i, k in enumerate(WINS))
    varied = n - counts["c0"] - counts["c8"]
    return dict(
        groups=n,
        responses=total,
        successes=successes,
        varied=varied,
        zero_pct=100 * counts["c0"] / n,
        varied_pct=100 * varied / n,
        full_pct=100 * counts["c8"] / n,
        success_pct=100 * successes / total,
        limit_pct=100 * counts["limit"] / total,
        mean_tokens=counts["tokens"] / total,
        zero_no_cap=counts["c0"] - counts["zero_any"],
        **{k + "_token_pct": 100 * counts[k + "_tokens"] / counts["tokens"] for k in STATES},
    )


def joint(left, mix):
    def state(g):
        return {0: "zero", DRAWS: "full"}.get(g["wins"], "varied")

    counts = dict.fromkeys(CELLS, 0)
    for a, b in zip(left, mix, strict=True):
        require(
            (a["uid"], a["domain"]) == (b["uid"], b["domain"]),
            "Mismatched within-domain pair",
        )
        counts[f"{state(a)}_{state(b)}"] += 1
    return counts


def comparison(cells):
    n = sum(cells[k] for k in CELLS)
    left = cells["varied_zero"] + cells["varied_full"]
    mix = cells["zero_varied"] + cells["full_varied"]
    counts = dict(
        both=cells["varied_varied"],
        neither=n - left - mix - cells["varied_varied"],
        only_left=left,
        only_mix=mix,
        only_left_mix0=cells["varied_zero"],
        only_left_mix8=cells["varied_full"],
        only_mix_left0=cells["zero_varied"],
        only_mix_left8=cells["full_varied"],
        changed=left + mix,
    )
    return dict(
        groups=n,
        **counts,
        **{f"{k}_pct": 100 * v / n for k, v in counts.items()},
        net_pp=100 * (left - mix) / n,
    )
