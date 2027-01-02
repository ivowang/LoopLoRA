"""Which pairs change normalized reward even if their own binary labels agree?"""

from collections import Counter
from math import sqrt

from .metrics import require
from .schema import DOM
from .repeated import draws, comparisons, read_tables, CONTRASTS, SEEDS

LENGTHS = tuple(2**i for i in range(11))


def compositions():
    for x in range(9):
        for y in range(9 - x):
            for both in range(9 - x - y):
                yield x, y, both


def pair_rows(freq):
    comparisons(freq)
    x, y, b = freq
    return (
        [(True, False)] * x
        + [(False, True)] * y
        + [(True, True)] * b
        + [(False, False)] * (8 - x - y - b)
    )


def normalized(flags):
    require(
        len(flags) == 8 and all(type(v) is bool for v in flags), "Expected eight binary rewards"
    )
    mean = sum(flags) / 8
    divisor = sqrt(mean * (1 - mean)) + 1e-6
    return [(v - mean) / divisor for v in flags]


def group(freq):
    pairs = pair_rows(freq)
    left, right = zip(*pairs)
    a = normalized(left)
    b = normalized(right)
    c = dict(
        same=0,
        reward_and_adv=0,
        only_reward=0,
        only_adv=0,
        acquired=0,
        dropped=0,
        rescaled=0,
        energy=0.0,
        unchanged_energy=0.0,
    )
    for (r, s), x, y in zip(pairs, a, b, strict=True):
        c["energy"] += (x - y) ** 2
        if r != s:
            c["reward_and_adv" if x != y else "only_reward"] += 1
        elif x == y:
            c["same"] += 1
        else:
            c["only_adv"] += 1
            c["unchanged_energy"] += (x - y) ** 2
            c["acquired" if x == 0 else "dropped" if y == 0 else "rescaled"] += 1
    return c


def check_torch():
    """Every feasible contingency table of two ordered binary octets."""
    import torch
    from experiments.posttraining.policy import advantages

    cells = list(compositions())
    seq = [list(zip(*pair_rows(v))) for v in cells]
    exact = torch.tensor([[normalized(row) for row in g] for g in seq], dtype=torch.float64)
    actual = advantages(torch.tensor(seq).reshape(-1, 8)).reshape(len(cells), 2, 8).double()
    torch.testing.assert_close(actual, exact, rtol=2e-6, atol=1e-7)
    require(
        torch.equal(actual[:, 0] == actual[:, 1], exact[:, 0] == exact[:, 1])
        and torch.equal(actual.sign(), exact.sign()),
        "Different advantage comparisons",
    )
    return len(cells)


def effects(counts, cross):
    h, _ = read_tables(counts, cross)
    lookup = {v: group(v) for v in compositions()}
    results = []
    for contrast in CONTRASTS:
        seeds = SEEDS[:1] if contrast == "repeat" else SEEDS
        for label, where in [(str(s), (s,)) for s in seeds] + [("all", seeds)]:
            for name in (*DOM, "all"):
                domains = DOM if name == "all" else (name,)
                sums = Counter()
                for s in where:
                    for d in domains:
                        for freq, n in h[contrast, d, s].items():
                            sums.update({k: v * n for k, v in lookup[freq].items()})
                total = len(domains) * len(where) * 768 * 8
                y = sums["reward_and_adv"] + sums["only_reward"]
                a = sums["reward_and_adv"] + sums["only_adv"]
                require(
                    y + sums["same"] + sums["only_adv"] == total
                    and sums["only_adv"]
                    == sum(sums[k] for k in ("rescaled", "dropped", "acquired")),
                    "Invalid partition",
                )
                results.append(
                    dict(
                        contrast=contrast,
                        seed=label,
                        domain=name,
                        pairs=total,
                        **sums,
                        diff_reward=y,
                        diff_adv=a,
                        reward_pct=100 * y / total,
                        adv_pct=100 * a / total,
                        count_share_pct=100 * sums["only_adv"] / a if a else None,
                        energy_share_pct=100 * sums["unchanged_energy"] / sums["energy"]
                        if sums["energy"]
                        else None,
                    )
                )
    return results


def compare_block(a, b):
    """Use only paired token identity, stops, scores and sample indices, with no decoding."""
    require(len(a) == len(b) == 8, "Invalid block")
    x = [v["score"] for v in a]
    y = [v["score"] for v in b]
    v = normalized(x)
    w = normalized(y)
    c = Counter(
        dict(
            same_output=0,
            same_output_diff_reward=0,
            same_output_adv_only=0,
            diff_ids=0,
            diff_stop=0,
            diff_reward=0,
            diff_adv=0,
            only_adv=0,
        )
    )
    for i, (r, t) in enumerate(zip(a, b, strict=True)):
        require(
            r["uid"] == t["uid"] == a[0]["uid"] and r["sample"] == t["sample"] == i,
            "Unpaired sampling order",
        )
        ids, other = r["ids"], t["ids"]
        require(0 < len(ids) <= 1024 and 0 < len(other) <= 1024, "Outside the generation limit")
        same = ids == other and r["end"] == t["end"]
        same_reward = x[i] == y[i]
        different = v[i] != w[i]
        c["same_output"] += same
        c["same_output_diff_reward"] += same and not same_reward
        c["same_output_adv_only"] += same and same_reward and different
        c["diff_ids"] += ids != other
        c["diff_stop"] += r["end"] != t["end"]
        c["diff_reward"] += not same_reward
        c["diff_adv"] += different
        c["only_adv"] += different and same_reward
        position = next(
            (j for j, (u, q) in enumerate(zip(ids, other), 1) if u != q),
            min(len(ids), len(other)) + 1,
        )
        for n in LENGTHS:
            c[f"by_{n}"] += ids != other and position <= n
    require(c["only_adv"] == group(draws(x, y))["only_adv"], "Ordered advantage mismatch")
    return c
