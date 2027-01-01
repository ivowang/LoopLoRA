"""Reconstruct same-depth contrasts with only anonymous counts of joint pass patterns."""

from collections import Counter, defaultdict
from itertools import product
from math import isclose

from .comparisons import terminal, vs_start
from .formatting import table
from .records import ARMS, DEV, PUBLIC, aligned

COLUMNS = ("start", *[a.replace("-", "_") for a in ARMS])
POINTS = ("start", *[a + "-192" for a in ARMS])
PATTERNS = tuple(product((0, 1), repeat=5))


def joint_counts(panels):
    """Keep the marginal joint table for each evaluation. Never link across depths or suites."""
    out = []
    for point, d, mode, suite in sorted(panels):
        if point != "start" or mode not in {"dev", "external"}:
            continue
        keys = [(p, d, mode, suite) for p in POINTS]
        if not all(k in panels for k in keys):
            raise ValueError("All four endpoints required")
        scores = aligned(*(panels[k] for k in keys))
        if not scores.size or not ((scores == 0) | (scores == 1)).all():
            raise ValueError("Binary pass scores required")
        counts = Counter(map(tuple, scores.T))
        for bits in PATTERNS:
            out.append(dict(depth=d, mode=mode, suite=suite, **dict(zip(COLUMNS, bits)), n=counts[bits]))
    return out


def groups(counts):
    hist = defaultdict(dict)
    for row in counts:
        key = (int(row["depth"]), row["mode"], row["suite"])
        pattern = tuple(int(row[c]) for c in COLUMNS)
        n = int(row["n"])
        if n < 0 or pattern in hist[key] or pattern not in PATTERNS:
            raise ValueError("Invalid count or duplicated pass pattern")
        hist[key][pattern] = n
    if not hist or any(len(h) != len(PATTERNS) or sum(h.values()) == 0 for h in hist.values()):
        raise ValueError("Missing joint cells")
    return hist


def restore(counts):
    """Create exchangeable observations locally. Index has no meaning across different tables."""
    panels = {}
    for key, hist in groups(counts).items():
        for j, p in enumerate(POINTS):
            panel = []
            for bits, n in hist.items():
                for _ in range(n):
                    panel.append({"uid": (*key, len(panel)), "score": bits[j]})
            panels[p, *key] = panel
    return panels


def sources(counts):
    """Split the signed endpoint gap by initial pass status, using counts, not conditional rates."""
    out = []
    for (d, mode, suite), hist in groups(counts).items():
        for obj in ("sft", "rl"):
            i, j = (COLUMNS.index(a + "_" + obj) for a in ("seq", "mixed"))
            c = Counter()
            for bits, n in hist.items():
                c[bits[0], bits[i], bits[j]] += n
            out.append(
                dict(
                    depth=d,
                    mode=mode,
                    suite=suite,
                    objective=obj,
                    n=sum(hist.values()),
                    both_new=c[0, 1, 1],
                    seq_only_new=c[0, 1, 0],
                    mix_only_new=c[0, 0, 1],
                    neither_new=c[0, 0, 0],
                    both_kept=c[1, 1, 1],
                    seq_only_kept=c[1, 1, 0],
                    mix_only_kept=c[1, 0, 1],
                    both_lost=c[1, 0, 0],
                    net=sum((s - m) * n for (_, s, m), n in c.items()),
                    different=sum(n for (_, s, m), n in c.items() if s != m),
                )
            )
    return out


def check_effects(got, expected):
    if len(got) != len(expected):
        raise ValueError("Different row counts")
    for calc, stored in zip(got, expected, strict=True):
        for k in set(calc) | set(stored):
            x, y = calc.get(k, ""), stored.get(k, "")
            if isinstance(x, (int, float)):
                if y != "" and isclose(x, float(y), abs_tol=5.01e-9, rel_tol=0):
                    continue
            elif x == y:
                continue
            raise ValueError(f"Different {k} for {calc['suite']} at depth {calc['depth']}")


def verify():
    counts = table("joint-counts")
    expected = {(d, "dev", k) for d in range(1, 5) for k in DEV}
    expected.update((4, "external", k) for k in PUBLIC)
    if set(groups(counts)) != expected:
        raise ValueError("Wrong evaluation coverage")
    panels = restore(counts)
    effects, base, splits = terminal(panels), vs_start(panels), sources(counts)
    check_effects(effects, table("paired-effects"))
    check_effects(base, table("versus-start"))
    check_effects(splits, table("gap-sources"))
    print(
        f"{len(counts)} cells, {len(effects)} order comparisons, {len(base)} start comparisons, "
        f"{len(splits)} splits all matched"
    )


if __name__ == "__main__":
    verify()
