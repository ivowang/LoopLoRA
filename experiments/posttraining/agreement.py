"""How many schedule differences persist at the same questions across four fixed decodes?"""

from collections import Counter
from .common import root
from .records import aligned, DEV, panel_scores
from .formatting import one, pick, table

VERSIONS = ("primary", "native", "forward", "reverse")
STATUS = ("neither", "mixed", "seq", "both")


def histogram(panels):
    if set(panels) != set(VERSIONS) or any(len(pair) != 2 for pair in panels.values()):
        raise ValueError("Expected four complete pairs")
    scores = aligned(*(x for v in VERSIONS for x in panels[v]))
    if not scores.size or not ((scores == 0) | (scores == 1)).all():
        raise ValueError("Expected binary outcomes")
    cnt = Counter(
        tuple(STATUS[int(2 * s + m)] for s, m in zip(row[::2], row[1::2], strict=True))
        for row in scores.T
    )
    return [dict(**dict(zip(VERSIONS, key, strict=True)), n=n) for key, n in sorted(cnt.items())]


def metrics(rows):
    counts = Counter()
    nets = Counter({v: 0 for v in VERSIONS})
    for r in rows:
        states = {r[v] for v in VERSIONS}
        n = int(r["n"])
        if n <= 0 or not states.issubset(STATUS):
            raise ValueError("Invalid pass pattern")
        counts["n"] += n
        counts["primary_" + r["primary"]] += n
        for v in VERSIONS:
            nets[v] += n * ((r[v] == "seq") - (r[v] == "mixed"))
        if len(states) == 1:
            counts["stable_" + r["primary"]] += n
        else:
            counts["any_change"] += n
            if states == {"both", "neither"}:
                counts["variable_tie"] += n
            if {"seq", "mixed"} <= states:
                counts["opposite"] += n
        if states & {"seq", "mixed"}:
            counts["ever_different"] += n
    return dict(
        **{
            k: counts[k]
            for k in (
                "n",
                "primary_seq",
                "primary_mixed",
                "stable_seq",
                "stable_mixed",
                "stable_both",
                "stable_neither",
                "any_change",
                "variable_tie",
                "ever_different",
                "opposite",
            )
        },
        min_net=min(nets.values()),
        max_net=max(nets.values()),
    )


def decompose(pairs):
    if not pairs or any(min(win, loss) < 0 for win, loss in pairs):
        raise ValueError("Unexpected counts")
    net = sum(win - loss for win, loss in pairs)
    ab = sum(abs(win - loss) for win, loss in pairs)
    d = sum(win + loss for win, loss in pairs)
    return dict(net=net, abs_by_domain=ab, disagreements=d, across=ab - abs(net), within=d - ab)


def build(complete):
    from .report import emit

    data = []
    for objective in ("sft", "rl"):
        for t in (64, 128, 192):
            if not complete and (objective, t) == ("rl", 192):
                continue
            part = "end" if (objective, t) == ("rl", 192) else "early"
            prefixes = ["", "native-redecode", f"paired-{part}-forward", f"paired-{part}-reverse"]
            for k in DEV:
                records = {}
                for version, sub in zip(VERSIONS, prefixes, strict=True):
                    records[version] = [
                        panel_scores(
                            root() / sub / "eval" / f"{arm}-{objective}-{t:03d}" / "d4" / "dev" / k
                        )[0]
                        for arm in ("seq", "mixed")
                    ]
                data.extend(
                    dict(objective=objective, step=t, suite=k, **row) for row in histogram(records)
                )
    emit("decode-patterns", data)


def persistence(complete):
    patterns = table("decode-patterns")
    scores = table("decode-repeats")
    out = []
    for obj in ("sft", "rl"):
        for t in (64, 128, 192):
            if not complete and (obj, t) == ("rl", 192):
                continue
            merged = []
            for k in DEV:
                group = pick(patterns, objective=obj, step=t, suite=k)
                if sum(int(r["n"]) for r in group) != (297 if k == DEV[-1] else 96):
                    raise ValueError("Incomplete paired set")
                for v in VERSIONS:
                    for arm in ("seq", "mixed"):
                        n = sum(int(r["n"]) for r in group if r[v] in (arm, "both"))
                        actual = one(scores, version=v, point=f"{arm}-{obj}-{t:03d}", suite=k)
                        if n != int(actual["success"]):
                            raise ValueError("Marginal counts disagree")
                out.append(dict(objective=obj, step=t, suite=k, **metrics(group)))
                if k in DEV[:3]:
                    merged.extend(group)
            out.append(dict(objective=obj, step=t, suite="dev3", **metrics(merged)))
    return out
