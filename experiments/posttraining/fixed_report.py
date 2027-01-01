"""Verify native greedy panels and compare their paired order gaps with the primary readouts."""

import os

from .common import digest, root
from .comparisons import interim, terminal, mean_contrast, INTERACTION
from .fixed_decode import jobs, validate_plan
from .formatting import table
from .numeric_report import verify_events
from .proofs import replay_proofs
from .records import DEV, aligned, read, collect, panel_scores, uncompress
from .replication import compare
from .report import emit


def verify_receipt(record, shard, qkv, hashes, ref):
    if (record["shard"], record["device"]) != (shard, str(shard)):
        raise ValueError("Unexpected GPU or shard")
    verify_events(record["events"], ref, 0)
    if not all(x.get("verified_at_exit") is True for x in record["events"]):
        raise ValueError("Missing final check")
    for key, r in zip(jobs(shard), record["panels"], strict=True):
        if (
            (r["point"], r["mode"], r["suite"]) != key
            or r["qkv"] != qkv[key[0]]
            or r["draw"] != hashes[key]
        ):
            raise ValueError("Order, QKV or generation changed")


def comparison(first, second):
    for a in (first, second):
        if a["n"] != first["n"] or abs(a["first"] - a["second"] - a["diff"]) > 1e-7:
            raise ValueError("Expected matched observations")
    return dict(
        primary_first=first["first"],
        primary_second=first["second"],
        primary_gap=first["diff"],
        gap_change=second["diff"] - first["diff"],
    )


def effects(base, other):
    out = []
    for end in (False, True):
        func = terminal if end else interim
        for a, b in zip(func(base), func(other), strict=True):
            if any(a.get(k) != b.get(k) for k in ("step", "mode", "depth", "suite", "objective")):
                raise ValueError("Unmatched effect")
            row = dict(b)
            row.setdefault("step", 192)
            out.append(dict(**row, **comparison(a, b)))
    if len(out) != 78:
        raise ValueError("Missing effects")
    return out


def paired_change(strata):
    """Compare signed per-question order advantages in the two engine settings."""
    pairs = []
    stable_seq = stable_mix = reversal = 0
    for rows in strata:
        seq0, mix0, seq1, mix1 = aligned(*rows)
        prior, now = seq0 - mix0, seq1 - mix1
        pairs.append((now, prior))
        stable_seq += int(((prior == 1) & (now == 1)).sum())
        stable_mix += int(((prior == -1) & (now == -1)).sum())
        reversal += int((prior * now == -1).sum())
    return dict(
        **mean_contrast(pairs), seq_stable=stable_seq, mix_stable=stable_mix, reversal=reversal
    )


def order_robustness(primary, panels, gaps):
    out = []
    for row in gaps:
        s, m, k, obj = (row[z] for z in ("step", "mode", "suite", "objective"))
        if obj == INTERACTION:
            continue
        groups = DEV[:3] if k == "dev3" else [k]
        stats = paired_change(
            [
                [
                    source[f"{arm}-{obj}-{int(s):03d}", 4, m, suite]
                    for source in (primary, panels)
                    for arm in ("seq", "mixed")
                ]
                for suite in groups
            ]
        )
        for key, ref in (("first", "diff"), ("second", "primary_gap"), ("diff", "gap_change")):
            if abs(stats[key] - row[ref]) > 1e-7:
                raise ValueError("Recomputed gap change disagrees")
        out.append(dict(step=s, mode=m, suite=k, objective=obj, **stats))
    if len(out) != 52:
        raise ValueError("Missing paired order comparisons")
    return out


def probe_matches(base, p, k, answers, labels):
    if p not in ("seq-rl-128", "mixed-rl-128") or k not in (DEV[-1], "math"):
        return None
    if k == "math" and p != "seq-rl-128":
        return None
    dig = (
        digest([x["choice"] for x in labels])
        if k == DEV[-1]
        else digest([[x["ids"], x["end"]] for x in answers])
    )
    hashes = set()
    for gpu in (0, 3):
        r = read(base / "diagnostics" / "numeric" / f"control-g{gpu}-0.json")
        hashes.add(
            r["text"]["output"]
            if k == "math"
            else next(x["choices"] for x in r["data"] if x["point"] == p)
        )
    if len(hashes) != 1:
        raise ValueError("Probe references disagree")
    return int(dig in hashes)


def run():
    base = root().resolve()
    sub = base / "fixed-reduction"
    plan = {i: jobs(i) for i in range(4)}
    validate_plan(plan)
    panels, summaries = collect(sub)
    hashes = {(x["point"], x["mode"], x["suite"]): x["draw_sha"] for x in summaries}
    if len(summaries) != 107 or sum(x["n"] for x in summaries) != 90845:
        raise ValueError("Missing native panels")
    ref = read(base / "diagnostics" / "numeric" / "observe-g0-1.json")["events"]
    qkv = {r["point"]: r["qkv_sha"] for r in table("folded-weights")}
    for i in range(4):
        verify_receipt(read(sub / "engines" / f"{i}.json"), i, qkv, hashes, ref)
    try:
        os.environ["PS_ROOT"] = str(sub)
        proofs = replay_proofs(summaries)
    finally:
        os.environ["PS_ROOT"] = str(base)
    primary = {}
    output = []
    for row, proof in zip(summaries, proofs, strict=True):
        p, d, m, k = (row[q] for q in ("point", "depth", "mode", "suite"))
        folder = f"eval/{p}/d4/{m}/{k}"
        f, g = base / folder, sub / folder
        if (
            d != 4
            or read(f / "generated.json")["settings"] != read(g / "generated.json")["settings"]
            or any((f / z).samefile(g / z) for z in ("generations.json.gz", "scores.json.gz"))
        ):
            raise ValueError("Settings or independence changed")
        original, v = panel_scores(f)
        primary[p, d, m, k] = original
        scores = panels[p, d, m, k]
        answers = uncompress(g / "generations.json.gz")
        changes = compare(uncompress(f / "generations.json.gz"), original, answers, scores)
        if (
            changes.pop("n") != row["n"]
            or changes["gained"] - changes["lost"] != row["success"] - v["success"]
        ):
            raise ValueError("Net movement does not match")
        output.append(
            dict(
                **row,
                **changes,
                primary=v["success"],
                verification=proof["signature"],
                control_match=probe_matches(base, p, k, answers, scores),
            )
        )
    gaps = effects(primary, panels)
    robustness = order_robustness(primary, panels, gaps)
    emit("fixed-decode", output)
    emit("fixed-effects", gaps)
    emit("fixed-pairs", robustness)
    print(
        "panels",
        len(output),
        "rechecked",
        len(proofs),
        "reference matches",
        [x["control_match"] for x in output if x["control_match"] is not None],
    )


if __name__ == "__main__":
    run()
