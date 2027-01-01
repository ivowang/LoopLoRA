"""Aggregate every native development replay, including the preliminary diagnostic passes."""

import argparse
from collections import defaultdict
import os

from .common import root
from .agreement import build
from .paired_probe import order, compare_panel, inspect
from .proofs import replay_proofs
from .records import DEV, read
from .report import emit


def summarize(rows):
    """Compare schedules within each decoding run and objective. Never use the extra single as a pair."""
    cells = {(r["version"], r["point"], r["suite"]): r for r in rows}
    if len(cells) != len(rows):
        raise ValueError("Duplicate observation")
    points = defaultdict(dict)
    for (version, p, k), item in cells.items():
        primary = cells.get(("primary", p, k))
        if primary is None or item["n"] != (297 if k == DEV[-1] else 96):
            raise ValueError("Reference missing or panel size changed")
        if (
            item["scores_changed"] != item["gained"] + item["lost"]
            or item["success"] != primary["success"] + item["gained"] - item["lost"]
        ):
            raise ValueError("Inconsistent movement from the primary observation")
        points[version, p][k] = item
    if any(set(panel) != set(DEV) for panel in points.values()):
        raise ValueError("Incomplete panel")
    out = []
    for version, p in sorted(points):
        if p == "start" or version == "diag-single-g3":
            continue
        if p.startswith("mixed-"):
            if (version, p.replace("mixed-", "seq-")) not in points:
                raise ValueError("Sequential result missing")
            continue
        other = p.replace("seq-", "mixed-")
        if (version, other) not in points:
            raise ValueError("Mixed result missing")
        a, b = points[version, p], points[version, other]
        _, obj, step = p.split("-")
        n1, n2 = (sum(r[k]["success"] for k in DEV[:3]) for r in (a, b))
        out.append(
            dict(
                version=version,
                objective=obj,
                step=int(step),
                seq=100 * n1 / 288,
                mixed=100 * n2 / 288,
                gap=100 * (n1 - n2) / 288,
                discordant_from_primary=sum(r[k]["scores_changed"] for r in (a, b) for k in DEV[:3]),
                arc_gap=100 * (a[DEV[-1]]["success"] - b[DEV[-1]]["success"]) / 297,
                **{k + "_gap": 100 * (a[k]["success"] - b[k]["success"]) / 96 for k in DEV[:3]},
            )
        )
    return out


def history_row(name, item):
    cells = [x for x in zip(item["requests"], item["batch_tokens"], strict=True) if x[1]]
    return dict(
        engine=name,
        action=item["action"],
        point=item["point"],
        answers=item["answers"],
        batches=len(cells),
        tokens=sum(v for _, v in cells),
        seconds=item["seconds"],
        vs_first=item["vs_first"],
        vs_repeat=item["vs_repeat"],
        qkv=item["qkv"],
        output_digest=item["output_digest"],
        schedule=item["schedule"],
        nonempty=item.get("nonempty"),
        parameters=item.get("parameters"),
        blocks=item.get("blocks"),
        precision=item.get("precision"),
        tf32=item["tf32"],
    )


def collect_history():
    rows = []
    expected = {}
    for name in ("arc-history", "arc-history-g0", "arc-history-g3"):
        path = root() / "diagnostics" / (name + ".json")
        data = read(path)
        if len(data) != 8 or sum(x["answers"] for x in data) != 7 * 297:
            raise ValueError("Unexpected history probe")
        for x in data:
            p = x["point"]
            if x["qkv"] != expected.setdefault(p, x["qkv"]):
                raise ValueError("Different QKV folds across probes")
            if x["answers"]:
                rows.append(history_row(name, x))
    return rows


def verified_rows(base, version, src, points):
    results = []
    totals = []
    for p in points:
        for k in DEV:
            item = compare_panel(base, src, p, k)
            results.append(dict(version=version, **item))
            totals.append(inspect(src, p, k)[3])
    # Proofs use PS_ROOT to locate the saved scores and the matching receipt.
    previous = os.environ["PS_ROOT"]
    try:
        os.environ["PS_ROOT"] = str(src)
        replay_proofs(totals)
    finally:
        os.environ["PS_ROOT"] = previous
    return results


def run(complete):
    base = root()
    parts = ["early", "end"] if complete else ["early"]
    points = [p for s in parts for p in order(s, "forward")]
    rows = verified_rows(base, "primary", base, points)
    rows += verified_rows(base, "native", base / "native-redecode", points)
    for k, ps in (("diag-pair-g0", ["mixed-rl-128", "seq-rl-128"]), ("diag-single-g3", ["seq-rl-128"])):
        rows += verified_rows(base, k, base / "diagnostics" / k, ps)
    seen = {}
    for part in parts:
        for direction in ("forward", "reverse"):
            src = base / f"paired-{part}-{direction}"
            ps = order(part, direction)
            trials = verified_rows(base, direction, src, ps)
            for i, p in enumerate(ps):
                m = read(src / (p + ".json"))
                if (m["part"], m["direction"], m["position"], m["point"]) != (part, direction, i + 1, p):
                    raise ValueError("Mismatched order evidence")
                if m["qkv"] != seen.setdefault(p, m["qkv"]):
                    raise ValueError("Different folded weights")
                for r in trials:
                    if r["point"] == p:
                        r.update(
                            qkv=m["qkv"], position=i + 1, part=part, blocks=m["blocks"], fp32=m["fp32"]
                        )
            rows.extend(trials)
    summary = summarize(rows)
    probes = collect_history()
    if any(x["qkv"] != seen[x["point"]] for x in probes):
        raise ValueError("Probe weights differ from the two additional passes")
    if len(rows) != 16 * len(points) + 12 or len(summary) != 4 * ((len(points) - 1) // 2) + 1:
        raise ValueError("Missing or duplicate panels")
    for k in ("primary", "native", "forward", "reverse", "diag-pair-g0", "diag-single-g3"):
        pack = [x for x in rows if x["version"] == k]
        print(
            k,
            len(pack),
            "answers, tokens differing, scores differing",
            *[sum(x[z] for x in pack) for z in ("n", "tokens_changed", "scores_changed")],
        )
    for name, records in (
        ("decode-repeats", rows),
        ("decode-gaps", summary),
        ("decode-history", probes),
    ):
        emit(name, records)
    build(complete)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--complete", action="store_true")
    run(**vars(p.parse_args()))
