"""Check monitored technical repeat against the paired anonymous reward tables."""

import argparse
from collections import Counter
import csv
from functools import lru_cache
from pathlib import Path

from experiments.order_scale.design import Run, out
from .advantage import LENGTHS, check_torch, compare_block, effects
from .metrics import require
from .repeat_report import ROOT, read_counts, csv_bytes, put
from .schema import DOM

FIELDS = (
    "same_output",
    "same_output_diff_reward",
    "same_output_adv_only",
    "diff_ids",
    "diff_stop",
    "diff_reward",
    "diff_adv",
    "only_adv",
    *(f"by_{n}" for n in LENGTHS),
)
STAGES = (
    ("first", 1, 1),
    ("second", 2, 2),
    ("math_rest", 3, 64),
    ("math", 1, 64),
    ("code", 65, 128),
    ("if", 129, 192),
    ("all", 1, 192),
)


def recorded():
    from experiments.order_scale.retrain_source import (
        training_state,
        rollout,
        response_cmp,
        namespace,
    )
    from experiments.order_scale.audit import verify_parent

    require(check_torch() == 165, "Inconsistent implementations")
    roots = (out(), out() / "technical-repeat")
    r = Run.parse("211-rl-MCI")
    for root in roots:
        with namespace(root):
            verify_parent(r)
    left, right = (training_state(p, r) for p in roots)
    require(
        left["cfg"] == right["cfg"]
        and left["device"] == right["device"] == "0"
        and not {e["session"] for e in left["rows"]} & {e["session"] for e in right["rows"]},
        "Mismatched repeats",
    )
    rows = []
    for t in range(192):
        a, b = (h["rows"][t] for h in (left, right))
        require(
            a["prompts"] == b["prompts"]
            and a["step"] == b["step"] == t + 1
            and a["counts"] == b["counts"]
            and a["counts"][DOM[t // 64]] == 12,
            "Unmatched steps",
        )
        x, y = (rollout(z["replies"], z["rows"], t) for z in (left, right))
        record = response_cmp(x, y)
        block = Counter()
        for j in range(0, 96, 8):
            require(x[j]["uid"] == a["prompts"][j // 8], "Changed prompt")
            block.update(compare_block(x[j : j + 8], y[j : j + 8]))
        require(
            (block["diff_ids"], block["diff_reward"], block["diff_stop"])
            == (record["tokens"], record["reward"], record["stop"]),
            "Regrading records disagree",
        )
        rows.append(dict(step=t + 1, **{k: block[k] for k in FIELDS}))
    from experiments.posttraining.common import digest

    return rows, dict(
        primary_sha=left["sha"], repeat_sha=right["sha"], config=digest(left["cfg"])
    )


@lru_cache(maxsize=1)
def possible_changes():
    """Minkowski sum of the valid (label, advantage, advantage-only) counts."""
    from .advantage import compositions, group

    single = set()
    for f in compositions():
        c = group(f)
        single.add((f[0] + f[1], c["reward_and_adv"] + c["only_adv"], c["only_adv"]))
    valid = {(0, 0, 0)}
    for _ in range(12):
        valid = {(a + x, b + y, c + z) for a, b, c in valid for x, y, z in single}
    return frozenset(valid)


def movement(rows, table):
    require(len(rows) == 192, "Incomplete training trace")
    for i, row in enumerate(rows, 1):
        require(
            tuple(row) == ("step", *FIELDS)
            and row["step"] == i
            and all(type(row[k]) is int and 0 <= row[k] <= 96 for k in FIELDS),
            "Invalid training record",
        )
        prefix = [row[f"by_{t}"] for t in LENGTHS]
        require(
            (row["diff_reward"], row["diff_adv"], row["only_adv"]) in possible_changes(),
            "Impossible reward and advantage totals for twelve groups",
        )
        require(
            prefix == sorted(prefix)
            and prefix[-1] == row["diff_ids"]
            and max(row["diff_ids"], row["diff_stop"])
            <= 96 - row["same_output"]
            <= row["diff_ids"] + row["diff_stop"]
            and row["same_output_adv_only"] <= row["only_adv"] <= row["diff_adv"]
            and row["diff_adv"] - row["only_adv"] <= row["diff_reward"] <= 96 - row["only_adv"]
            and row["same_output_diff_reward"] <= row["diff_reward"]
            and row["same_output_adv_only"] + row["same_output_diff_reward"]
            <= row["same_output"]
            and row["diff_reward"]
            - row["same_output_diff_reward"]
            + row["only_adv"]
            - row["same_output_adv_only"]
            <= 96 - row["same_output"],
            "Invalid first difference or group response totals",
        )
    results = []
    for name, a, b in STAGES:
        n = (b - a + 1) * 96
        c = {k: sum(r[k] for r in rows[a - 1 : b]) for k in FIELDS}
        if name in (*DOM, "all"):
            (match,) = [
                r
                for r in table
                if r["contrast"] == "repeat" and r["domain"] == name and r["seed"] == "211"
            ]
            require(
                match["pairs"] == n
                and all(c[k] == match[k] for k in ("diff_reward", "diff_adv", "only_adv")),
                "Mismatch to paired reward tables",
            )
        hits = c["same_output_adv_only"]
        results.append(
            dict(
                stage=name,
                start=a,
                end=b,
                pairs=n,
                **c,
                all_pct=100 * hits / n,
                unchanged_output_pct=100 * hits / c["same_output"]
                if c["same_output"]
                else None,
            )
        )
    return results


def reconcile(rows, anchors):
    from experiments.order_scale.retrain import FOLDER, points, run as verify_retraining
    from experiments.order_scale.panels import read_csv

    verify_retraining(FOLDER, True)
    info = read_csv(FOLDER, "training")[-1]
    require(all(info[k] == v for k, v in anchors.items()), "Different technical endpoint")
    for left, right in zip(rows, read_csv(FOLDER, "rollouts"), strict=True):
        require(
            right["key"] == points()[-1]
            and left["step"] == int(right["step"])
            and left["diff_ids"] == int(right["tokens"])
            and left["diff_reward"] == int(right["reward"])
            and left["diff_stop"] == int(right["stop"]),
            "Different technical response stream",
        )


def run(folder, source, check, cross_check):
    counts = read_counts(folder)
    summary = effects(*counts)
    file = folder / "counts" / "repeat-steps.csv"
    anchors = {}
    if source:
        from .repeat_source import extract

        require(extract() == counts, "Paired rewards differ from original files")
        rows, anchors = recorded()
    else:
        with file.open() as f:
            rows = [{k: int(v) for k, v in row.items()} for row in csv.DictReader(f)]
    stages = movement(rows, summary)
    if cross_check:
        reconcile(rows, anchors)
    put(file, csv_bytes(rows), check)
    put(folder / "tables" / "advantage.csv", csv_bytes(summary), check)
    put(folder / "tables" / "repeat-stages.csv", csv_bytes(stages), check)
    return summary, stages


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--folder", type=Path, default=ROOT)
    p.add_argument("--from-files", action="store_true")
    p.add_argument("--check", action="store_true")
    p.add_argument("--cross-check", action="store_true")
    args = p.parse_args()
    print(
        "advantage and same-answer comparisons",
        list(map(len, run(args.folder, args.from_files, args.check, args.cross_check))),
    )
