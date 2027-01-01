"""Rebuild nonidentifying aggregate tables from verified private journals and answers."""

from pathlib import Path
import argparse
import csv
import numpy as np

from .cohorts import cohort_rows
from .outcomes import joint_counts, sources, verify as verify_counts
from .rollouts import summarize as recount_rollouts
from .proofs import confirm_tracking, replay_proofs
from .analytics import aggregate, group_metrics, paired, decompose, transfer, stage
from .comparisons import (
    terminal as paired_effects,
    depth_interaction,
    cap_sensitivity,
    compare_windows,
    interim,
    vs_start,
)
from .records import ARMS, DEV, PUBLIC, collect, aligned, stage_scores, read, ledger, blocks
from .common import root, atomic, digest, subset

DOCS = Path(__file__).resolve().parents[2] / "docs" / "empirical_study" / "ouro-pilot"
OUT = DOCS / "tables"


def flip_summary(before, after):
    a, b = aligned(before, after)
    lost = np.flatnonzero(a > b)
    gained = np.flatnonzero(a < b)
    return dict(
        n=len(a),
        lost=len(lost),
        gained=len(gained),
        both_correct=int(((a == 1) & (b == 1)).sum()),
        both_wrong=int(((a == 0) & (b == 0)).sum()),
        net=len(gained) - len(lost),
        gain_from_truncated=sum(before[i]["end"] == "length" for i in gained),
        gain_from_invalid=sum(before[i]["status"] == "invalid_answer" for i in gained),
        lost_to_truncated=sum(after[i]["end"] == "length" for i in lost),
        lost_to_invalid=sum(after[i]["status"] == "invalid_answer" for i in lost),
    )


def sampling_rows(panels):
    rows = []
    for (point, depth, mode, suite), items in sorted(panels.items()):
        if mode != "sample":
            continue
        for label, pick in [
            ("all", items),
            ("low", [x for x in items if x["rate"] <= 0.625]),
            ("high", [x for x in items if x["rate"] > 0.625]),
        ]:
            if not pick:
                continue
            data = group_metrics(pick)
            hist = data.pop("histogram")
            rows.append(
                dict(
                    point=point,
                    depth=depth,
                    suite=suite,
                    upstream=label,
                    **data,
                    **{f"groups_{i}_of_8": x for i, x in enumerate(hist)},
                )
            )
    return rows


def depth_effects(panels):
    output = []
    for (point, d, mode, suite), rows in sorted(panels.items()):
        before = panels.get((point, d - 1, mode, suite))
        if mode != "sample" or before is None:
            continue
        if [(x["uid"], x["sample"]) for x in rows] != [(x["uid"], x["sample"]) for x in before]:
            raise ValueError("Different sample cohorts")

        def vectors(records):
            rewards = np.array([x["score"] for x in records]).reshape(-1, 8)
            return dict(
                pass1=rewards.mean(1),
                pass8=rewards.any(1),
                variable=rewards.any(1) & ~rewards.all(1),
                valid=np.array([x["status"] != "invalid_answer" for x in records])
                .reshape(-1, 8)
                .mean(1),
                truncated=np.array([x["end"] == "length" for x in records]).reshape(-1, 8).mean(1),
            )

        a, b = vectors(rows), vectors(before)
        for metric in a:
            output.append(
                dict(
                    point=point,
                    suite=suite,
                    depth=d,
                    reference=d - 1,
                    metric=metric,
                    **paired(a[metric], b[metric]),
                )
            )
    return output


def breakdown(panels):
    stages, deltas = [], []
    for d in range(1, 5):
        for suite in DEV[:3]:
            for obj in ("sft", "rl"):
                scores = []
                for order in ("seq", "mixed"):
                    arm = f"{order}-{obj}"
                    try:
                        s = stage_scores(panels, arm, d, suite)
                    except KeyError:
                        continue
                    k = stage(suite)
                    stages.append(dict(depth=d, arm=arm, suite=suite, window=k, **transfer(s, k)))
                    scores.append(s)
                if len(scores) == 2:
                    deltas.append(
                        dict(
                            depth=d,
                            objective=obj,
                            suite=suite,
                            window=k,
                            **decompose(scores[0], scores[1], k),
                        )
                    )
    return stages, deltas


def flips(panels):
    changes = []
    for (point, d, mode, suite), items in sorted(panels.items()):
        if mode == "sample":
            continue

        def compare(p, depth, contrast):
            source = panels.get((p, depth, mode, suite))
            if source is not None:
                changes.append(
                    dict(
                        mode=mode,
                        suite=suite,
                        contrast=contrast,
                        before=p,
                        d_before=depth,
                        after=point,
                        d_after=d,
                        **flip_summary(source, items),
                    )
                )

        if d > 1:
            compare(point, d - 1, "next_depth")
        if point != "start":
            arm, step = point.rsplit("-", 1)
            compare("start", d, "vs_start")
            if mode == "dev" and step != "064":
                compare(f"{arm}-{int(step) - 64:03d}", d, "next_window")
            if mode == "dev" and suite in DEV[:2] and step == "192":
                compare(f"{arm}-{stage(suite) * 64:03d}", d, "after_window")
    return changes


def subgroups(panels):
    output = []
    for (point, d, mode, name), rows in sorted(panels.items()):
        if mode == "sample":
            continue
        for key in ("category", "difficulty", "source", "rate"):
            if key not in rows[0]:
                continue

            def value(x):
                return x[key] if key != "rate" else ("low" if x[key] <= 0.625 else "high")

            for label in sorted({value(x) for x in rows}):
                group = [x for x in rows if value(x) == label]
                output.append(
                    dict(
                        point=point,
                        depth=d,
                        mode=mode,
                        suite=name,
                        stratum=key,
                        label=label,
                        **aggregate(group),
                    )
                )
    return output


def instruction_metrics(panels, counts):
    result = []
    for (point, d, mode, suite), rows in sorted(panels.items()):
        if suite not in ("if", "ifeval", "ifbench"):
            continue
        total = passed = 0
        for x in rows:
            n = counts[x["uid"]] if suite == "if" else len(x["flags"])
            value = n * x["fraction"]
            k = round(value)
            if (
                not n
                or not 0 <= k <= n
                or abs(k - value) > 1e-7
                or (k == n) != x["score"]
                or ("flags" in x and sum(x["flags"]) != k)
            ):
                raise ValueError(f"Cannot reconstruct constraints for {point}, {suite}")
            total += n
            passed += k
        result.append(
            dict(
                point=point,
                depth=d,
                mode=mode,
                suite=suite,
                n=len(rows),
                all_pass=sum(x["score"] for x in rows),
                constraint_count=total,
                passed_constraints=passed,
                per_question=100 * sum(x["fraction"] for x in rows) / len(rows),
                pooled=100 * passed / total,
            )
        )
    return result


def emit(name, records):
    if not records:
        return
    keys = list(dict.fromkeys(k for record in records for k in record))
    with atomic(OUT / (name + ".csv")) as tmp:
        with tmp.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=keys, lineterminator="\n")
            writer.writeheader()
            for row in records:
                writer.writerow({k: (round(v, 8) if type(v) is float else v) for k, v in row.items()})


def archives():
    updates, runs, receipts, segments, domain_curves = [], [], [], [], []
    for arm in ("warm", *ARMS):
        folder = root() / "runs" / arm
        if not (folder / "audit.json").is_file():
            continue
        audit = read(folder / "audit.json")
        series = ledger(arm)
        if audit["trajectory"] != digest(series):
            raise ValueError("Unverified trajectory")
        runs.append(audit)
        for row in series:
            # Explicitly exclude hashes of individual prompts and all answer content.
            updates.append(
                dict(
                    arm=arm,
                    **{k: v for k, v in row.items() if k != "timestamp" and type(v) in (int, float)},
                    **row["counts"],
                )
            )
            for name, metrics in row.get("domains", {}).items():
                domain_curves.append(
                    dict(arm=arm, step=row["step"], domain=name, groups=row["counts"][name], **metrics)
                )
        segments.extend(dict(arm=arm, **b) for b in blocks(series, 16))
        proof = root() / "swanlab" / arm / "verified.json"
        if proof.is_file():
            receipt = read(proof)
            confirm_tracking(receipt, arm, read(folder / "config.json"), series)
            receipts.append(receipt)
    if (
        len({r["initial"] for r in runs if r["arm"] != "warm"}) > 1
        or len({r["common_start"] for r in runs if r["arm"] != "warm"}) > 1
    ):
        raise ValueError("Different initial parameters")
    emit("training", runs)
    emit("steps", updates)
    emit("blocks", segments)
    emit("online-rewards", domain_curves)
    emit("swanlab", receipts)
    if any(x["arm"] != "warm" for x in runs):
        order, totals, pairs = recount_rollouts(runs)
        emit("domain-order", order)
        emit("rl-groups", totals)
        emit("rl-matched", pairs)
    return runs, receipts


def coverage():
    expected = {("start", d, "sample", k) for d in range(1, 5) for k in DEV[:3]}
    points = ["start", *[f"{arm}-{j:03d}" for arm in ARMS for j in (64, 128, 192)]]
    expected.update((p, d, "dev", k) for p in points for d in range(1, 5) for k in DEV)
    expected.update(
        (p, 4, "external", k) for p in points if p == "start" or p.endswith("-192") for k in PUBLIC
    )
    return expected


def run(complete=False):
    panels, all_scores = collect()
    runs, receipts = archives()
    expected = coverage()
    missing = expected.difference(panels)
    print(
        f"Panels {len(expected) - len(missing)}/{len(expected)}. Audited runs {len(runs)}. SwanLab {len(receipts)}."
    )
    if complete:
        extra = set(panels) - expected
        if missing or extra or len(runs) != 5 or len(receipts) != 5:
            raise ValueError(f"Incomplete data: {len(missing)} missing and {len(extra)} extra panels")
        emit("regrade", replay_proofs(all_scores))
    stages, deltas = breakdown(panels)
    emit("evaluations", all_scores)
    emit("changes", flips(panels))
    emit("stage-decomposition", stages)
    emit("gap-decomposition", deltas)
    emit("paired-effects", paired_effects(panels))
    emit("interim-effects", interim(panels))
    emit("versus-start", vs_start(panels))
    emit("initial-cohorts", cohort_rows(panels))
    counts = {x["uid"]: len(x["truth"]["instruction_id"]) for x in subset("dev") if x["domain"] == "if"}
    emit("constraints", instruction_metrics(panels, counts))
    emit("cap-sensitivity", cap_sensitivity(panels))
    emit("depth-interaction", depth_interaction(panels))
    emit("stage-interaction", compare_windows(panels))
    emit("strata", subgroups(panels))
    emit("sample-depth", sampling_rows(panels))
    emit("sample-changes", depth_effects(panels))
    if complete:
        counts = joint_counts(panels)
        emit("joint-counts", counts)
        emit("gap-sources", sources(counts))
        verify_counts()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--complete", action="store_true")
    run(**vars(parser.parse_args()))
