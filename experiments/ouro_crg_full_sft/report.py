"""Publish a seed from verified records, or reproduce the study from portable archives."""

import argparse
import csv
from pathlib import Path
import shutil

from .analysis import SEEDS, across_seeds, summarize
from .audit import audit_seed, require
from .common import ACTIVE, DEPTHS, HERE, PARAMS, STAGES, TASKS, log, read, sha, write
from .records import pack, replay
from .tables import aggregate_text, seed_text


def table(path, items):
    with path.open("w", encoding="utf-8", newline="") as fp:
        writer = csv.DictWriter(fp, fieldnames=list(items[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(items)


def verify_checkpoints(receipt, seed, training, *, depths=DEPTHS):
    require(receipt["seed"] == seed, "Wrong checkpoint audit")
    for d in depths:
        group = receipt["depths"][str(d)]
        require(len(group) == len(TASKS), "Missing stage in checkpoint audit")
        for k, point in enumerate(group, 1):
            require(point["stage"] == k and point["params"] == PARAMS and point["tensors"] == 269
                    and point["gates_identical"] and point["sha256"] == training[d][k-1]["sha256"]
                    and point["changed_from_base"] > 0 and
                    point["changed_from_base"] + len(point["unchanged_active"]) == 267,
                    "Malformed checkpoint audit")
            if k == len(TASKS):
                require(point["master_checked"] and point["master_changed"] == 267,
                        "Missing complete FP32 master update verification")


def describe(seed, cube, training, destination):
    result = summarize(seed, cube)
    result["lr"] = training[2][0]["lr"]
    result["training_sha256"] = training[2][0]["training_sha256"]
    result["selection_sha256"] = training[2][0]["selection_sha256"]
    result["checks"] = dict(stages=len(DEPTHS)*len(STAGES), cells=len(DEPTHS)*len(STAGES)*len(TASKS),
                            generations=sum(c.stats["count"] for d in DEPTHS for k in STAGES
                                            for c in cube[d][k].values()),
                            test_tokens=sum(c.stats["tokens"] for c in cube[2][0].values()),
                            active_parameters=ACTIVE, base_parameters=PARAMS)
    result["training"] = {}
    matrix, trace, by_task, trajectory = [], [], [], []
    for d in DEPTHS:
        run = training[d]
        result["training"][d] = dict(
            updates=sum(r["updates"] for r in run), tokens=sum(r["tokens"] for r in run),
            padded_tokens=sum(r["padded_tokens"] for r in run),
            example_exposures=sum(r["example_exposures"] for r in run),
            clipped_steps=sum(r["clipped_steps"] for r in run),
            peak_bytes=max(r["peak_bytes"] for r in run), seconds=sum(r["seconds"] for r in run))
        for k, r in enumerate(run, 1):
            trace.append(dict(seed=seed, depth=d, stage=k, task=r["task"], lr=r["lr"],
                              updates=r["updates"], tokens=r["tokens"], padded_tokens=r["padded_tokens"],
                              clipped_steps=r["clipped_steps"], **{f"loss_{j}": ep["loss"]
                              for j, ep in enumerate(r["epochs"], 1)}, seconds=r["seconds"],
                              peak_bytes=r["peak_bytes"], sha256=r["sha256"]))
        for k in STAGES:
            for task in TASKS:
                row = cube[d][k][task].stats
                matrix.append(dict(seed=seed, depth=d, stage=k, task=task,
                                   pass_at_1_pct=100*row["score"], **{key: row[key] for key in (
                                       "count", "correct", "format_valid", "nll", "tokens", "lengths",
                                       "cap", "generated_tokens", "ids_sha256", "predictions_sha256")}))
        for k, task in enumerate(TASKS, 1):
            # Last task contributes to A and I, never to BWT.
            by_task.append(dict(seed=seed, depth=d, task_number=k, task=task, old=k < len(TASKS),
                                **result["depths"][d]["per_task"][task]))
        for k, point in result["depths"][d]["trajectory"].items():
            trajectory.append(dict(seed=seed, depth=d, stage=k, **point))
    table(destination/"matrix.csv", matrix)
    table(destination/"training.csv", trace)
    table(destination/"tasks.csv", by_task)
    table(destination/"trajectory.csv", trajectory)
    write(destination/"summary.json", result)
    (destination/"summary.md").write_text(seed_text(result, cube), encoding="utf-8")
    return result


def publish(root, seed, output):
    """Publication requires the test split and a separate real-checkpoint audit."""
    folder = output/f"seed{seed}"
    folder.mkdir(exist_ok=True, parents=True)
    cube, train = audit_seed(root, seed, rescore=True)
    checkpoints = root/f"seed{seed}"/"checkpoints.json"
    verify_checkpoints(read(checkpoints), seed, train)
    shutil.copyfile(checkpoints, folder/"checkpoints.json")
    archive = folder/"records.zip"
    pack(root, seed, archive)
    require(replay(archive, seed) == (cube, train), "Archive round trip failed")
    result = describe(seed, cube, train, folder)
    write(folder/"sha256.json", {p.name: sha(p) for p in sorted(folder.iterdir())
                                 if p.is_file() and p.name != "sha256.json"})
    log("published", seed=seed, archive_sha256=sha(archive), **result["checks"])
    return result


def verify_published(folder, seed, data):
    checks = read(folder/"sha256.json")
    required = {"checkpoints.json", "records.zip", "matrix.csv", "training.csv",
                "tasks.csv", "trajectory.csv", "summary.md", "summary.json"}
    require(set(checks) == required and all(sha(folder/file) == h for file, h in checks.items()),
            f"Release file integrity failure at {folder}")
    cube, training = replay(folder/"records.zip", seed, data)
    verify_checkpoints(read(folder/"checkpoints.json"), seed, training)
    import tempfile
    with tempfile.TemporaryDirectory() as work:
        derived = describe(seed, cube, training, Path(work))
        for file in required - {"checkpoints.json", "records.zip"}:
            require(sha(Path(work)/file) == checks[file], f"Cannot reproduce {folder/file}")
    log("replayed", rescore=bool(data), seed=seed, **derived["checks"])
    return derived, cube


def aggregate(output, data=None, *, check_only=False):
    summaries = []
    frozen = {}
    for seed in SEEDS:
        result, cube = verify_published(output/f"seed{seed}", seed, data)
        summaries.append(result)
        for d in DEPTHS:
            by_task = {task: cube[d][0][task].stats["predictions_sha256"] for task in TASKS}
            frozen.setdefault(d, []).append(by_task)
    for field in ("lr", "training_sha256", "selection_sha256"):
        require(len({r[field] for r in summaries}) == 1, f"Different {field} across seeds")
    summary = across_seeds(summaries)
    summary["frozen_identical"] = {d: all(x == v[0] for x in v) for d, v in frozen.items()}
    summary["lr"] = summaries[0]["lr"]
    text = aggregate_text(summary, summaries)
    if check_only:
        import json
        require(read(output/"summary.json") == json.loads(json.dumps(summary)), "Aggregate drift")
        require((output/"summary.md").read_text(encoding="utf-8") == text, "Narrative drift")
    else:
        write(output/"summary.json", summary)
        (output/"summary.md").write_text(text, encoding="utf-8")
    log("aggregate", increasing_count=summary["increasing_count"], identical=summary["frozen_identical"])


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=("publish", "combine", "verify"))
    cli.add_argument("--root", type=Path, help="Working root with CRG files, to re-score every sample")
    cli.add_argument("--out", type=Path, help="Report directory. Verification defaults to the published copy.")
    cli.add_argument("--seed", type=int, choices=SEEDS)
    args = cli.parse_args()
    if args.out is None:
        if args.action == "verify":
            args.out = HERE/"report"
        elif args.root:
            args.out = args.root/"report"
        else:
            cli.error("Writing a new report requires --root or --out")
    if args.action == "publish":
        if not args.root or not args.seed:
            cli.error("publish requires --root and --seed")
        publish(args.root, args.seed, args.out)
    elif args.action == "verify" and args.seed:
        verify_published(args.out/f"seed{args.seed}", args.seed, args.root)
    else:
        if args.seed:
            cli.error("combine always uses the three prespecified seeds")
        aggregate(args.out, args.root, check_only=args.action == "verify")


if __name__ == "__main__":
    main()
