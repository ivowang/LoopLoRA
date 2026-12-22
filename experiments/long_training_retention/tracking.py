"""Log only numeric dev metrics for the pinned retrospective study on the exposure axis."""

from argparse import ArgumentParser
import fcntl
from importlib import import_module
import json
from math import isfinite
from pathlib import Path

from experiments import swanlab_tracking as online
from .catalog import TAGS, read_csv, require

REPORT = Path(__file__).resolve().parent / "report"
ROOT = Path("/data0/ziyi/looplora/long-training-retention-seed101")
METRICS = (
    "A",
    "P",
    "F",
    "F_old",
    "loss",
    "gain",
    "S",
    "M",
    "drift",
    "abs_drift",
    "score_changes",
    "text_changes",
    "F_lo",
    "F_hi",
    "trim_F",
    "unique_F",
)


def trajectory_points(tag, rows):
    from .trajectory import targets

    n = 8 if tag.endswith("trace") else 10
    subset = [r for r in rows if r["tag"] == tag]
    result = {b: {} for b in targets(tag)}
    cells = {(b, k, i) for b in result for k in range(1, n + 1) for i in range(1, k + 1)}
    for row in subset:
        b, k, i = (int(row[v]) for v in ("budget", "stage", "position"))
        require((b, k, i) in cells, "Duplicate or out of scope stage")
        cells.remove((b, k, i))
        key = f"stage_{k:02d}/" + row["task"]
        require(key not in result[b], "Duplicate task")
        result[b][key] = float(row["score"])
    require(not cells, "Missing stage")
    return result


def records(report, method, tag):
    def sample(table):
        return [r for r in read_csv(report / (table + ".csv")) if r["tag"] == tag and r["method"] == method]

    expected = {
        int(r["budget"])
        for r in map(json.loads, (REPORT / "weights.jsonl").read_text().splitlines())
        if r["method"] == method and r["tag"] == tag
    }
    summary = sample("budgets")
    tasks = sample("tasks")
    names = {r["task"] for r in read_csv(REPORT / "splits.csv") if tag.endswith(r["benchmark"])}
    require(
        len(summary) == len(expected)
        and {int(r["budget"]) for r in summary} == expected
        and len(tasks) == len(names) * len(expected),
        "Incomplete exposure grid",
    )
    path = trajectory_points(tag, read_csv(report / "path.csv")) if method == "fisher" else {}
    points = []
    for entry in sorted(summary, key=lambda r: int(r["budget"])):
        b = int(entry["budget"])
        values = {"mean/" + k: float(entry[k]) for k in METRICS}
        group = [r for r in tasks if int(r["budget"]) == b]
        require(len(group) == len(names) and {r["task"] for r in group} == names, "Incomplete task split")
        for row in group:
            for k, label in zip("APF", ("immediate", "final", "net_forgetting"), strict=True):
                values[label + "/" + row["task"]] = float(row[k])
        values.update(path.get(b, {}))
        require(all(map(isfinite, values.values())), "Nonfinite score")
        points.append(online.Point("exposures", b, values))
    return points


def archive_records(folder):
    """Keep the paired original-machine archive outside the frozen local reruns."""
    from statistics import fmean
    from .analysis import CRG

    path = read_csv(folder / "path.csv")
    summary = read_csv(folder / "budgets.csv")
    require([int(r["budget"]) for r in summary] == [128000, 256000], "Incomplete archive pair")
    require(len(path) == 2 * len(CRG) ** 2, "Incomplete archived predictions")
    points = []
    for r in summary:
        b = int(r["budget"])
        values = {"mean/" + k: float(r[k]) for k in ("A", "P", "M", "F", "loss", "gain", "advantage")}
        cells = {(k, i): name for k in range(1, 11) for i, name in enumerate(CRG, 1)}
        for row in path:
            if int(row["budget"]) != b:
                continue
            k, i = int(row["stage"]), int(row["position"])
            require(cells.pop((k, i), None) == row["task"], "Different or repeated archived task")
            score = float(row["score"])
            require(0 <= score <= 100, "Invalid archived score")
            values[f"stage_{k:02d}/" + row["task"]] = score
        require(not cells and all(map(isfinite, values.values())), "Missing archived task")
        for i, task in enumerate(CRG, 1):
            a, p = values[f"stage_{i:02d}/" + task], values["stage_10/" + task]
            values["immediate/" + task] = a
            values["final/" + task] = p
            values["net_forgetting/" + task] = a - p
        for metric, series in (("A", "immediate"), ("P", "final"), ("F", "net_forgetting")):
            estimate = fmean(values[series + "/" + t] for t in CRG)
            require(abs(estimate - values["mean/" + metric]) < 1e-8, "Different archived mean")
        points.append(online.Point("exposures", b, values))
    return points


def send(prior, folder, tag, method, points):
    import swanlab

    path = folder / "swanlab.json"
    if path.exists():
        record = json.loads(path.read_bytes())
        require(record["digest"] == prior.digest(points), "Attempt to change previously logged evidence")
        return record
    model, bench = tag.split("-")
    depth = 4 if model == "ouro" else 3
    config = dict(
        model=model,
        order="order1" if bench == "trace" else "algorithmic",
        train_depth=depth,
        depths=[depth],
        method="multi-depth-fisher" if method == "fisher" else "inflora",
        rank=8,
        seed=101,
        eval_split="dev",
        eval_backend="native",
        auxiliary_depth_weight=0.0,
    )
    sdk = folder / "swanlab"
    sdk.mkdir(exist_ok=True)
    run = online.open_run(swanlab, ROOT, folder, config, sdk, "online")
    try:
        record = dict(
            project=online.PROJECT, id=run.id, url=run.url, mode=run.mode, digest=prior.digest(points)
        )
        for p in points:
            run.log(p.values, step=p.step)
    except Exception as exc:
        run.finish(state="crashed", error=type(exc).__name__)
        raise
    run.finish(state="success")
    path.write_text(json.dumps(record, sort_keys=True) + "\n")
    return record


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=("send", "verify"))
    cli.add_argument("--tag", choices=TAGS)
    args = cli.parse_args()
    prior = import_module("experiments.loop-interventions-seed11.tracking")
    receipts = {}
    for tag in [args.tag] if args.tag else TAGS:
        methods = ["fisher", "inflora"] + (["inflora-archive-5090"] if tag == "ouro-crg" else [])
        for method in methods:
            points = (
                archive_records(REPORT / "inflora-ouro-crg")
                if method == "inflora-archive-5090"
                else records(REPORT, method, tag)
            )
            folder = ROOT / "tracking" / tag / ("multi-depth-fisher" if method == "fisher" else method)
            folder.mkdir(exist_ok=True, parents=True)
            with (folder / "tracker.lock").open("a") as f:
                fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
                record = (
                    send(prior, folder, tag, method, points)
                    if args.action == "send"
                    else prior.check(folder, points)
                )
                receipts[f"{method}/{tag}"] = record
                print(tag, method, record["id"], len(points), flush=True)
    if args.action == "verify" and not args.tag:
        (REPORT / "swanlab.json").write_text(json.dumps(receipts, sort_keys=True, indent=2) + "\n")
