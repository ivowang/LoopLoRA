"""Upload only aggregate statistics to the existing private SwanLab project, then read them back."""

import argparse
import csv
import fcntl
from importlib import import_module
import json
from pathlib import Path
from statistics import mean
import time
from urllib.parse import urlparse

from experiments import swanlab_tracking as online

from .report import HERE, TITLE

ROOT = Path("/data0/ziyi/looplora/refinement-drift-seed11")
CHECK = import_module("experiments.mixed-lora-seed11.tracking").check_series


def points(group, directions):
    values = {k: {} for k in range(2, len(group["order"]) + 1)}
    for arm, summary in group["arms"].items():
        for k in values:
            stage = summary["profile"]["all"]["stages"][str(k)]
            values[k].update({f"{key}/{arm}": value for key, value in stage.items()})
    for row in directions:
        k = int(row["stage"])
        if k not in values:
            raise ValueError("Invalid stage for first-task directions.")
        arm, ref = row["arm"], row["reference"]
        values[k][f"direction_{ref}/{arm}"] = float(row["alignment"])
        values[k][f"weight_norm_squared/{arm}"] = float(row["U"])
    return [online.Point("drift", k, p) for k, p in values.items()]


def available(directory, meta, seen):
    """Publish a stage only when every earlier task has a validated full-position result."""
    for arm in meta["runs"]:
        for k in range(seen.get(arm, 1) + 1, len(meta["order"]) + 1):
            cells = []
            for i, task in enumerate(meta["order"][:k - 1], 1):
                path = directory / arm / f"i{i:02}-k{k:02}.json"
                if not path.exists():
                    break
                data = json.loads(path.read_bytes())
                identity = data["identity"]
                cell = data["stats"]["all"]
                if ((i, k, task) != (identity["i"], identity["k"], identity["task"])
                        or cell["count"] != meta["tasks"][task]["count"]):
                    raise ValueError(f"Unexpected live cell at {path}")
                cells.append(cell)
            if len(cells) != k - 1:
                break
            values = {f"{f}/{arm}": mean(c[f] for c in cells) for f in cells[0] if f != "count"}
            yield online.Point(arm, k, values)


def stream(name):
    directory = ROOT / name
    meta = json.loads((directory / "inputs.json").read_bytes())
    seen = {}
    if name.startswith("ouro"):
        with (HERE / "report/directions.csv").open() as f:
            directions = [r for r in csv.DictReader(f) if r["bench"] == meta["bench"]]
        yield from points({"arms": {}, "order": meta["order"]}, directions)
    while True:
        for point in available(directory, meta, seen):
            yield point
            seen[point.stream] = point.step
        if all(seen.get(a) == len(meta["order"]) and (directory / a / "complete.json").is_file()
               for a in meta["runs"]):
            return
        time.sleep(30)


def completed(name):
    data = json.loads((HERE / "report/summary.json").read_bytes())
    group = data["groups"][name]
    log = json.loads((HERE / f"logs/{name}.json").read_bytes())
    model, bench = name.split("-")
    if (log["inputs"] != json.loads((ROOT / name / "inputs.json").read_bytes())
            or set(log["runs"]) != set(group["arms"]) or (model, bench) != (group["model"], group["bench"])):
        raise ValueError("Upload only verified production records.")
    with (HERE / "report/directions.csv").open() as f:
        directions = [r for r in csv.DictReader(f) if model == "ouro" and r["bench"] == bench]
    return points(group, directions)


def send(name, records):
    import swanlab

    model, bench = name.split("-")
    depth = 4 if model == "ouro" else 3
    directory = ROOT / model / f"{bench}-drift"
    sdk = directory / "swanlab"
    sdk.mkdir(exist_ok=True, parents=True)
    saved = directory / "swanlab.json"
    if saved.is_file():
        return json.loads(saved.read_bytes())
    cfg = dict(model=model, method="refinement-drift", seed=11, train_depth=depth,
               order="order1" if bench == "trace" else "algorithmic", depths=list(range(2, depth + 1)))
    run = online.open_run(swanlab, ROOT, directory, cfg, sdk, "online")
    try:
        receipt = dict(project=online.PROJECT, mode=run.mode, id=run.id, url=run.url)
        print(json.dumps(receipt), flush=True)
        for record in records:
            run.log(record.values, step=record.step)
            print(name, record.stream, record.step, flush=True)
    except Exception as exc:
        run.finish(state="crashed", error=type(exc).__name__)
        raise
    else:
        run.finish(state="success")
        saved.write_text(json.dumps(receipt) + "\n")
    return receipt


def verify(name, records):
    import swanlab

    model, bench = name.split("-")
    receipt = json.loads((ROOT / model / f"{bench}-drift/swanlab.json").read_bytes())
    owner, project, kind, identifier = urlparse(receipt["url"]).path.strip("/").split("/")
    if (project, kind, identifier) != (online.PROJECT, "runs", receipt["id"]):
        raise ValueError("Incompatible online run.")
    data = swanlab.Api().run(f"{owner.lstrip('@')}/{project}/{identifier}")
    metrics, count = CHECK(data, records)
    return receipt | {"metrics": metrics, "points": count, "state": data.state}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["send", "verify", "follow"])
    parser.add_argument("--group", choices=TITLE)
    args = parser.parse_args()
    if args.action == "follow" and not args.group:
        parser.error("Choose one live study with --group.")
    results = {}
    for name in ([args.group] if args.group else TITLE):
        series = stream(name) if args.action == "follow" else completed(name)
        with (ROOT / name / "tracking.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            results[name] = verify(name, series) if args.action == "verify" else send(name, series)
        print(json.dumps({name: results[name]}), flush=True)
    if args.action == "verify" and args.group is None:
        (HERE / "swanlab-runs.json").write_text(json.dumps(results, indent=2, sort_keys=True) + "\n")
