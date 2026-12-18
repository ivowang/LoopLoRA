"""Verify the six live SwanLab runs and record audited aggregate drift on project loora."""

import argparse
import csv
import fcntl
from hashlib import sha256
from importlib import import_module
import json
from math import isclose
import os
from pathlib import Path
from urllib.parse import urlparse

from experiments import swanlab_tracking as online


HERE = Path(__file__).resolve().parent
BUNDLE = Path(os.environ.get("LOOPLORA_INKLING_ABLATION_BUNDLE", HERE))
ROOT = Path("/data0/ziyi/looplora") / HERE.name
DRIFT = import_module("experiments.refinement-drift-seed11.tracking")


def load(path):
    return json.loads(path.read_bytes())


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")


def archive_points(path, records):
    lines = []
    for record in records:
        if not record.values or any(type(v) not in (float, int) for v in record.values.values()):
            raise ValueError("Only nonempty metric series belong in the archive.")
        values = dict(stream=record.stream, step=record.step, values=record.values)
        lines.append(json.dumps(values, sort_keys=True, allow_nan=False, separators=(",", ":")))
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n")


def remote_id(receipt, directory):
    owner, project, category, rid = urlparse(receipt["url"]).path.strip("/").split("/")
    expected = "looplora_" + sha256(str(directory).encode()).hexdigest()[:20]
    if (project != online.PROJECT or receipt["project"] != project or category != "runs"
            or rid != expected or receipt["id"] != rid or receipt["mode"] != "online"):
        raise ValueError(f"Wrong project or trajectory for {directory.name}.")
    return f"{owner.lstrip('@')}/{project}/{rid}"


def check_progress(run, point):
    rows = run.metrics(sorted(point.values), sample=1500, ignore_timestamp=True)["list"]
    if {r["key"] for r in rows} != set(point.values):
        raise ValueError("Missing progress field.")
    for row in rows:
        final = row["metrics"][-1]
        if final["index"] != point.step or final["data"] != point.values[row["key"]]:
            raise ValueError("Wrong final progress step or value.")
    return len(rows)


def train_points(key):
    bench, arm = key.split("/")
    directory = ROOT / key
    config = load(directory / "config.json")
    data = load(BUNDLE / "report" / bench / f"{arm}.json")
    if (config != data["run"]["config"]
            or data["run"]["artifacts"]["files"][f"{key}/train.log"] != sha256((directory / "train.log").read_bytes()).hexdigest()):
        raise ValueError("Run or source log differs from the audited study.")
    records, done = online.collect(ROOT, directory, data["order"], config["depths"], benchmark=bench)
    if not done or records[-1].stream != "progress" or records[-1].values["progress/finalized"] != 1:
        raise ValueError("Incomplete training or test matrix.")
    return records[:-1], records[-1]


def terminal_metrics(retest, summary):
    if retest["bench"] != summary["bench"] or set(retest["arms"]) != set(summary["arms"]):
        raise ValueError("Wrong benchmark or method in terminal replay.")
    values = {}
    for arm, data in retest["arms"].items():
        averages = data["averages"]
        if not isclose(100 * averages["official"], summary["arms"][arm]["scores"]["A"], abs_tol=1e-10):
            raise ValueError("Replay must refer to the original score.")
        for label in ("official", "a", "b"):
            values[f"terminal_score_{label}/{arm}"] = 100 * averages[label]
        for pair in ("official_a", "official_b", "a_b"):
            values[f"terminal_text_{pair}/{arm}"] = data["totals"][pair]["text"]
    return values


def first_metrics(data):
    stats = {f"first_stage/{f}": sum(r[f] for r in data["changes"].values()) for f in ("count", "text", "finish")}
    return stats | {"first_stage/metrics_changed": len(data["comparison"]["metrics_changed"])}


def drift_points(bench):
    summary = load(BUNDLE / "report/summary.json")["groups"][bench]
    logs = load(BUNDLE / "logs" / f"drift-{bench}.json")
    n = len(summary["order"])
    if (set(summary["arms"]) != set(logs) or len(logs) != 4
            or any(len(v["pairs"]) != n * (n - 1) // 2 for v in logs.values())):
        raise ValueError("Expected four matched Inkling trajectories.")
    with (BUNDLE / "report/directions.csv").open() as f:
        directions = [x for x in csv.DictReader(f) if x["bench"] == bench]
    if len(directions) != (n - 1) * 12:
        raise ValueError("Incomplete first-task cross-evaluation.")
    points = DRIFT.points(summary, directions)
    points[-1].values.update(terminal_metrics(load(BUNDLE / "report/retest" / f"{bench}.json"), summary))
    if bench == "trace":
        check = load(BUNDLE / "report/retest/trace-first-stage.json")
        points.insert(0, online.Point("first_stage", 1, first_metrics(check)))
    return points


def send(bench, directory, records):
    import swanlab

    directory.mkdir(exist_ok=True, parents=True)
    path = directory / "swanlab.json"
    with (directory / "send.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if path.is_file():
            return load(path)
        sdk = directory / "sdk"
        sdk.mkdir(exist_ok=True)
        cfg = dict(model="inkling", method="refinement-drift", seed=11, rank=8, train_depth=3, depths=[2, 3],
                   order="order1" if bench == "trace" else "algorithmic")
        run = online.open_run(swanlab, ROOT, directory, cfg, sdk, "online")
        try:
            receipt = dict(project=online.PROJECT, mode=run.mode, id=run.id, url=run.url)
            remote_id(receipt, directory)
            for record in records:
                run.log(record.values, step=record.step)
        except Exception as exc:
            run.finish(state="crashed", error=type(exc).__name__)
            raise
        run.finish(state="success")
        save(path, receipt)
    return receipt


def verify():
    import swanlab

    api = swanlab.Api()
    data = {}
    for name, receipt in load(HERE / "swanlab-runs.json").items():
        run = api.run(remote_id(receipt, ROOT / name))
        points, last = train_points(name)
        metrics, count = DRIFT.CHECK(run, points)
        data[name] = receipt | dict(metrics=metrics, points=count, state=run.state, final_progress=check_progress(run, last))
        archive_points(BUNDLE / "logs" / f"{name}.jsonl", [*points, last])
        print(name, run.state, metrics, count, flush=True)
    for bench in ("trace", "crg"):
        directory = ROOT / "drift" / bench
        receipt = load(directory / "swanlab.json")
        run = api.run(remote_id(receipt, directory))
        metrics, count = DRIFT.CHECK(run, drift_points(bench))
        data[f"drift/{bench}"] = receipt | dict(metrics=metrics, points=count, state=run.state)
        print(bench, "drift", run.state, metrics, count, flush=True)
    save(BUNDLE / "logs/swanlab-verified.json", data)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("send-drift", "verify"))
    args = parser.parse_args()
    if args.action == "verify":
        verify()
    else:
        for name in ("trace", "crg"):
            print(send(name, ROOT / "drift" / name, drift_points(name)), flush=True)
