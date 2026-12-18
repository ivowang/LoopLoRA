"""Archive numeric points and check all recorded values in the private loora project."""

from argparse import ArgumentParser
import csv
import fcntl
from hashlib import sha256
from importlib import import_module
import json
from pathlib import Path

from experiments import swanlab_tracking as online
from . import manifest

common = import_module("experiments.inkling-fisher-ablation-seed11.tracking")
HERE = manifest.BUNDLE
ROOT = Path("/data0/ziyi/looplora") / manifest.HERE.name
GROUPS = [(m, b) for m in ("ouro", "inkling") for b in ("trace", "crg")]
KEYS = [f"{m}/{b}/{a}" for m, b in GROUPS for a in ("final-local", "multi-local", "prediction-only")]
load, save = common.load, common.save


def receipt(path, directory):
    runs = []
    for line in path.read_text().splitlines():
        if line.startswith("{") and '"project"' in line:
            values = json.loads(line)
            if values["trajectory"] != "/".join(directory.parts[-2:]):
                raise ValueError(f"Tracker points to the wrong experiment at {directory}.")
            runs.append({key: values[key] for key in ("id", "mode", "project", "url")})
    if not runs or any(row != runs[0] for row in runs):
        raise ValueError(f"Missing or ambiguous run IDs at {path}.")
    common.remote_id(runs[0], directory)
    return runs[0]


def receipts():
    rows = {}
    for name in KEYS:
        m, b, a = name.split("/")
        path = ROOT / m / "swanlab/online" / b / a / "tracker.log"
        rows[name] = receipt(path, ROOT / name)
    if len({row["id"] for row in rows.values()}) != 12:
        raise ValueError("Duplicate SwanLab run IDs.")
    return rows


def train_points(name):
    m, b, a = name.split("/")
    folder = ROOT / name
    data = load(HERE / "report" / f"{m}-{b}" / f"{a}.json")
    record = data["run"]
    cfg = record["config"]
    if (
        cfg != load(folder / "config.json")
        or record["estimator"] != load(folder / "estimator.json")
        or record["artifacts"]["files"]["train.log"] != sha256((folder / "train.log").read_bytes()).hexdigest()
    ):
        raise ValueError("Unverified training log or configuration.")
    points, done = online.collect(ROOT / m, folder, data["order"], cfg["depths"], benchmark=b)
    if not done or points[-1].stream != "progress" or points[-1].values["progress/finalized"] != 1:
        raise ValueError("Unfinished training data or generation.")
    return points


def repeat_metrics(group, arms):
    if set(arms) != set(group["arms"]):
        raise ValueError("Missing terminal rechecks.")
    fields = {}
    for arm, row in arms.items():
        expected = group["arms"][arm]["scores"]["A"]
        for key in ("forward", "reverse"):
            if abs(row[key]["official"] * 100 - expected) > 1e-9:
                raise ValueError("Different primary score in retest.")
            fields[f"terminal_score_{key}/{arm}"] = row[key]["repeat"] * 100
        fields[f"terminal_score_official/{arm}"] = row["forward"]["official"] * 100
        for key in ("forward", "reverse", "between"):
            for field in ("text", "finish"):
                fields[f"terminal_{key}_{field}/{arm}"] = row[key]["totals"][field]
    return fields


def measured(model, bench):
    manifest.verify(HERE / "report")
    manifest.verify_retests(HERE / "report")
    name = f"{model}-{bench}"
    group = load(HERE / "report/summary.json")["groups"][name]
    records = load(HERE / "logs" / f"{name}.json")
    if (group["model"], group["bench"]) != (model, bench) or set(records) != {s.split("/")[2] for s in KEYS}:
        raise ValueError("Wrong drift run or missing control.")
    for arm, evidence in records.items():
        if not evidence["preflight"]["exact_native"] or not evidence["preflight"]["exact_repeat"]:
            raise ValueError("Unverified native readouts.")
        if len(evidence["pairs"]) != group["new_runs"]["pairs"] // 3:
            raise ValueError("Incomplete drift trajectory.")
    with (HERE / "report/directions.csv").open() as f:
        directions = [r for r in csv.DictReader(f) if (r["model"], r["bench"]) == (model, bench)]
    points = common.DRIFT.points(group, directions)
    terminal = HERE / "report" / name / "terminal.json"
    points[-1].values.update(repeat_metrics(group, load(terminal)["arms"]))
    return points


def send(model, bench):
    import swanlab

    points = measured(model, bench)
    directory = ROOT / "drift" / f"{model}-{bench}"
    path, sdk = directory / "swanlab.json", directory / "sdk"
    sdk.mkdir(exist_ok=True, parents=True)
    with (directory / "send.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if path.is_file():
            return load(path)
        depth = 3 if model == "inkling" else 4
        cfg = dict(
            model=model,
            method="refinement-drift",
            seed=11,
            rank=8,
            train_depth=depth,
            depths=list(range(2, depth + 1)),
            order="order1" if bench == "trace" else "algorithmic",
        )
        run = online.open_run(swanlab, ROOT, directory, cfg, sdk, "online")
        try:
            proof = dict(project=online.PROJECT, mode=run.mode, id=run.id, url=run.url)
            common.remote_id(proof, directory)
            for record in points:
                run.log(record.values, step=record.step)
        except Exception as exc:
            run.finish(state="crashed", error=type(exc).__name__)
            raise
        run.finish(state="success")
        save(path, proof)
        return proof


def verify():
    import swanlab

    api = swanlab.Api()
    rows = load(HERE / "swanlab-runs.json")
    if rows != receipts():
        raise ValueError("The training receipts have changed.")
    for m, b in GROUPS:
        key = f"drift/{m}-{b}"
        rows[key] = load(ROOT / key / "swanlab.json")
    output = {}
    for name, proof in rows.items():
        run = api.run(common.remote_id(proof, ROOT / name))
        if name in KEYS:
            points = train_points(name)
            series = points[:-1]
            status = {"final_progress": common.check_progress(run, points[-1])}
        else:
            points = series = measured(*name.split("/")[1].split("-"))
            status = {}
        metrics, count = common.DRIFT.CHECK(run, series)
        common.archive_points(HERE / "logs" / f"{name}.jsonl", points)
        output[name] = proof | dict(metrics=metrics, points=count, state=run.state, **status)
        print(name, run.state, metrics, count, flush=True)
    save(HERE / "logs/swanlab-verified.json", output)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("receipts", "send-drift", "verify"))
    action = parser.parse_args().action
    if action == "receipts":
        save(HERE / "swanlab-runs.json", receipts())
    elif action == "verify":
        verify()
    else:
        for group in GROUPS:
            send(*group)
