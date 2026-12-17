"""Report joint LoRA to loora against cumulative optimizer steps."""

import argparse
from collections import defaultdict
import fcntl
import json
from math import isclose
from pathlib import Path
import time
from urllib.parse import urlparse

from experiments import swanlab_tracking as online
from .protocol import BENCHMARKS, MODELS, ROOT, read


def collect(directory, cfg, frozen, benchmark, since=0):
    train = online.read_json(directory / "training.json")
    progress = train or online.read_json(directory / "progress.json") or read(directory / "started.json")
    meta = progress["meta"]
    cuts = meta["budget_cuts"]
    points = []
    tokens, total = 0, 0.
    for row in progress.get("rows", []):
        step = row["update"]
        tokens += row["target_tokens"]
        total += row["target_tokens"] * row["batch_loss"]
        if step <= since or (step != 1 and step % 10 and step not in cuts):
            continue
        point = dict(row, loss=total / tokens, optimizer_update=step, cumulative_target_tokens=tokens)
        fields = online.TRAIN_FIELDS + ("optimizer_update", "examples", "tasks", "padded_tokens",
                                        "peak_bytes", "cumulative_target_tokens")
        points.append(online.Point("train", step, online.scalars("train", point, fields)))
    evaluations, complete = online.evaluation_points(directory, meta["order"], cfg["depths"], frozen,
                                                      benchmark=benchmark)
    for p in evaluations:
        points.append(online.Point(p.stream, cuts[p.step - 1] if p.step else 0, p.values))
    result = online.read_json(directory / "results.json")
    done = bool(train and result and complete == len(cuts) and len(evaluations) == len(cuts) + 1)
    if done:
        values = online.score_metrics("final", result["final"], benchmark=benchmark)
        points.append(online.Point("final", cfg["train_depth"], values))
    return points, done


def follow(model, bench):
    import swanlab

    root = ROOT / model
    directory = root / bench / "lora-mixed"
    sdk = directory / "swanlab"
    sdk.mkdir(exist_ok=True)
    cfg = read(directory / "config.json")
    frozen = read(Path(cfg["frozen_reference"]))["scores"]["0"]
    with (sdk / "tracker.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        group = Path(f"{ROOT.name}-{model}")
        run = online.open_run(swanlab, group, directory, cfg, sdk, "online")
        seen = {}
        try:
            receipt = dict(project=online.PROJECT, mode=run.mode, id=run.id, url=run.url)
            print(json.dumps(receipt), flush=True)
            (directory / "swanlab.json").write_text(json.dumps(receipt) + "\n")
            while True:
                points, done = collect(directory, cfg, frozen, bench, since=seen.get("train", 0))
                for point in points:
                    if point.step > seen.get(point.stream, -1):
                        run.log(point.values, step=point.step)
                        seen[point.stream] = point.step
                if done:
                    break
                time.sleep(30)
        except Exception as error:
            run.finish(state="crashed", error=type(error).__name__)
            raise
        else:
            run.finish(state="success")


def check_series(run, points):
    """Compare all emitted scalars, including intermediate values and step coordinates."""
    expected = defaultdict(list)
    for point in points:
        for key, value in point.values.items():
            expected[key].append((point.step, value))
    if run.state != "FINISHED" or not expected or max(map(len, expected.values())) > 1500:
        raise ValueError("Expected a completed run with at most 1,500 points per series.")
    keys = sorted(expected)
    for start in range(0, len(keys), 12):
        chunk = keys[start:start + 12]
        series = run.metrics(chunk, sample=1500, ignore_timestamp=True)["list"]
        if sorted(entry["key"] for entry in series) != chunk:
            raise ValueError("Incomplete online metrics.")
        for entry in series:
            key = entry["key"]
            for (step, value), received in zip(expected[key], entry["metrics"], strict=True):
                if (step != received["index"]
                        or not isclose(value, received["data"], rel_tol=2e-6, abs_tol=1e-7)):
                    raise ValueError(f"Incorrect SwanLab point for {key} at step {step}.")
    return len(expected), sum(map(len, expected.values()))


def check(model, bench):
    import swanlab

    directory = ROOT / model / bench / "lora-mixed"
    cfg = read(directory / "config.json")
    frozen = read(Path(cfg["frozen_reference"]))["scores"]["0"]
    points, done = collect(directory, cfg, frozen, bench)
    receipt = read(directory / "swanlab.json")
    owner, project, kind, identifier = urlparse(receipt["url"]).path.strip("/").split("/")
    if not done or (project, kind, identifier) != (online.PROJECT, "runs", receipt["id"]):
        raise ValueError("Missing final scores or inconsistent SwanLab receipt.")
    run = swanlab.Api().run(f"{owner.lstrip('@')}/{project}/{identifier}")
    keys, count = check_series(run, points)
    print(json.dumps(dict(model=model, benchmark=bench, state=run.state, metrics=keys, points=count)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=MODELS)
    parser.add_argument("bench", choices=BENCHMARKS)
    parser.add_argument("--check", action="store_true", help="Verify a completed online run without logging.")
    args = parser.parse_args()
    if args.check:
        check(args.model, args.bench)
    else:
        follow(args.model, args.bench)
