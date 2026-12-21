"""Publish only numerical diagnostics to the authenticated loora project. Verify via API readback."""

from argparse import ArgumentParser
import csv
import fcntl
from importlib import import_module
import json
from math import isfinite
from pathlib import Path

from experiments import swanlab_tracking as online

prior = import_module("experiments.loop-interventions-seed11.tracking")
HERE = Path(__file__).resolve().parent
ROOT = Path("/data0/ziyi/looplora") / HERE.name
REPORT = HERE / "report"
FIELDS = (
    "calibration_tokens",
    "supervised_tokens",
    "variance",
    "same_sequence",
    "same_offset",
    "unshuffled_fraction",
    "branch_energy",
    "scale_error_max",
    "condition_max",
    "condition_exact_max",
    "norm_paired",
    "norm_shuffle",
    "norm_exact",
    "history_s",
    "probes_s",
    "peak_gib",
)


def calibration(group, rows, fields=FIELDS):
    model, b = group.split("-")
    if [int(x["i"]) for x in rows] != list(range(1, 8 if b == "trace" else 10)):
        raise ValueError("Incomplete switch list.")
    result = []
    for x in rows:
        values = {"calibration/" + k: float(x[k]) for k in fields}
        if not all(map(isfinite, values.values())) or (x["model"], x["bench"]) != (model, b):
            raise ValueError("Invalid measurement.")
        result.append(online.Point("calibration", int(x["i"]), values))
    return result


def records(group, stage):
    model, b = group.split("-")
    if stage == "calibration":
        with (REPORT / f"inventory-{model}.csv").open() as f:
            return calibration(group, [r for r in csv.DictReader(f) if r["bench"] == b])
    data = json.loads((REPORT / "metrics.json").read_bytes())[group]
    if len(data) != (7 if b == "trace" else 9):
        raise ValueError("Missing switches in validated results.")
    result = []
    for i, values in enumerate(data, 1):
        if not values or not all(map(isfinite, values.values())):
            raise ValueError("Nonfinite or missing diagnostic.")
        result.append(online.Point("diagnostic", i, values))
    return result


def send(group, stage, folder, points):
    import swanlab

    path = folder / "swanlab.json"
    if path.is_file():
        rec = json.loads(path.read_bytes())
        if rec["digest"] != prior.digest(points):
            raise ValueError("Metrics changed after upload.")
        return rec
    m, b = group.split("-")
    depth = 4 if m == "ouro" else 3
    cfg = dict(
        model=m,
        order="order1" if b == "trace" else "algorithmic",
        train_depth=depth,
        depths=[depth],
        calibration_cap=128,
        method="cross-loop-frozen-" + stage,
        seed=11,
        rank=8,
        eval_split="dev",
        panel_cap=128,
        eval_backend="vllm",
        auxiliary_depth_weight=0.0,
        probe_width=8,
    )
    sdk = folder / "swanlab"
    sdk.mkdir(exist_ok=True)
    run = online.open_run(swanlab, ROOT, folder, cfg, sdk, "online")
    try:
        rec = dict(project=online.PROJECT, id=run.id, url=run.url, mode=run.mode, digest=prior.digest(points))
        for point in points:
            run.log(point.values, step=point.step)
    except Exception as exc:
        run.finish(state="crashed", error=type(exc).__name__)
        raise
    else:
        run.finish(state="success")
        path.write_text(json.dumps(rec, sort_keys=True) + "\n")
        return rec


def main():
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=("send", "verify"))
    cli.add_argument("stage", choices=("calibration", "results"))
    cli.add_argument("--group", choices=prior.design.GROUPS)
    args = cli.parse_args()
    receipts = {}
    for group in [args.group] if args.group else prior.design.GROUPS:
        m, b = group.split("-")
        folder = ROOT / m / (b + "-" + args.stage)
        folder.mkdir(exist_ok=True, parents=True)
        with (folder / "tracker.lock").open("a") as f:
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
            points = records(group, args.stage)
            rec = (
                send(group, args.stage, folder, points)
                if args.action == "send"
                else prior.check(folder, points)
            )
            receipts[group] = rec
            print(group, rec["id"], len(points), flush=True)
    if args.action == "verify" and not args.group:
        (HERE / ("swanlab-" + args.stage + ".json")).write_text(
            json.dumps(receipts, sort_keys=True, indent=2) + "\n"
        )


if __name__ == "__main__":
    main()
