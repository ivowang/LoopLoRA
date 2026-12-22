"""Publish only numerical diagnostics to the authenticated loora project. Verify via API readback."""

from argparse import ArgumentParser
import csv
import fcntl
from importlib import import_module
import json
from math import isfinite, isclose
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


RULES = ("paired", "state", "diff", "all", "current", "shuffle")
QUALITY = ("positive_folds", "zero_folds", "unreachable_folds", "within_band")
PERFORMANCE = ("old_kl", "new_nll_gain", "new_change_pp", "old_change_pp", "new_half_change_pp")
RESOLUTION_GROUPS = ("inkling-trace", "inkling-crg")


def measures(rows):
    if len(rows) != len(RULES) or {r["arm"] for r in rows} != set(RULES):
        raise ValueError("Incomplete rule list.")
    result = {}
    for row in rows:
        counts = [int(row[k]) for k in QUALITY]
        if min(counts) < 0 or sum(counts[:3]) != 4 or counts[3] > 4:
            raise ValueError("Invalid number of folds.")
        keys = QUALITY if counts[2] else (*QUALITY, *PERFORMANCE)
        for key in keys:
            value = float(row[key])
            if not isfinite(value):
                raise ValueError("Invalid group result.")
            result[row["arm"] + "/" + key] = value
    return result


def selected_routes(rows):
    if len(rows) != 4 or {(v["arm"], v["side"]) for v in rows} != {
        (a, s) for a in ("paired", "state") for s in ("old", "new")
    }:
        raise ValueError("Missing selected-amplitude experts or panel.")
    fields = ["kl", "fixed_kl", "gain", "fixed_gain", "fraction_expert_sets", "fraction_qv"]
    logs = {"selected_" + r["arm"] + "/" + r["side"] + "_" + k: float(r[k]) for r in rows for k in fields}
    if not all(map(isfinite, logs.values())):
        raise ValueError("Invalid routing response.")
    return logs


def records(group, stage):
    model, b = group.split("-")
    if stage == "calibration":
        with (REPORT / f"inventory-{model}.csv").open() as f:
            return calibration(group, [r for r in csv.DictReader(f) if r["bench"] == b])
    supplement = stage == "resolution"
    if supplement and group not in RESOLUTION_GROUPS:
        raise ValueError("Only the two Inkling groups have near-zero controls.")
    tag = "expanded" if supplement else "primary"
    with (REPORT / "response.csv").open() as f:
        response = [r for r in csv.DictReader(f) if r["group"] == group and r["regime"] == tag]
    if supplement:
        with (REPORT / "resolution" / "routes.csv").open() as f:
            routes = [r for r in csv.DictReader(f) if r["group"] == group and r["side"] == "old"]
        with (REPORT / "resolution" / "matched.csv").open() as f:
            measured = [r for r in csv.DictReader(f) if r["group"] == group]
        if {int(r["i"]) for r in measured} != {int(r["i"]) for r in routes if int(r["triggered"])}:
            raise ValueError("Selected routing switches do not match the list of follow-ups.")
        data = {i: {} for i in sorted({int(r["i"]) for r in routes})}
        for i, values in data.items():
            checks = [r for r in routes if int(r["i"]) == i]
            if len(checks) != 6:
                raise ValueError("Missing routing measurements.")
            for row in checks:
                level = {2.0**-20: "2m20", 2.0**-10: "2m10", 1 / 32: "2m5"}[float(row["alpha"])]
                for k in ("kl", "fixed_kl", "fraction_expert_sets", "fraction_qv"):
                    values["route_" + row["arm"] + "/" + level + "_" + k] = float(row[k])
            if len(values) != 24:
                raise ValueError("Invalid route panel.")
            if not int(checks[0]["triggered"]):
                continue
            values.update(measures([r for r in response if int(r["i"]) == i]))
            values.update(selected_routes([r for r in measured if int(r["i"]) == i]))
    else:
        data = dict(enumerate(json.loads((REPORT / "metrics.json").read_bytes())[group], 1))
        if len(data) != (7 if b == "trace" else 9):
            raise ValueError("Missing switches in validated results.")
        with (REPORT / "gradient.csv").open() as f:
            gradients = [r for r in csv.DictReader(f) if r["group"] == group and r["projection"] == "both"]
        for i, values in data.items():
            for k, v in measures([r for r in response if int(r["i"]) == i]).items():
                if k in values and not isclose(values[k], v, abs_tol=1.0e-11):
                    raise ValueError("Different online measurement.")
                values.setdefault(k, v)
            for row in gradients:
                if int(row["i"]) == i:
                    for k in ("outside", "slope_ratio"):
                        values["gradient/" + row["arm"] + "_" + k] = float(row[k])
    if not data or any(not values or not all(map(isfinite, values.values())) for values in data.values()):
        raise ValueError("Nonfinite or missing diagnostic.")
    return [online.Point(stage, i, values) for i, values in data.items()]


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
    cli.add_argument("stage", choices=("calibration", "results", "resolution"))
    cli.add_argument("--group", choices=prior.design.GROUPS)
    args = cli.parse_args()
    receipts = {}
    groups = RESOLUTION_GROUPS if args.stage == "resolution" else prior.design.GROUPS
    for group in [args.group] if args.group else groups:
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
