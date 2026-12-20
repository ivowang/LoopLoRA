"""Upload only verified numerical summaries and check every value by remote readback."""

from argparse import ArgumentParser
import csv
import fcntl
from hashlib import sha256
from importlib import import_module
import json
import math
from urllib.parse import urlparse

from experiments import swanlab_tracking as online
from . import schema as design

ROOT = design.EXPORT.parent
EFFECTS = dict(L="drift", G="gain", old_score_change="old_change_pp", new_score_difference="new_vs_raw_pp")
CROSS = dict(S="diagonal", X="cross", J="tied", rho="ratio", together="terminal", signed="sign_average")


def point(i, rows, calls):
    expected = {*design.HEAD, *(label+".r" for label in design.DIRECTIONS)}
    selected = [x for x in rows if int(x["i"]) == i and x["scheme"] == "adjacent" and x["label"] in expected]
    raw = [x for x in calls if int(x["i"]) == i and x["label"] == "raw"]
    if (len(selected) != len(expected) or {x["label"] for x in selected} != expected
            or len(raw) != len(design.ARMS) or {x["arm"] for x in raw} != set(design.ARMS)):
        raise ValueError("Incomplete stage table.")
    values = {}
    for source, fields, label in [(selected, EFFECTS, "label"), (raw, CROSS, "arm")]:
        for row in source:
            for key, prefix in fields.items():
                if key == "rho" and row[key] in ("", None):
                    continue
                value = float(row[key])
                if not math.isfinite(value):
                    raise ValueError("Invalid online value.")
                values[f"{prefix}/{row[label]}"] = value
    return online.Point("frozen", i+1, values)


def transfer_values(i, rows):
    selected = [x for x in rows if int(x["i"]) == i]
    keys = {(arm, mode) for arm in design.ARMS for mode in ("natural","global","layer")}
    if len(selected) != len(keys) or {(x["arm"], x["mode"]) for x in selected} != keys:
        raise ValueError("Incomplete transfer cell.")
    values = {f'{x["mode"]}_{prefix}/{x["arm"]}': float(x[k]) for x in selected
              for k, prefix in (("L","drift"), ("G","gain"))}
    if not all(math.isfinite(x) for x in values.values()):
        raise ValueError("Nonfinite transfer metric.")
    return values


def transfer_scores(i, rows, checks):
    subset = [x for x in rows if int(x["i"]) == i]
    keys = {(arm, mode) for arm in design.ARMS for mode in ("natural", "global", "layer")}
    if len(subset) != len(keys) or {(x["arm"], x["mode"]) for x in subset} != keys:
        raise ValueError("Missing transfer comparisons.")
    values = {f'{x["mode"]}_{k}_pp/{x["arm"]}': float(x[k]) for x in subset for k in ("old", "new", "loss")}
    if not all(-100 <= x <= 100 for x in values.values()):
        raise ValueError("Invalid score change.")
    for mode in ("within", "between"):
        anchors = [z for z in checks if int(z["i"]) == i and z["mode"] == mode]
        labels = {(k, s) for k in ("zero", design.BASE + ".natural") for s in ("old", "new")}
        if len(anchors) != 4 or {(z["label"], z["side"]) for z in anchors} != labels:
            raise ValueError("Incomplete transfer checks.")
        values["transfer_checks/" + mode] = sum(int(z["changed"]) for z in anchors)
    return values


def alignment_values(i, rows):
    targets = {("joint", k) for k in design.DIRECTIONS if k != "joint"} | {("tied", "diag")}
    selected = [
        z for z in rows if int(z["i"]) == i and z["subset"] == "all"
        and (z["source"], z["target"]) in targets
    ]
    if len(selected) != len(targets) or {(z["source"], z["target"]) for z in selected} != targets:
        raise ValueError("Different alignment comparisons.")
    values = {f'{z["source"]}_coverage/{z["target"]}': float(z["weighted"]) for z in selected}
    for x in ("joint", "tied"):
        shares = {float(z["top_share"]) for z in selected if z["source"] == x}
        if len(shares) != 1:
            raise ValueError("Different reference trace shares.")
        values[f"top_share/{x}"] = shares.pop()
    if not all(0 <= v <= 1 + 1.e-9 for v in values.values()):
        raise ValueError("Invalid alignment proportion.")
    return values


def ordering_values(i, rows):
    visible = [x for x in rows if int(x["i"]) == i and x["pool"] == "all" and x["mode"] == "layer"
               and x["metric"] in ("L", "loss")]
    keys = {(k, label) for k in ("L", "loss") for label in design.DIRECTIONS}
    if len(visible) != len(keys) or {(x["metric"], x["label"]) for x in visible} != keys:
        raise ValueError("Incomplete matched transfer rankings.")
    values = {f'rank_{x["metric"]}/{x["label"]}': float(x["rate"]) for x in visible}
    if not all(0 <= v <= 1 for v in values.values()):
        raise ValueError("Invalid agreement rate.")
    return values


def grid_values(i, rows):
    wanted={(d,v) for d in design.HEAD for v in (.25,.5,.75)}
    selected=[x for x in rows if int(x["i"])==i and (x["label"],float(x["alpha"])) in wanted]
    if len(selected)!=len(wanted) or {(x["label"],float(x["alpha"])) for x in selected}!=wanted:
        raise ValueError("Incomplete greedy dose grid.")
    values = {f'score_{int(100*float(x["alpha"]))}_{field}/{x["label"]}':float(x[field])
              for x in selected for field in ("old","new")}
    if not all(math.isfinite(v) for v in values.values()):
        raise ValueError("Nonfinite greedy scores.")
    return values


def precision_values(i, rows, depth):
    modes = ("full", "subset", "rounded", "delta") + (("fixed",) if depth == 3 else ())
    wanted = {(arm, mode) for arm in design.ARMS for mode in modes}
    selected = [row for row in rows if int(row["i"]) == i]
    if (depth not in (3, 4) or len(wanted) != len(selected)
            or {(row["arm"], row["mode"]) for row in selected} != wanted
            or any(int(row["n"]) != 4 for row in selected if row["mode"] != "full")):
        raise ValueError("Incomplete finite-step precision comparison.")
    values = {f'gap_{row["mode"]}/{row["arm"]}': float(row["difference"]) for row in selected}
    values.update({f'local_subset/{row["arm"]}': float(row["local"])
                   for row in selected if row["mode"] == "subset"})
    if not all(math.isfinite(v) for v in values.values()):
        raise ValueError("Nonfinite CPU comparison.")
    return values


def stability_values(i, repeats, replay=None):
    anchors = [z for z in repeats if z["i"] == i]
    keys = {(k, v) for k in ("zero", "raw") for v in ("old", "new")}
    if len(anchors) != 4 or {(z["name"], z["side"]) for z in anchors} != keys:
        raise ValueError("Incomplete grid anchor checks.")
    values = {f"grid_repeat/{key}": sum(int(z[key]) for z in anchors) for key in ("text", "finish", "changed")}
    if replay is None:
        return values
    proof, points, changes = replay
    switch = proof["switches"][i - 1]
    selected = [x for x in points if int(x["i"]) == i and x["label"] in design.HEAD and float(x["alpha"]) == 1]
    rows = [[r for r in changes if int(r["i"]) == i and r["kind"] == kind]
            for kind in ("generation", "score_grid", "repeat")]
    if (len(selected) != len(design.HEAD) or {x["label"] for x in selected} != set(design.HEAD)
            or list(map(len, rows)) != [84, 246, 4] or switch["i"] != i):
        raise ValueError("Partial replay.")
    members = set(design.HEAD) | {f"{d}.r{j}" for d in design.DIRECTIONS for j in range(1, 5)}
    groups = (members | {"zero"}, {f"{k}@{p}" for k in members for p in (25, 50, 75)}, {"raw", "zero"})
    for family, labels in zip(rows, groups, strict=True):
        if {(r["label"], r["side"]) for r in family} != {(k, s) for k in labels for s in ("old", "new")}:
            raise ValueError("Different weights or missing paired side in replay.")
    within, between = rows[2], rows[0] + rows[1]
    values.update({f'replay_{key}/{r["label"]}': float(r[key]) for key in ("old", "new") for r in selected})
    values["replay/weights"] = int(switch["weights"])
    values["replay/within_changed"] = sum(int(r["changed"]) for r in within)
    values["replay/between_changed"] = sum(int(r["changed"]) for r in between)
    values["replay/shift_max_pp"] = max(abs(float(r["shift"])) for r in between)
    if not all(math.isfinite(v) for v in values.values()):
        raise ValueError("Invalid replay metrics.")
    return values


def records(name):
    directory = design.HERE / "report" / name
    proof = json.loads((directory / "verification.json").read_bytes())
    if (proof["audit"] != json.loads((ROOT / "verified" / name / "receipt.json").read_bytes())
            or proof["packet"] != json.loads((design.EXPORT / name / "study.json").read_bytes())["cells"]):
        raise ValueError("Different production archive.")
    with (directory / "effects.csv").open() as f, (directory / "call_effects.csv").open() as g:
        rows, calls = list(csv.DictReader(f)), list(csv.DictReader(g))
    transfer = json.loads((directory / "transfer_verification.json").read_bytes())
    if (transfer["source"] != proof["audit"]["manifest"] or
            transfer["packet"] != (design.EXPORT / name / "transfer.sha256").read_text().strip()):
        raise ValueError("Mismatched transfer archive.")
    with (directory / "transfer_switches.csv").open() as f:
        extra = list(csv.DictReader(f))
    behavior = directory.parent / "transfer-scores" / name
    certificate = json.loads((behavior / "verification.json").read_bytes())
    if (certificate["source"] != proof["audit"]["manifest"] or certificate["transfer"] != transfer["manifest"]
            or certificate["packet"] != (design.EXPORT / name / "transfer_scores.sha256").read_text().strip()):
        raise ValueError("Unverified transfer scores.")
    for key in ("switches", "checks"):
        if sha256((behavior / f"{key}.csv").read_bytes()).hexdigest() != certificate["sha256"][key]:
            raise ValueError("Inconsistent transfer table.")
    with (behavior / "switches.csv").open() as f, (behavior / "checks.csv").open() as g:
        moved, checks = list(csv.DictReader(f)), list(csv.DictReader(g))
    score = json.loads((directory / "score_verification.json").read_bytes())
    if (score["source"] != proof["audit"]["manifest"] or
            score["packet"] != (design.EXPORT / name / "score_grid.sha256").read_text().strip()):
        raise ValueError("Mismatched score grid.")
    with (directory / "score_points.csv").open() as f:
        grid = list(csv.DictReader(f))
    cpu = directory.parent / "precision" / name
    precision = json.loads((cpu / "verification.json").read_bytes())
    if (precision["source"] != proof["audit"]["manifest"] or
            precision["packet"] != (design.EXPORT / name / "precision.sha256").read_text().strip()):
        raise ValueError("Mismatched precision check.")
    with (cpu / "switches.csv").open() as f:
        paths = list(csv.DictReader(f))
    overlap = directory.parent / "alignment" / name
    log = json.loads((overlap / "verification.json").read_bytes())
    if (log["source"] != proof["audit"]["manifest"]
            or log["packet"] != (design.EXPORT / name / "alignment.sha256").read_text().strip()
            or log["sha256"] != sha256((overlap / "switches.csv").read_bytes()).hexdigest()):
        raise ValueError("Mismatched alignment observations.")
    with (overlap / "switches.csv").open() as f:
        alignment = list(csv.DictReader(f))
    ranks = directory.parent / "ordering" / name
    evidence = json.loads((ranks / "verification.json").read_bytes())
    if (evidence["group"] != name or evidence["transfer"] != transfer["packet"]
            or evidence["scores"] != certificate["packet"]
            or evidence["packet"] != (design.EXPORT / name / "ordering.sha256").read_text().strip()
            or evidence["sha256"]["switches"] != sha256((ranks / "switches.csv").read_bytes()).hexdigest()):
        raise ValueError("Inconsistent ranking data.")
    with (ranks / "switches.csv").open() as f:
        ordering = list(csv.DictReader(f))
    replay = None
    if name.startswith("ouro-"):
        again = directory.parent / "replication" / name
        rec = json.loads((again / "verification.json").read_bytes())
        if (rec["source"] != proof["audit"]["manifest"] or rec["grid"] != score["manifest"]
                or rec["packet"] != (design.EXPORT / name / "replication.sha256").read_text().strip()):
            raise ValueError("Mismatched generation replay.")
        for key in ("score_points", "changes"):
            if sha256((again / f"{key}.csv").read_bytes()).hexdigest() != rec["sha256"][key]:
                raise ValueError("Modified verification table.")
        with (again / "score_points.csv").open() as f, (again / "changes.csv").open() as g:
            replay = rec, list(csv.DictReader(f)), list(csv.DictReader(g))
    results = []
    for i in range(1, len(proof["audit"]["order"])):
        base = point(i, rows, calls)
        values = base.values | transfer_values(i, extra) | grid_values(i, grid)
        values.update(precision_values(i, paths, proof["audit"]["depth"]))
        values.update(stability_values(i, score["repeats"], replay))
        values.update(transfer_scores(i, moved, checks))
        values.update(alignment_values(i, alignment))
        values.update(ordering_values(i, ordering))
        results.append(online.Point(base.stream, base.step, values))
    return results


def digest(data):
    return sha256(json.dumps([vars(x) for x in data], sort_keys=True, allow_nan=False).encode()).hexdigest()


def send(name, folder, data):
    import swanlab

    path = folder / "swanlab.json"
    if path.is_file():
        rec = json.loads(path.read_bytes())
        if rec["digest"] != digest(data):
            raise ValueError("Results changed after upload.")
        return rec
    model, bench = name.split("-")
    depth = {"ouro": 4, "inkling": 3}[model]
    cfg = dict(model=model, order="order1" if bench == "trace" else "algorithmic",
               train_depth=depth, depths=list(range(2, depth+1)), calibration_cap=128,
               method="frozen-loop-interventions", seed=11, rank=8, eval_split="dev", panel_cap=128,
               eval_backend="vllm", auxiliary_depth_weight=0., probe_width=8)
    sdk = folder / "swanlab"
    sdk.mkdir(exist_ok=True)
    run = online.open_run(swanlab, ROOT, folder, cfg, sdk, "online")
    try:
        rec = dict(project=online.PROJECT, id=run.id, url=run.url, mode=run.mode, digest=digest(data))
        for value in data:
            run.log(value.values, step=value.step)
    except Exception as exc:
        run.finish(state="crashed", error=type(exc).__name__)
        raise
    else:
        run.finish(state="success")
        path.write_text(json.dumps(rec, sort_keys=True)+"\n")
        return rec


def check(folder, data):
    import swanlab

    rec = json.loads((folder / "swanlab.json").read_bytes())
    owner, project, kind, identifier = urlparse(rec["url"]).path.strip("/").split("/")
    if (rec["digest"] != digest(data) or (project, kind, identifier) != (online.PROJECT, "runs", rec["id"])):
        raise ValueError("Different experiment or local points.")
    run = swanlab.Api().run(f"{owner.lstrip('@')}/{project}/{identifier}")
    series = import_module("experiments.mixed-lora-seed11.tracking").check_series
    metrics, count = series(run, data)
    return rec | dict(state=run.state, metrics=metrics, points=count)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("send", "verify"))
    parser.add_argument("--group", choices=design.GROUPS)
    args = parser.parse_args()
    output = {}
    for name in [args.group] if args.group else design.GROUPS:
        m, b = name.split("-")
        directory = ROOT / m / f"{b}-interventions"
        directory.mkdir(exist_ok=True, parents=True)
        with (directory / "tracker.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            logs = records(name)
            record = send(name, directory, logs) if args.action == "send" else check(directory, logs)
            output[name] = record
            print(name, record["id"], len(logs), flush=True)
    if args.action == "verify" and not args.group:
        (design.HERE / "swanlab-runs.json").write_text(json.dumps(output, sort_keys=True, indent=2)+"\n")
