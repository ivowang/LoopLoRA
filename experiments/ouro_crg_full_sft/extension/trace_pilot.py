"""Fit on short prefixes, select by immediate development scores and reproduce the selection."""

import argparse
from pathlib import Path
from statistics import mean
import time

from ..audit import require
from ..common import RATES, SEED, lock, log, pilot_dir, read, sha, stage_file, verify_model, write
from .trace_audit import verify_check, verify_point, verify_step_log
from .trace_data import DEPTHS, PILOT_TASKS, dev_rows, verify_data
from .trace_io import check_runtime, identity, metrics, runtime, write_examples

SCRIPTS = ("trace_pilot.py", "trace_audit.py")


def run(root, d, lr):
    from ..model import FullSFT
    from .trace_runtime import score_predictions, train_stage
    env = runtime(*SCRIPTS)
    require(identity(env) == verify_check(root, d), "Depth not checked in this environment")
    folder = pilot_dir(root, d, lr)
    with lock(folder/".lock"):
        if (folder/"pilot.json").exists():
            log("already_piloted", depth=d, lr=lr)
            return
        model = FullSFT(d)
        result = dict(depth=d, seed=SEED, lr=lr, environment=env, stable=True, stages=[],
                      schedule_sha256=sha(root/"trace-inputs.json"))
        for i, task in enumerate(PILOT_TASKS, 1):
            try:
                step = train_stage(model, root, SEED, i, lr, pilot=True)
                start = time.monotonic()
                refs = dev_rows(root, task)
                details, batches = score_predictions(model.backend, d, task, refs, pilot=True)
                val = metrics(task, details, refs)
            except (FloatingPointError, RuntimeError) as exc:
                if "nonfinite" not in str(exc).lower() and "non-finite" not in str(exc).lower():
                    raise
                result.update(stable=False, failure_stage=i, failure=str(exc))
                break
            step["dev"] = dict(metrics=val, predictions_sha256=write_examples(
                folder/f"dev-{task}.jsonl.gz", details), batches=batches, seconds=time.monotonic()-start)
            path = stage_file(folder, i)
            write(path, step)
            result["stages"].append(sha(path))
            log("trace_dev", depth=d, seed=SEED, stage=i, task=task, lr=lr, **val)
        write(folder/"pilot.json", result)
        log("trace_pilot_done", depth=d, lr=lr, stable=result["stable"])


def rank(candidates):
    available = [x for x in candidates if x["stable"]]
    require(available, "No stable pilot trajectory")
    return min(available, key=lambda x: (-x["score"], x["nll"], x["lr"]))["lr"]


def selection(root, data=None):
    evidence = read(root/"trace-inputs.json")
    schedule = sha(root/"trace-inputs.json")
    expected = verify_check(root, 1)
    require(all(verify_check(root, d) == expected for d in DEPTHS), "Different control environments")
    if data is not None:
        verify_data(data)
    refs = {t: dev_rows(data, t) if data is not None else None for t in PILOT_TASKS}
    candidates, groups = [], {}
    for lr in RATES:
        item = dict(lr=lr, stable=True, cells=[], proofs={})
        for d in DEPTHS:
            folder = pilot_dir(root, d, lr)
            path = folder/"pilot.json"
            info = read(path)
            check_runtime(info["environment"], *SCRIPTS)
            require(identity(info["environment"]) == expected and info["schedule_sha256"] == schedule
                    and (info["lr"], info["depth"], info["seed"]) == (lr, d, SEED),
                    "Wrong pilot identity")
            item["proofs"][str(d)] = sha(path)
            if not info["stable"]:
                require(any(s in info["failure"].lower() for s in ("nonfinite", "non-finite")),
                        "Only a numerical failure can exclude a rate")
                item["stable"] = False
                continue
            require(len(info["stages"]) == len(PILOT_TASKS), "Missing pilot stage")
            for i, task in enumerate(PILOT_TASKS, 1):
                path = stage_file(folder, i)
                require(sha(path) == info["stages"][i-1], "Changed pilot step log")
                stage = read(path)
                verify_step_log(stage, evidence, SEED, i, d, lr, pilot=True)
                val = verify_point(task, folder/f"dev-{task}.jsonl.gz", stage["dev"],
                                   evidence["tasks"][task]["dev"], refs[task], capacity=16384)
                layout = stage["dev"]["batches"]
                require(groups.setdefault(task, layout) == layout, "Unpaired pilot decode batches")
                item["cells"].append(dict(depth=d, task=task, **val))
        if item["stable"]:
            item.update(score=mean(x["score"] for x in item["cells"]),
                        nll=mean(x["nll"] for x in item["cells"]))
        candidates.append(item)
    return dict(lr=rank(candidates), seed=SEED, candidates=candidates, identity=expected,
                schedule_sha256=schedule, checks={str(d): sha(root/f"checks/d{d}.json") for d in DEPTHS})


def choose(root, *, verify=False, data=None):
    choice = selection(root, data)
    dest = root/"selection.json"
    if dest.exists() or verify:
        require(read(dest) == choice, "Changed TRACE learning-rate lock")
    else:
        write(dest, choice)
    log("trace_selection", verify=verify, rescore=data is not None, lr=choice["lr"],
        scores=[c.get("score") for c in choice["candidates"]], sha256=sha(dest))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("action", choices=("pilot", "select", "verify"))
    parser.add_argument("--depth", type=int, choices=DEPTHS)
    parser.add_argument("--rates", nargs="+", type=float, choices=RATES, default=RATES)
    parser.add_argument("--data", type=Path, help="Directory containing trace/ for rescoring an archived pilot")
    args = parser.parse_args()
    if args.action == "pilot":
        if not args.depth:
            parser.error("Pilot requires --depth")
        verify_data(args.root)
        verify_model()
        for rate in args.rates:
            run(args.root, args.depth, rate)
    elif args.action == "select":
        with lock(args.root/".select.lock"):
            choose(args.root, data=args.root)
    else:
        choose(args.root, verify=True, data=args.data)
