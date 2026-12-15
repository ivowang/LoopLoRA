"""Deterministic, weight-free TRACE archives and independent replay of every evaluation."""

import argparse
from contextlib import contextmanager
from functools import cache
import math
from pathlib import Path
import tempfile
import zipfile

from looplora.scoring import TRACE_EXACT_MATCH_TASKS
from ..analysis import SEEDS
from ..audit import require
from ..common import atomic, digest, log, read, run_dir, sha, stage_file, write
from ..verify_pilot import gradient_check
from .trace_audit import verify_point
from .trace_data import DEPTHS, EXT, FORMAL_UPDATES, ORDER, STAGES, TEST_N, reference, rows, verify_data
from .trace_io import check_runtime, identity, read_examples
from . import trace_items
from .trace_layout import verify as verify_layout
from .trace_pilot import selection
from .trace_protocol import EVAL_FILES, checked_prefix, evaluation_spec

OUTPUT = EXT/"report/trace"
PILOT = EXT/"trace-preflight"


def check_peak(folder, expected):
    record = read(folder/"checks/peak.json")
    env = record["environment"]
    check_runtime(env, "trace_peak.py")
    gradient_check(record["audit"])
    require(identity(env) == expected and record["plan_sha256"] == sha(folder/"trace-inputs.json")
            and (record["depth"], record["task"], record["lr"], record["warmup"]) == (4, "ScienceQA", 5e-6, 2)
            and record["group"] == dict(seed=22, update=64, targets=[2751, 4105, 2856], padded=[3768, 5046, 3520])
            and record["audit"]["tokens"] == sum(record["group"]["targets"])
            and record["audit"]["padded"] == record["group"]["padded"]
            and record["restored_tensors"] == 267 and record["peak_bytes"] > 0,
            "Missing FP32 restore or high-target check")


@cache
def controls(data=None, preflight=PILOT):
    reference()
    if preflight == PILOT:
        index = PILOT/"sha256.json"
        actual = {str(p.relative_to(PILOT)): sha(p) for p in PILOT.rglob("*")
                  if p.is_file() and p != index and not p.name.startswith(".")}
        require(read(index) == actual, "Changed TRACE preflight archive")
    choice = read(preflight/"selection.json")
    require(choice == selection(preflight, data), "TRACE pilot disagrees with its selection")
    check_peak(preflight, choice["identity"])
    return choice


def score_invariants(task, point):
    exact = task.casefold() in TRACE_EXACT_MATCH_TASKS
    if exact:
        require(point["trimmed"] >= point["score"], "Whitespace removal cannot remove a correct match")
    else:
        require(point["trimmed"] == point["score"], "Changed a task outside the whitespace check")
    if exact or task in ("ScienceQA", "Py150"):
        unit = 100 if task == "Py150" else 1
        for field in ("score", "trimmed"):
            total = point[field]*point["count"]*unit
            require(math.isclose(total, round(total), rel_tol=0, abs_tol=1e-8), "Impossible score increments")


def members(seed, d):
    folder = run_dir(Path(), seed, d)
    yield Path("selection.json")
    yield Path("trace-inputs.json")
    yield folder/"config.json"
    for k in STAGES:
        if k:
            yield stage_file(folder, k)
        dest = folder/"eval"/f"{k:02d}"
        yield dest/"result.json"
        for task in ORDER:
            yield dest/f"{task}.json"
            yield dest/f"{task}.jsonl.gz"


def pack(root, seed, d, target):
    with atomic(target) as tmp, zipfile.ZipFile(tmp, "w") as archive:
        for path in members(seed, d):
            entry = zipfile.ZipInfo(path.as_posix(), date_time=(1980, 1, 1, 0, 0, 0))
            entry.external_attr = 0o100644 << 16
            entry.compress_type = zipfile.ZIP_STORED if path.suffix == ".gz" else zipfile.ZIP_DEFLATED
            archive.writestr(entry, (root/path).read_bytes())


@contextmanager
def unpack(path, seed, d):
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        with zipfile.ZipFile(path) as archive:
            names = list(members(seed, d))
            require(archive.namelist() == [p.as_posix() for p in names], "Wrong trajectory archive layout")
            for member in names:
                entry = archive.getinfo(member.as_posix())
                require(0 < entry.file_size <= 4*1024**2, f"Unexpected size at {member}")
                dest = root/member
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.write_bytes(archive.read(entry))
        yield root


@cache
def test_data(data):
    if data is not None:
        verify_data(data)
    return {task: rows(data, task, "test") if data is not None else None for task in ORDER}


def verify_run(root, seed, d, data=None, *, preflight=PILOT):
    choice = controls(data, preflight)
    require(sha(root/"selection.json") == sha(preflight/"selection.json"), "Different TRACE selection")
    inputs = read(root/"trace-inputs.json")["tasks"]
    training, hashes = checked_prefix(root, seed, d, complete=True)
    require(sum(r["updates"] for r in training) == FORMAL_UPDATES
            and sum(r["tokens"] for r in training) == 2199155
            and sum(r["example_exposures"] for r in training) == 35235, "Incomplete trajectory")
    folder = run_dir(root, seed, d)
    refs = test_data(data)
    scores, layouts, frozen, envs = {}, {}, {}, set()
    expected = verify_layout()
    labels = trace_items.load(data)
    hits = {t: {} for t in labels}
    science = {}

    def environment(info):
        key = digest(info)
        if key not in envs:
            check_runtime(info, *EVAL_FILES)
            require(identity(info) == choice["identity"], "Different inference implementation")
            envs.add(key)

    for k in STAGES:
        spec = evaluation_spec(root, seed, d, k, hashes[k])
        current = folder/"eval"/f"{k:02d}"
        result = read(current/"result.json")
        environment(result["environment"])
        require(result["spec"] == spec and set(result["scores"]) == set(result["proofs"]) == set(ORDER)
                and result["peak_bytes"] > 0, f"Incomplete stage {k}")
        scores[k] = {}
        n_batches = n_padded = 0
        for task in ORDER:
            path = current/f"{task}.json"
            record = read(path)
            environment(record["environment"])
            require(record["task"] == task and record["spec"] == spec
                    and sha(path) == result["proofs"][task] and record["metrics"] == result["scores"][task],
                    f"Inconsistent receipt at {path}")
            scores[k][task] = verify_point(task, current/f"{task}.jsonl.gz", record,
                                           inputs[task]["test"], refs[task])
            score_invariants(task, scores[k][task])
            if task in labels:
                examples = read_examples(current/f"{task}.jsonl.gz")
                hits[task][k] = trace_items.matches(task, examples, scores[k][task], labels[task])
                if task == "ScienceQA":
                    science[k] = trace_items.science_format(examples, labels[task], hits[task][k], refs[task])
            require(record["batches"] == expected[task], "Unexpected generation layout")
            layout = digest(record["batches"])
            require(layouts.setdefault(task, layout) == layout, "Different generation batches across stages")
            n_batches += len(record["batches"])
            n_padded += sum(width*n for width, n in record["batches"])
            if k == 0:
                frozen[task] = record["predictions_sha256"]
        require(sum(r["count"] for r in scores[k].values()) == TEST_N
                and sum(r["tokens"] for r in scores[k].values()) == 568962
                and (n_batches, n_padded) == (201, 3029405), "Unmatched TRACE evaluation budget")
    return scores, training, dict(layouts=layouts, frozen=frozen, hits=hits, science=science)


def replay(seed, d, data=None, dest=OUTPUT):
    folder = run_dir(dest, seed, d)
    path = folder/"records.zip"
    require(read(folder/"sha256.json") == {"records.zip": sha(path)}, "Changed TRACE archive")
    with unpack(path, seed, d) as root:
        result = verify_run(root, seed, d, data)
    log("verified_trace", seed=seed, depth=d, stages=len(STAGES), rescore=data is not None,
        cells=len(STAGES)*len(ORDER), answers=TEST_N*len(STAGES))
    return result


def publish(root, seed, d, dest=OUTPUT):
    folder = run_dir(dest, seed, d)
    folder.mkdir(parents=True, exist_ok=True)
    # Do the expensive rescoring from the portable archive itself before promoting the pair.
    with tempfile.TemporaryDirectory(dir=folder) as tmp:
        target = Path(tmp)/"records.zip"
        pack(root, seed, d, target)
        with unpack(target, seed, d) as local:
            result = verify_run(local, seed, d, root)
        write(Path(tmp)/"sha256.json", {"records.zip": sha(target)})
        target.replace(folder/"records.zip")
        (Path(tmp)/"sha256.json").replace(folder/"sha256.json")
    log("published_trace", seed=seed, depth=d, rescored=TEST_N*len(STAGES), archive=sha(folder/"records.zip"))
    return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=("publish", "verify", "local"),
                     help="local audits a fresh run and its own preflight without modifying the publication")
    cli.add_argument("--data", type=Path, help="Parent of trace/ for raw reference rescoring")
    cli.add_argument("--seeds", type=int, choices=SEEDS, nargs="+", default=SEEDS)
    cli.add_argument("--depths", type=int, choices=DEPTHS, nargs="+", default=DEPTHS)
    cli.add_argument("--dest", type=Path, default=OUTPUT)
    args = cli.parse_args()
    if args.action in ("publish", "local") and args.data is None:
        cli.error("--data must contain the complete run and trace/ inputs")
    for seed in args.seeds:
        for d in args.depths:
            if args.action == "publish":
                publish(args.data, seed, d, args.dest)
            elif args.action == "local":
                verify_run(args.data, seed, d, args.data, preflight=args.data)
                log("verified_local_trace", seed=seed, depth=d, answers=TEST_N*len(STAGES))
            else:
                replay(seed, d, args.data, args.dest)
