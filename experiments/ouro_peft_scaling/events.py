"""Check training and generation logs against checkpoint and scoring receipts."""

from collections import Counter
import json

from experiments.ouro_crg_full_sft.common import read
from .audit import ACTIVE
from .prefix import FACTORS, check_initial, is_initial
from .protocol import ARMS, BOUNDARY, CONFIG, DEPTH, MIX, TASKS, jobs, marks, require


def log_rows(path):
    lines = path.read_text(encoding="utf-8").splitlines()
    events = []
    failed = None
    for line in lines:
        require("reduced_evaluation_batch" not in line, "Unexpected decoding batch change")
        if line.startswith("Traceback ("):
            require(path.stem in ARMS and events and events[-1]["event"] == "calibrate" and failed is None,
                    f"Unexpected failure in {path}")
            failed = []
        elif line.startswith("{"):
            event = json.loads(line)
            if failed is not None:
                require(event["event"] == "loading" and
                        any("in _principal_rows" in s for s in failed) and
                        failed[-1].startswith("torch._C._LinAlgError: linalg.eigh: (Batch element "),
                        "Unknown training exception")
                trigger = events[-1]
                events.append(dict(event="failed_eigh", arm=trigger["arm"], step=trigger["step"],
                                   message=failed[-1].split(": ", 1)[1]))
                failed = None
            events.append(event)
        elif failed is not None and line:
            failed.append(line)
    require(failed is None, f"Unrecovered traceback in {path}")
    return events


def timeline(events, arm, continuation=None):
    """An invocation after a completed run only verifies existing snapshots."""
    trace, starts, discarded = [], [], []
    split = len(events) if continuation is not None else 0
    if continuation is not None:
        require(arm == MIX and events and continuation and events[-1]["event"] == "complete"
                and (events[-1]["steps"], events[-1]["sha256"]) == (BOUNDARY, FACTORS)
                and continuation[0]["event"] == "loading" and continuation[0]["start"] == BOUNDARY
                and all(e["start"] >= BOUNDARY for e in continuation if e["event"] == "loading"),
                "Mixed continuation does not follow the verified checkpoint")
    for i, e in enumerate(events + (continuation or [])):
        require(e["arm"] == arm, "Mixed training logs")
        if i == split-1:
            require(trace and trace[-1]["event"] == "snapshot" and trace[-1]["step"] == BOUNDARY,
                    "Missing Mixed continuation boundary")
            continue
        if e["event"] == "already_complete":
            require(trace and trace[-1]["event"] == "complete", "Unverified previous run")
            continue
        if e["event"] == "loading":
            g = e["start"]
            target = BOUNDARY if i < split else marks(arm)[-1]
            require(e["total"] == target and (g == 0 or
                    any(r["event"] == "snapshot" and r["step"] == g for r in trace)), "Resume gap")
            discarded.extend(r for r in trace if r.get("step", 0) > g)
            trace = [r for r in trace if r.get("step", 0) <= g]
            starts = [s for s in starts if s <= g] + [g+1]
            continue
        require(starts and (not trace or trace[-1]["event"] != "complete"), "Invalid training trace")
        trace.append(e)
    require(starts and starts[0] == 1 and trace[-1]["event"] == "complete", "Incomplete trace")
    return trace, starts, discarded


def check_training(root, arm, events, continuation=None):
    trace, starts, discarded = timeline(events, arm, continuation)
    receipts = {g: read(root/"train"/arm/f"{g:04}.json") for g in marks(arm)}
    updates = {u["step"]: u for r in receipts.values() for u in r["updates"]}
    active, calibration, saved, steps = [], [], [], []
    width = marks(arm)[0]
    exposures = [0]
    for g in range(1, len(updates)+1):
        exposures.append(exposures[-1]+updates[g]["examples"])

    def same_update(e):
        g = e["step"]
        return (all(updates[g][k] == e[k] for k in ("ce", "grad_norm", "penalty")) and
                e["stage"] == (1 if arm == MIX else 1+(g-1)//width) and
                e["examples"] == exposures[g])

    svd = []
    for e in trace:
        name = e["event"]
        if name == "complete":
            require((e["steps"], e["sha256"]) == (marks(arm)[-1], receipts[marks(arm)[-1]]["sha256"]),
                    "Wrong completion digest")
            continue
        g = e["step"]
        if name == "snapshot":
            r = receipts[g]
            require((e["examples"], e["branches"], e["seconds"]) ==
                    (r["examples"], len(r["branches"]), round(r["seconds"], 2)), "Snapshot log")
            saved.append(g)
        elif name == "calibrate":
            r = receipts[g]["calibration"]
            require(e["task"] == r["task"] and e["count"] == len(r["indices"]), "Calibration log")
            calibration.append(g)
        elif name == "svd_recovery":
            require(e["stage"]*width == g, "Incorrect SVD event")
            svd.append((g, {k: v for k, v in e.items() if k not in
                            {"arm", "stage", "event", "time", "step"}}))
        elif name == "active":
            stage = e["stage"]
            require(e["params"] == ACTIVE and g == 1+(stage-1)*width and
                    e["initialization"] == receipts[stage*width]["initialization"], "Initialization log")
            active.append(stage)
        elif name == "update":
            require(same_update(e), f"Update log {arm} {g}")
            steps.append(g)
        else:
            raise ValueError(f"Unknown training event {name}")
    require(tuple(saved) == marks(arm) and tuple(calibration) == (() if arm == MIX else marks(arm))
            and active == ([1] if arm == MIX else list(range(1, len(TASKS)+1)))
            and steps == sorted(set(starts).union(range(25, marks(arm)[-1]+1, 25))), "Missing events")
    require(svd == [(g, m) for g, r in receipts.items() if r["calibration"]
                    for m in r["calibration"].get("numerics", {}).get("retries", [])],
            "Unreported eigensolver recovery")
    # Restarts roll back unfinished updates. Check any logged diagnostics on
    # that discarded suffix against the committed steps at the same indices.
    recomputed = []
    for e in discarded:
        if e["event"] == "update":
            require(same_update(e), "Non-reproducible update after restart")
        elif e["event"] == "active":
            require(e["initialization"] == receipts[e["stage"]*width]["initialization"],
                    "Non-reproducible initialization after restart")
        elif e["event"] == "calibrate":
            cal = receipts[e["step"]]["calibration"]
            require(e["task"] == cal["task"] and e["count"] == len(cal["indices"]),
                    "Calibration changed on resume")
            # Reaching calibration certifies completion of all updates for that
            # stage, even when the sparse progress log ends before its last step.
            block = receipts[e["step"]]["updates"]
            recomputed.append(dict(task=e["task"], end=e["step"], steps=len(block),
                                   examples=sum(u["examples"] for u in block),
                                   target_tokens=sum(u["tokens"] for u in block)))
        elif e["event"] == "failed_eigh":
            cal = receipts[e["step"]]["calibration"]
            require(any(m["error"] == e["message"] for m in cal["numerics"]["retries"]),
                    "Missing evidence for the recovered eigensolver failure")
        else:
            raise ValueError(f"Unsupported discarded event {e['event']}")
    return dict(events=len(trace), starts=starts, checked_updates=len(steps),
                discarded_events=len(discarded), svd_recoveries=len(svd),
                recomputed_stages=recomputed,
                repeated_update_checks=sum(e["event"] == "update" for e in discarded))


def replay_progress(e, pending, previous):
    # run.generate_batched emits a progress line after each minute of a long task.
    rows, seconds = previous
    require(pending and pending[0] == "replay" and e["task"] == pending[3] and
            e["depth"] == DEPTH and rows < e["rows"] < e["total"] == 256 and
            e["rows"] % CONFIG["eval_batch"] == 0 and e["seconds"] >= seconds + 59.9,
            "Invalid generation progress")
    return e["rows"], e["seconds"]


def check_logs(root, folder):
    training, seen, begun = {}, Counter(), Counter()
    progress_events = 0
    interrupted = []
    logs = sorted(folder.glob("*.log"))
    continuation = None
    if is_initial(read(root/"train"/MIX/"manifest.json")):
        check_initial(root, folder)
        continuation = log_rows(folder/"continued.log")
    expected = {(kind, a, b, t): g for kind in ("dev", "replay") for a, b, g in jobs() for t in TASKS}
    for path in logs:
        if path.name == "continued.log" and continuation is not None:
            continue
        events = log_rows(path)
        if path.stem in ARMS:
            training[path.stem] = check_training(root, path.stem, events,
                                                 continuation if path.stem == MIX else None)
            continue
        require(events, "Empty worker log")
        if events[-1]["event"] == "worker_complete":
            events = events[:-1]
        else:
            interrupted.append(path.name)
        pending = None
        progress = (0, 0.)
        for e in events:
            if e["event"] == "generating":
                progress = replay_progress(e, pending, progress)
                progress_events += 1
                continue
            key = e["kind"], e["arm"], e["examples"], e["task"]
            g = expected[key]
            point = read(root/e["kind"]/e["arm"]/f"{g:04}"/(e["task"]+".json"))
            if e["event"] == "decoding":
                require(all(e[k] == v for k, v in point["source"].items()), "Wrong decoding source")
                require(pending is None, "Abandoned generation inside worker")
                pending = key
                progress = (0, 0.)
                begun[key] += 1
            else:
                require(pending == key and e["event"] == "scored" and e["correct"] == point["metrics"].get("correct")
                        and e["seconds"] == round(point["seconds"], 2) and progress[1] <= e["seconds"] + .06 and
                        e["peak_mib"] == point["peak_bytes"]//2**20, "Wrong reported evaluation")
                seen[key] += 1
                pending = None
        if pending:
            require(path.name in interrupted, "Unfinished decode in completed worker")
            begun[pending] -= 1
    require(set(training) == set(ARMS) and seen == begun == Counter(expected.keys()), "Incomplete logs")
    return dict(files=len(logs), train=training, decoded_and_replayed_cells=len(seen),
                replay_progress_events=progress_events, interrupted_workers=interrupted)
