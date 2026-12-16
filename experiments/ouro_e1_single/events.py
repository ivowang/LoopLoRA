"""Reconcile regular process logs with immutable update and evaluation receipts."""

from collections import Counter
import json
from pathlib import Path
from zipfile import ZipFile, ZipInfo, ZIP_DEFLATED

from experiments.ouro_crg_full_sft.common import atomic, read, sha
from .protocol import ARMS, END, TASKS, jobs, load_plan, require


def write_logs(logs, dest):
    paths = sorted(p for p in logs.glob("*.log") if p.stat().st_size)
    with atomic(dest) as tmp, ZipFile(tmp, "w") as z:
        for path in paths:
            require(path.is_file() and not path.is_symlink(), "Unexpected log")
            item = ZipInfo(path.name)
            item.external_attr = 0o100644 << 16
            z.writestr(item, path.read_bytes(), ZIP_DEFLATED)


def event_check(base, path):
    with ZipFile(path) as z:
        names = z.namelist()
        require(len(names) == len(set(names)) and all(Path(n).name == n and n.endswith(".log")
                                                      for n in names), "Log archive entries")
        logs = {n: [json.loads(v) for v in z.read(n).decode().splitlines() if v.startswith("{")]
                for n in names}
    _, points = load_plan()
    samples = 0
    for arm in ARMS:
        rows = logs[f"{arm}.log"]
        meta = read(base/"train"/arm/"config.json")
        require(rows[0]["event"] == "train_begin" and rows[0]["arm"] == arm
                and rows[0]["start"] == 0 and rows[0]["gpu"] == meta["environment"]["gpu_uuid"]
                and rows[0]["version"] == meta["version"], f"Initial state {arm}")
        require(sum(r["event"] == "train_begin" for r in rows) == 1,
                "Review restarts separately before combining logs")
        records = {g: read(base/"train"/arm/f"{g:04}.json") for g in points[arm] if g}
        published = [e for e in rows if e["event"] == "published"]
        require([e["step"] for e in published] == list(records), f"Publication log {arm}")
        for e in published:
            r = records[e["step"]]
            require(e["arm"] == arm and e["sha256"] == r["model_sha256"]
                    and e["count"] == len(r["tasks"]), f"Model log {arm}")
        updates = {u["step"]: u for r in records.values() for u in r["updates"]}
        sample = [e for e in rows if e["event"] == "update"]
        require([e["step"] for e in sample] == [1, *range(25, END+1, 25)], f"Update log {arm}")
        for e in sample:
            u = updates[e["step"]]
            require(e["arm"] == arm and all(e[k] == u[k] for k in ("task", "local", "loss"))
                    and e["norm"] == u["grad_norm"], f"Update mismatch {arm}")
        samples += len(sample)
        require([e["step"] for e in rows if e["event"] == "resume_saved"] == [END//2, END],
                f"Missing optimizer snapshot {arm}")
        require(rows[-1]["event"] == "training_complete" and rows[-1]["arm"] == arm
                and rows[-1]["step"] == END and rows[-1]["sha256"] == records[END]["model_sha256"],
                f"Final snapshot {arm}")
    counts, scored, started, done, replay = Counter(), Counter(), Counter(), Counter(), Counter()
    for rows in logs.values():
        worker = None
        active = None
        for e in rows:
            k = e["event"]
            counts[k] += 1
            if k == "worker":
                worker = (e["gpu"], e["version"])
                active = None
                continue
            if k not in {"scored", "scored_snapshot", "score_begin", "reference"}:
                continue
            a, g = e["arm"], e["step"]
            if k == "score_begin":
                active = (a, g)
            if k != "reference":
                require(worker and active == (a, g), "Unattributed evaluation")
            if k == "scored":
                t = e["task"]
                scored[a, g, t] += 1
                entry = read(base/"dev"/a/f"{g:04}"/f"{t}.json")
                require(e["correct"] == entry["metrics"]["correct"] and
                        worker == (entry["gpu"], entry["source"]["evaluator"]), "Score event")
            elif k == "reference":
                t = e["task"]
                replay[a, g, t] += 1
                proof = read(base/"reference"/a/"done.json")["tasks"][t]
                require(all(e[key] == val for key, val in proof.items()), "Reference event")
            elif k == "scored_snapshot":
                note = read(base/"dev"/a/f"{g:04}"/"done.json")
                require(worker == (note["environment"]["gpu_uuid"], note["source"]["evaluator"]),
                        "Final evaluator identity")
                done[a, g, e["tasks"]] += 1
                active = None
            else:
                started[a, g, e["count"]] += 1
    models = Counter((a, g, len(ts)) for a, g, ts in jobs(points))
    require(done == models and not (models-started), "Evaluation event counts")
    require(scored == Counter((a, g, t) for a, g, ts in jobs(points) for t in ts),
            "Missing or duplicated scores")
    require(replay == Counter((a, END, t) for a in ARMS for t in TASKS)
            and not counts["reduced_evaluation_batch"], "Reference event counts")
    return dict(sha256=sha(path), files=len(logs), sampled_steps=samples, counts=dict(counts),
                extra_starts=[list(k)+[n] for k, n in sorted((started-models).items())])
