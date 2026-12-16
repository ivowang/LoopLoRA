"""Portable receipts and event checks. Only use local, regular files under the requested roots."""

from collections import Counter
import json
from pathlib import Path
from zipfile import ZipFile, ZipInfo, ZIP_DEFLATED, ZIP_STORED

from experiments.ouro_crg_full_sft.common import atomic, read
from .protocol import ARMS, TASKS, jobs, plans, require, stride


def write_zip(path, contents):
    with atomic(path) as tmp, ZipFile(tmp, "w") as z:
        for name, value in sorted(contents.items(), key=lambda kv: str(kv[0])):
            p = Path(name)
            require(not p.is_absolute() and ".." not in p.parts, "Relative archive path expected")
            info = ZipInfo(p.as_posix(), date_time=(1980, 1, 1, 0, 0, 0))
            info.external_attr = 0o100644 << 16
            kind = ZIP_STORED if p.suffix in (".gz", ".zip", ".png") else ZIP_DEFLATED
            data = value.read_bytes() if isinstance(value, Path) else value
            z.writestr(info, data, compress_type=kind, compresslevel=None if kind == ZIP_STORED else 6)


def unpack(path, root):
    with ZipFile(path) as z:
        seen = set()
        for info in z.infolist():
            p = Path(info.filename)
            require(not p.is_absolute() and ".." not in p.parts and p not in seen and not info.is_dir(),
                    "Invalid or duplicated archive member")
            target = root/p
            target.parent.mkdir(parents=True, exist_ok=True)
            with target.open("xb") as out:
                out.write(z.read(info))
            seen.add(p)
    return len(seen)


def training_trace(events, arm):
    """Discard only an abandoned suffix when a run resumes at a published grid point."""
    retained, attempts = [], []
    require(events and all(e["arm"] == arm for e in events), f"Log arm {arm}")
    for e in events:
        if e["event"] == "already_complete":
            require(retained and retained[-1]["event"] == "complete", f"Unproven completion {arm}")
            continue
        if e["event"] == "loading":
            g = e["start"]
            require((not retained or retained[-1]["event"] != "complete")
                    and (g == 0 or (g % stride(arm) == 0 and
                         any(r["event"] == "snapshot" and r["step"] == g for r in retained))),
                    f"Invalid resume anchor {arm} {g}")
            retained = [r for r in retained if r.get("step", 0) <= g]
            attempts = [i for i in attempts if i < g] + [g]
            continue
        require(attempts and (not retained or retained[-1]["event"] != "complete"),
                f"Training outside a run {arm}")
        retained.append(e)
    return retained, sorted({i+1 for i in attempts})


def event_summary(root, logs):
    def rows(path):
        return [json.loads(line) for line in path.read_text().splitlines() if line.startswith("{")]

    initial, draws, snapshots = {}, {}, {}
    training_count = 0
    for a, (plan, points) in plans().items():
        events, starts = training_trace(rows(logs/f"{a}.log"), a)
        branch = [e for e in events if e["event"] == "active"]
        req = range(1, 11) if a.startswith("o") else [1]
        require(starts and starts[0] == 1 and [e["stage"] for e in branch] == list(req),
                f"Initialization record {a}")
        require(all(e["params"] == 1572864 and e["step"] == (e["stage"]-1)*stride(a)+1 for e in branch),
                f"Activation timing {a}")
        initial[a] = branch[0]["initialization"]
        draws[a] = [e["initialization"] for e in branch]
        snapshots[a] = [e for e in events if e["event"] == "snapshot"]
        require([e["step"] for e in snapshots[a]] == list(points), f"Checkpoint events {a}")
        updates = {}
        for e in snapshots[a]:
            g = e["step"]
            rec = read(root/"train"/a/f"{g:04}.json")
            require(e["branches"] == len(rec["branches"]) and e["tasks"] == len(points[g])
                    and e["calibration"] == rec["calibration"], f"Snapshot event {a} {g}")
            for u in rec["updates"]:
                updates[u["step"]] = u
        samples = [e for e in events if e["event"] == "update"]
        expected_samples = sorted(set(starts).union(range(25, len(plan)+1, 25)))
        require([e["step"] for e in samples] == expected_samples, f"Missing log {a}")
        for event in samples:
            u = updates[event["step"]]
            require(all(event[k] == u[k] for k in ("task", "local", "ce", "grad_norm", "penalty")),
                    f"Log vs update {a}")
        training_count += len(samples)
        done = events[-1]
        require(done["event"] == "complete" and done["steps"] == len(plan)
                and done["sha256"] == read(root/"train"/a/f"{len(plan):04}.json")["sha256"],
                f"End of training {a}")
    require(set(initial) == set(ARMS) and len(set(initial.values())) == 1 and draws["o1"] == draws["o3"],
            "Stage seeds")
    expected = Counter((a, g, t) for a, g, names in jobs() for t in names)
    counts = Counter()
    decoded, scored, replayed = Counter(), Counter(), Counter()
    for path in sorted(logs.glob("*.log")):
        for event in rows(path):
            key = event.get("event")
            counts[key] += 1
            bucket = {"decoding": decoded, "scored": scored, "replayed": replayed}.get(key)
            if bucket is not None:
                bucket[event["arm"], event["step"], event["task"]] += 1
    require(scored == expected and not (expected-decoded), "Missing or duplicated scoring")
    require(replayed == Counter((a, 10*stride(a), t) for a in ARMS for t in TASKS),
            "Endpoint replays")
    require(not counts["reduced_evaluation_batch"], "Replay reduced the batch size")
    return dict(logs=len(list(logs.glob("*.log"))), training_samples=training_count,
                initial_sha256=initial["s1"], branch_initializations=draws["o1"],
                started=sum(decoded.values()), scored=sum(scored.values()), replayed=sum(replayed.values()),
                extra_starts=[list(k)+[v] for k, v in sorted((decoded-expected).items())],
                counts=dict(counts))
