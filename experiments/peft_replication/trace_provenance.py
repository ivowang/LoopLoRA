"""Match native TRACE blocks to logs from staged model loads, including after restarts."""
import gzip
import json
from importlib import import_module

from experiments.ouro_crg_full_sft.common import digest, read, sha
from .protocol import check, root, settings

TAG = "inkling-trace"


def logged_batches(lines, arm, n, kind, identity, state):
    """An old load with no placement event cannot vouch for any scored batch."""
    active = verified = staged = False
    events = {}
    for line in lines:
        if not line.startswith("{"):
            continue
        r = json.loads(line)
        key = r.get("event")
        if key == "load_evaluation":
            active = (r["tag"], r["arm"], r["n"], r["kind"]) == (TAG, arm, n, kind)
            verified = staged = False
        elif active and key == "inkling_storage_verified":
            verified = (r["checked"], r["expanded"], r["state_sha256"]) == (693, 40, state)
            staged = False
        elif active and key == "staged_vocabulary":
            check(verified and (r["arm"], r["n"], r["kind"], r["identity"]) == (arm, n, kind, identity),
                  "Unknown TRACE generation context")
            staged = True
        elif active and staged and key == "generated":
            index = (r["task"], r["part"])
            check(index not in events, "Duplicate staged batch")
            events[index] = r
    return events


def receipt(arm, n, kind):
    from .trace_decode import verify_placement
    storage = import_module("experiments.trace-native-ce-seed11.inkling_storage")
    home = root()/"eval"/TAG/arm/str(n)/kind
    log = root()/"logs"/f"ink-decode-{TAG}-cl{n//1000:03d}.log"
    check(log.is_file(), f"Missing TRACE generation log {log}. Use the serial entry point.")
    identity = sha(home/"evidence"/"placement.json")
    events = logged_batches(log.read_text().splitlines(), arm, n, kind, identity, storage.STATE_SHA256)
    confirmed, hashes, models = [], [], set()
    for task in settings(TAG)[2]:
        meta = read(home/f"{task}.json")
        verify_placement(home, meta["source"])
        models.add(meta["source"]["model"])
        for j, key in enumerate(meta["blocks"]):
            path = home/"blocks"/task/f"{j:04}.json.gz"
            check(sha(path) == key, "TRACE block digest changed")
            block = json.loads(gzip.decompress(path.read_bytes()))
            source = block["input"]
            row = events.pop((task, j), None)
            expected = dict(task=task, part=j, width=source["width"], chunk=source["chunk"],
                            rows=len(block["ids"]), seconds=round(block["seconds"], 3),
                            peak_mib=round(block["peak"]/2**20))
            check(source["source"] == meta["source"] and row and
                  all(row[k] == v for k, v in expected.items()), f"Unverified staged block {arm}/{kind}/{task}/{j}")
            hashes.append(key)
            confirmed.append(row)
    check(len(models) == 1 and not events and len(confirmed) == 41 and
          sum(e["rows"] for e in confirmed) == 1683, "Incomplete TRACE placement ledger")
    return dict(arm=arm, examples=n, kind=kind, batches=len(confirmed), rows=sum(e["rows"] for e in confirmed),
                peak_mib=max(e["peak_mib"] for e in confirmed), model_sha256=models.pop(),
                placement_sha256=identity, blocks_sha256=digest(hashes), events_sha256=digest(confirmed))


def receipts(budgets):
    return [receipt(arm, n, kind) for n in budgets
            for arm in ("mixed", f"cl{n//1000:03d}") for kind in ("primary", "replay")]


def memory_check():
    """Compare the original resident batch and five pre-run probes to regenerated rows."""
    from .trace_decode import verify_placement
    base = root()/"diagnostics"/TAG
    home = root()/"eval"/TAG/"mixed"/"1000"/"primary"
    path = base/"resident-reference"/"blocks"/"C-STANCE"/"0000.json.gz"
    source = read(base/"trace-memory-probe.json")
    check(sha(path) == path.with_suffix(".sha256").read_text(), "Changed isolated batch")
    old = json.loads(gzip.decompress(path.read_bytes()))
    probes = source["probes"]
    check([(r["task"],r["part"]) for r in probes] ==
          [("C-STANCE",0), ("C-STANCE",1), ("FOMC",1), ("ScienceQA",1), ("Py150",0)], "Memory checks")
    for r in probes:
        task, part = r["task"], r["part"]
        p = home/"blocks"/task/f"{part:04}.json.gz"
        check(sha(p) == p.with_suffix(".sha256").read_text(), "Unverified generation")
        block = json.loads(gzip.decompress(p.read_bytes()))
        inp = block["input"]
        verify_placement(home, inp["source"])
        check(inp["source"]["model"] == source["model"] and inp["source"]["task"] == task and
              r["cap"] == inp["source"]["cap"] and r["width"] == inp["width"] and
              r["chunk"] == inp["chunk"] and r["n"] == len(block["ids"]) and
              digest(block["ids"]) == r["digest"], "Probe batch mismatch")
        if (task,part) == ("C-STANCE",0):
            check(block["ids"] == old["ids"] and inp == old["input"], "Changed reference response")
    return dict(tag=TAG, model=source["model"], resident_sha256=sha(path),
                resident_rows=len(old["ids"]), resident_peak_mib=round(old["peak"]/2**20),
                resident_tokens_sha256=digest(old["ids"]), placement_sha256=sha(home/"evidence"/"placement.json"),
                probes=probes)
