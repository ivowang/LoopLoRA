"""Compare every sealed scalar with full-resolution private SwanLab exports.

This reader never opens a logging session. Public receipts omit owner names,
private URLs, credentials, per-question text and all unsealed attempt streams.
"""
import argparse
from collections import defaultdict
import csv
import hashlib
import math
from pathlib import Path
import time
from urllib.parse import urlparse

from .tracking import ROOT, read, sd_stream, stream

ARMS = ("lag", "lag-lora", "lag-sd-lora", "lag-inflora", "protect-sd-lora")
CASES = tuple((m,b) for m in ("ouro","inkling") for b in ("trace","crg"))
SD = tuple(f"sd-diagnostic-{m}-{b}" for m,b in CASES)
TAGS = SD + tuple(f"{m}-{b}-{a}" for m,b in CASES for a in ARMS)
REPORT = Path(__file__).parent/"report"


def path_for(receipt, tag, signature):
    parsed = urlparse(receipt["url"])
    owner, project, kind, identifier = parsed.path.strip("/").split("/")
    rid = "looplora_" + hashlib.sha256(signature.encode()).hexdigest()[:20]
    if (parsed.scheme != "https" or parsed.hostname != "swanlab.cn"
            or (project, kind, identifier) != ("loora","runs",rid)
            or receipt["id"] != rid or receipt["name"] != tag or receipt["signature"] != signature
            or receipt["project"] != project or not owner.lstrip("@")):
        raise ValueError("Different run, project or training receipt.")
    return f"{owner.lstrip('@')}/{project}/{identifier}"


def exports(run, keys):
    """Request one full CSV at a time. Retry only wholly empty downloads."""
    for start in range(0,len(keys),16):
        chunk = keys[start:start+16]
        for attempt in range(4):
            batch = run.metrics(chunk, all=True, ignore_timestamp=True)["list"]
            if sorted(row["key"] for row in batch) != chunk:
                raise ValueError("Different online scalar keys.")
            if any(row["metrics"] for row in batch):
                yield from batch
                break
            if attempt < 3:
                time.sleep(.5*2**attempt)
        else:
            raise ValueError(f"Empty full-resolution export at key {chunk[0]}.")


def check_series(run, data):
    expected = defaultdict(list)
    for key, fields in data.items():
        step = int(key.rsplit("-",1)[-1])
        for name,value in fields.items():
            expected[name].append((step,value))
    if run.state != "FINISHED" or not expected:
        raise ValueError("Require a completed run and sealed local scalars.")
    keys = sorted(expected)
    # Uncapped CSV export. Sampling at 1,500 would miss intermediate updates.
    for row in exports(run,keys):
        name = row["key"]
        values = sorted(expected[name])
        if len({step for step,_ in values}) != len(values):
            raise ValueError(f"Duplicate local step for {name}.")
        if len(values) != len(row["metrics"]):
            raise ValueError(f"Unexpected series length for {name}: {len(row['metrics'])} vs {len(values)}.")
        for (step,val), received in zip(values, row["metrics"], strict=True):
            other = received["value"]
            if (step != received["step"] or not math.isfinite(val) or type(other) not in (float,int)
                    or not math.isfinite(other) or not math.isclose(val, other, rel_tol=2e-6, abs_tol=1e-7)):
                raise ValueError(f"Inconsistent SwanLab scalar {name} at step {step}.")
    return len(expected), sum(map(len,expected.values()))


def verify(api, tag):
    if tag in SD:
        model, bench = tag.split("-")[-2:]
        arm = "sd-intervention"
        config = read(ROOT/"sd-diagnostic"/model/bench/"complete.json")
        data = sd_stream(config["stages"])
        if len(data) != (7 if bench=="trace" else 9):
            raise ValueError("Incomplete SD interventions.")
    else:
        model, bench, arm = tag.split("-",2)
        folder = ROOT/model/bench/arm
        config = read(folder/"config.json")
        data, complete = stream(folder,config)
        training = read(folder/"training.json")
        expected = sum(v["updates"] for v in training["stages"].values())
        done = {f"train-{t}" for t in range(1,expected+1)}
        done.update(f"{p}-{i}" for p in ("stage","eval") for i in range(1,len(config["order"])+1))
        if not complete or config["signature"] != training["signature"] or done != set(data):
            raise ValueError("Missing committed updates, stages or end-to-end evaluation.")
    receipt = read(ROOT/"swanlab"/tag/"complete.json")
    if receipt["points"] < len(data):
        raise ValueError("Insufficient logged event count.")
    run = api.run(path_for(receipt,tag,config["signature"]))
    keys, n = check_series(run,data)
    return dict(model=model, benchmark=bench, arm=arm, project="loora", run_id=receipt["id"],
                state=run.state, sealed_events=len(data), metrics=keys, scalar_points=n)


def main():
    import swanlab
    parser = argparse.ArgumentParser(description=__doc__)
    selector = parser.add_mutually_exclusive_group()
    selector.add_argument("--run",choices=TAGS)
    selector.add_argument("--sd-only",action="store_true")
    args = parser.parse_args()
    tags = (args.run,) if args.run else SD if args.sd_only else TAGS
    api = swanlab.Api()
    rows = []
    for tag in tags:
        row = verify(api,tag)
        print(tag,row["state"],row["metrics"],"series",row["scalar_points"],"checked",flush=True)
        rows.append(row)
    if not args.run:
        file = REPORT/("sd-swanlab.csv" if args.sd_only else "swanlab.csv")
        with file.open("w", newline="",encoding="utf-8") as out:
            writer = csv.DictWriter(out,fieldnames=list(rows[0]),lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)


if __name__ == "__main__":
    main()
