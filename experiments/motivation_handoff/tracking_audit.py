"""SwanLab receipt checks used by the replication archive.

These six routines come from experiments/shared_loop/tracking_audit.py and
experiments/ffn_trajectory/tracking.py at 5a470bc. Keep their checks local
so the archive does not depend on either historical training package.
"""
from collections import defaultdict
import hashlib
import json
import math
import time
from urllib.parse import urlparse

from .training import require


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


def write(p,data):
    tmp=p.with_suffix('.part')
    tmp.write_text(json.dumps(data,allow_nan=False,sort_keys=True)+'\n')
    tmp.replace(p)


def uploaded(stream,series):
    """Validate every previously accepted server point before resuming the same run."""
    seen={}
    for row in series:
        name=row['key']
        for point in row['metrics']:
            k=f"step-{point['step']}"
            values=seen.setdefault(k,{})
            require(k in stream and name in stream[k] and name not in values and
                    math.isclose(stream[k][name],point['value'],rel_tol=2e-6,abs_tol=1e-7),
                    'Wrong or duplicated scalar on resume')
            values[name]=stream[k][name]
    return seen


def remaining(stream,seen):
    require(all(stream.get(step,{}).get(key)==v for step,fields in seen.items() for key,v in fields.items()),
            'Modified logged step')
    result={}
    for step,fields in stream.items():
        new={k:v for k,v in fields.items() if k not in seen.get(step,{})}
        if new:
            result[step]=new
    return result
