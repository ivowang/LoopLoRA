"""Private export of aggregate throughput metrics, without texts or request identifiers."""
import csv
from hashlib import sha256
import json
import math

from .rollback_tracking import REPORT, mirror

ARMS = ("lag-sd-lora","protect-sd-lora")
METRICS = ("requests","seconds","speedup","requests_per_second","tokens_per_second","gpu_pct",
           "power_w","cpu_cores","peak_allocated_mib","steps","requests_per_step","single_requests_per_step",
           "small_pct","full_pct","token_change_pct","text_change_pct","stop_change_pct",
           "repeat_tokens","repeat_text","repeat_stop")


def series(model,rows):
    modes = ("original","task","pool") if model=="inkling" else ("original","pool")
    expected = {(a,b) for a in ARMS for b in modes}
    if len(rows)!=len(expected) or {(r["arm"],r["mode"]) for r in rows} != expected:
        raise ValueError("Mismatched timing grid.")
    values = {}
    for i,mode in enumerate(modes,1):
        point = {r["arm"].replace("-","_")+"/"+k:float(r[k]) for r in rows if r["mode"]==mode for k in METRICS}
        if not all(map(math.isfinite,point.values())):
            raise ValueError("Non-finite speed measurement.")
        values[f"mode-{i}"] = point
    return values


def inputs(model,bench):
    with (REPORT/"throughput.csv").open() as source:
        rows = [r for r in csv.DictReader(source) if (r["model"],r["bench"]) == (model,bench)]
    receipts = [r for r in json.loads((REPORT/"throughput-receipts.json").read_text())
                if (r["profile"]["model"],r["profile"]["bench"]) == (model,bench)]
    if sorted(r["profile"]["arm"] for r in receipts) != sorted(ARMS):
        raise ValueError("Incomplete throughput receipts.")
    data = series(model,rows)
    stamp = sha256(json.dumps([receipts,data],sort_keys=True,allow_nan=False).encode()).hexdigest()
    return f"throughput-{model}-{bench}",stamp,data


if __name__ == "__main__":
    mirror(inputs,"dev-vllm-throughput","throughput")
