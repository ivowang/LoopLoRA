"""Join compact and expanded Inkling receipts against the formal records on CPU."""
from argparse import ArgumentParser
import gzip
from importlib import import_module
import json
import os
from pathlib import Path
import re
from tempfile import TemporaryDirectory
from unittest.mock import patch

from experiments.ouro_crg_full_sft.common import digest, read, sha
from experiments.ouro_peft_order.archive import unpack
from . import audit, records
from .evidence import chain, directory
from .protocol import GRID, HERE, TAGS, check, inputs, root, settings


def is_hash(s):
    return isinstance(s, str) and bool(re.fullmatch("[0-9a-f]{64}", s))


def receipt(folder, tag, action, layout, arm, rec):
    n = rec["examples"]
    r = read(folder/layout/f"{action}-{arm}-{n}.json")
    storage = import_module("experiments.trace-native-ce-seed11.inkling_storage")
    expected = dict(tag=tag, action=action, examples=n, layout=layout, arm=arm, model=rec["model"],
                    identity=sha(HERE/"preflight"/tag/"dependencies.json"),
                    state_sha256=storage.STATE_SHA256, code=sha(HERE/"inkling_reference.py"))
    check(r["exact"] is True and all(r[k] == v for k,v in expected.items())
          and sha(root()/"identity"/f"{tag}.json") == r["identity"], "Detached reference")
    count = 1 if layout == "compact" else 2
    check(len(r["cards"]) == len(set(r["cards"])) == len(r["gpu"]) == len(set(r["gpu"])) == count
          and set(r["cards"]) <= set("4567") and all(r["gpu"])
          and type(r["vocab_staged"]) is bool
          and (layout != "compact" or r["vocab_staged"] == (tag == "inkling-trace")),
          "Unexpected device record")
    return r["comparison"]


def match_steps(left, right, steps):
    for c in (left, right):
        values = c["step_hashes"]
        check(len(values) == steps and all(set(item) == {"gradients","parameters","optimizer"}
              and all(is_hash(v) for v in item.values()) for item in values), "Incomplete step hashes")
    for step, (a,b) in enumerate(zip(left["step_hashes"], right["step_hashes"], strict=True), 1):
        for k in a:
            check(a[k] == b[k], f"Different {k} at step {step}")
    check(left == right, "Other reference fields differ")


def training(folder, tag, arm, rec, live):
    a, b = (receipt(folder, tag, "train", layout, arm, rec) for layout in ("compact", "expanded"))
    match_steps(a, b, rec["step"])
    files = [p for p in sorted((directory(tag, arm)/"records").glob("*.json")) if int(p.stem) <= rec["step"]]
    commits = [read(p) for p in files]
    updates = [u for page in commits for u in page["updates"]]
    rows = sum(page["calibration"]["rows"] for page in commits if page["calibration"])
    check(commits[-1] == rec and rec["examples"] == 1000 and a["commits"] == list(map(sha, files))
          and a["updates_sha256"] == digest(updates) and a["steps"] == len(updates) == rec["step"]
          and a["tokens"] == rec["tokens"] and rows == a["calibration_rows"]
          and (a["history_sha256"] is None if arm == "mixed" else is_hash(a["history_sha256"])),
          "Training reference differs from the formal run")
    if live and arm != "mixed":
        import torch
        from .resume_audit import state_hash
        state = directory(tag, arm)/"resume"/f"{rec['step']:06}.pt"
        check(sha(state) == rec["restart"] and
              state_hash(torch.load(state, map_location="cpu", weights_only=True)["history"])
              == a["history_sha256"], "Detached Fisher history")
    return len(updates)


def generation(folder, tag, arm, rec):
    proof = receipt(folder, tag, "generate", "expanded", arm, rec)
    n = rec["examples"]
    base = root()/"eval"/tag/arm/str(n)/"primary"/"blocks"
    batches, tokens, rows = [], 0, 0
    for task, dev in zip(settings(tag)[2], inputs(tag, "dev"), strict=True):
        _, _, meta = audit.verify(tag, n, arm, rec, task, dev, kind="primary")
        for part, key in enumerate(meta["blocks"]):
            with gzip.open(base/task/f"{part:04}.json.gz") as stream:
                ids = json.load(stream)["ids"]
            batches.append([task, part, key, digest(ids)])
            rows += len(ids)
            tokens += sum(map(len, ids))
    check(proof == dict(batches=len(batches), rows=rows, tokens=tokens, batches_sha256=digest(batches)),
          "Reference generation differs from the formal answers")
    return rows


def verify(tag, budgets, train, live):
    check((budgets or train) and len(budgets) == len(set(budgets)) and set(budgets) <= set(GRID),
          "Specify unique generation budgets or the first-budget training check")
    folder = (root() if live else HERE)/"diagnostics"/tag
    def compare(points):
        steps = sum(training(folder,tag,a,points[a,1000],live) for a in ("mixed","cl001")) if train else 0
        rows = sum(generation(folder,tag,a,points[a,n]) for n in budgets
                   for a in ("mixed",f"cl{n//1000:03d}"))
        return dict(tag=tag, matched_updates=steps, models=2*len(budgets), matched_rows=rows)
    if live:
        arms = {"mixed", *(f"cl{n//1000:03d}" for n in budgets)}
        if train:
            arms.add("cl001")
        return compare({(a,n):r for a in arms for n,r in chain(tag,a).items()})
    report = HERE/"report"/tag
    with TemporaryDirectory() as tmp, patch.dict(os.environ, REP_ROOT=tmp):
        unpack(report/"records.zip", Path(tmp))
        return compare(records.endpoints(tag, report))


if __name__ == "__main__":
    cli = ArgumentParser()
    cli.add_argument("tag", choices=TAGS[1:])
    cli.add_argument("--live", action="store_true", help="Read local comparison receipts and training records")
    cli.add_argument("--train", action="store_true")
    cli.add_argument("--budget", type=int, choices=GRID, nargs="+", default=[])
    args = cli.parse_args()
    print(json.dumps(verify(args.tag, args.budget, args.train, args.live)))
