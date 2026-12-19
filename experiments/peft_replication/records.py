"""Portable, CPU-only verification of the native studies' published records.

Keep this downstream of the live experiment. It does not change the tensor and
optimizer checks in report --final and ledger --final, or require their files.
"""
from argparse import ArgumentParser
from collections import Counter
import gzip
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from experiments.ouro_crg_full_sft.common import digest, read, sha
from experiments.ouro_peft_order.archive import unpack, write_zip
from . import audit, report
from .cross_model import read_table
from .ledger import micro_count
from .protocol import ARMS, GRID, HERE, TAGS, check, inputs, lengths, plan, root, settings
from .variant import archive_name, native_ouro


def check_fields(tag, path):
    """Reject extra fields even on receipts whose entire file is not hash-bound."""
    inkling = tag.startswith("inkling")
    if path.name == "latest.json":
        expected = {"signature", "record", "sha256", "step"}
    elif path.name.endswith(".jsonl.gz"):
        fields = {"id", "generated_tokens", "finish_reason", "prediction",
                  "token_ids_sha256" if inkling else "token_ids"}
        with gzip.open(path, "rb") as f:
            check(all(json.loads(line).keys() == fields for line in f), f"Unexpected fields in {path}")
        return
    elif path.name.endswith(".json.gz"):
        with gzip.open(path, "rb") as f:
            check(json.load(f).keys() == {"gpu","ids","input","peak","seconds"},
                  f"Unexpected fields in {path}")
        return
    else:
        expected = {"batches","peak_bytes","rows","rows_sha256","score","seconds","sha256","source","texts"}
        expected |= {"blocks","chunks","code"} if inkling else {"cache_batches","gpu_uuid","recipe"}
    check(read(path).keys() == expected, f"Unexpected fields in {path}")


def members(tag):
    """Limit the release to measured records. No prompts, weights, caches or locks."""
    yield Path("identity")/f"{tag}.json"
    if tag == "ouro-trace":
        yield Path("native-ouro.json")
    for arm in ARMS:
        home = Path("training")/tag/arm
        yield home/"manifest.json"
        check_fields(tag,root()/home/"latest.json")
        yield home/"latest.json"
        for rec in sorted((root()/home/"records").glob("*.json")):
            check(rec.stem.isdecimal(), "Unexpected training record")
            yield home/"records"/rec.name
    for n in GRID:
        for arm in ("mixed", f"cl{n//1000:03d}"):
            for kind in ("primary", "replay"):
                folder = Path("eval")/tag/arm/str(n)/kind
                if tag == "inkling-trace":
                    yield folder/"evidence"/"placement.json"
                for task in settings(tag)[2]:
                    meta = folder/f"{task}.json"
                    check_fields(tag,root()/meta)
                    check_fields(tag,root()/folder/f"{task}.jsonl.gz")
                    yield meta
                    yield folder/f"{task}.jsonl.gz"
                    if tag.startswith("inkling"):
                        for i in range(len(read(root()/meta)["blocks"])):
                            check_fields(tag,root()/folder/"blocks"/task/f"{i:04}.json.gz")
                            for suffix in ("gz", "sha256"):
                                yield folder/"blocks"/task/f"{i:04}.json.{suffix}"


def endpoints(tag, folder):
    """Link every update to the published endpoints without loading any tensor."""
    native = native_ouro(tag)
    check(native == (tag == "ouro-trace"), "Wrong Ouro training path")
    if native:
        from .ouro_native import RECIPE
        check(read(root()/"native-ouro.json") == RECIPE, "Different native recipe")
    identity = sha(root()/"identity"/f"{tag}.json")
    check(identity == sha(HERE/"preflight"/archive_name(tag)/"dependencies.json"), "Identity mismatch")
    table = read_table(folder, "training")
    ledger = {(r["arm"], int(r["examples"])):r for r in table}
    check(len(ledger) == len(table) == 2*len(GRID), "Incomplete training table")
    lens = lengths(tag)
    result = {}
    for arm in ARMS:
        home = root()/"training"/tag/arm
        stream = plan(tag,arm)
        spec = read(home/"manifest.json")
        check((spec["tag"],spec["arm"],spec["schedule"]) == (tag,arm,stream.key), "Different schedule")
        parent = signature = digest(spec)
        g = examples = tokens = micros = 0
        for file in sorted((home/"records").glob("*.json")):
            rec = read(file)
            check(rec["parent"] == parent and rec["signature"] == signature and rec["updates"]
                  and (rec["tag"],rec["arm"]) == (tag,arm), "Broken training chain")
            for step in rec["updates"]:
                batch = stream.batches[g]
                g += 1
                count = sum(lens[t][j][1] for t,j in batch)
                micro = micro_count(tag, (lens[t][j][0] for t,j in batch), native=native)
                check((step["g"], step["batch"], step["tokens"], step["micro"]) ==
                      (g, digest(batch), count, micro), f"Different update at {arm}/{g}")
                examples += len(batch)
                tokens += count
                micros += micro
            parent = sha(file)
            check(g == int(file.stem) == rec["step"] and examples == rec["examples"] and
                  tokens == rec["tokens"] and (rec["model"] is not None) == (g in stream.outputs),
                  f"Inconsistent training totals at {arm}/{g}")
            if g in stream.ends:
                stage = stream.ends[g]
                check(rec["calibration"]["indices"] == stream.cal[stage-1], "Calibration rows changed")
            if g in stream.outputs:
                row = ledger[arm,examples]
                check(stream.outputs[g] == examples and all(row[k] == str(v) for k,v in dict(
                    updates=g, target_tokens=tokens, microbatches=micros, dependency_sha256=identity,
                    manifest_sha256=sha(home/"manifest.json"), record_sha256=parent,
                    model_sha256=rec["model"], branches_sha256=digest(rec["branches"])).items()),
                    "Different training ledger")
                result[arm,examples] = rec
        latest = read(home/"latest.json")
        check(g == len(stream.batches) and latest["record"] == parent and latest["step"] == g
              and latest["signature"] == signature and latest["sha256"] == rec["restart"],
              "Incomplete training chain")
    check(result.keys() == ledger.keys(), "Missing training endpoints")
    return result


def pairs(tag, points):
    dev = inputs(tag,"dev")
    for n in GRID:
        arm = f"cl{n//1000:03d}"
        for task, rows in zip(settings(tag)[2], dev, strict=True):
            left, a = audit.score(tag,n,"mixed",points["mixed",n],task,rows)
            right, b = audit.score(tag,n,arm,points[arm,n],task,rows)
            counts = Counter(zip(a,b,strict=True))
            joint = dict(both=None, mixed_only=None, sequential_only=None, neither=None)
            if counts:
                joint.update(both=counts[1,1], mixed_only=counts[1,0],
                             sequential_only=counts[0,1], neither=counts[0,0])
            yield left, right, joint


def verify(tag, archive):
    folder = HERE/"report"/tag
    with TemporaryDirectory() as tmp, patch.dict(os.environ, REP_ROOT=tmp):
        count = unpack(archive,root())
        expected = set(members(tag))
        check(count == len(expected) and all((root()/p).is_file() for p in expected),
              "Extra or missing archive members")
        points = endpoints(tag, folder)
        data = report.tables(tag, pairs(tag,points))
        dest = root()/"rebuilt"
        report.export(tag, data, dest)
        for name in [*(f"{k}.csv" for k in data), "README.md"]:
            check(sha(dest/name) == sha(folder/name), f"Rebuilt {name} differs")
        return dict(models=len(points), answers=sum(r["count"] for r in data["scores"]),
                    files=count, sha256=sha(archive))


if __name__ == "__main__":
    cli = ArgumentParser()
    cli.add_argument("action", choices=("pack","verify"))
    cli.add_argument("tag", choices=TAGS)
    args = cli.parse_args()
    path = HERE/"report"/args.tag/"records.zip"
    if args.action == "pack":
        # Build and check in scratch space before publishing even one byte.
        from experiments.ouro_crg_full_sft.common import atomic
        with atomic(path) as draft:
            write_zip(draft,{p:root()/p for p in members(args.tag)})
            print(verify(args.tag, draft))
    else:
        print(verify(args.tag, path))
