"""Check the two native CRG generations without GPU access or adapter files."""
from argparse import ArgumentParser
import csv
import gzip
from hashlib import sha256
import json
from pathlib import Path
from zipfile import ZipFile

from experiments.ouro_crg_full_sft.common import digest, read, sha
from experiments.ouro_peft_order.archive import write_zip
from . import crg_native_replay as replay
from .protocol import HERE, check


DEST = HERE/"diagnostics"/"ouro-crg-dynamic"
REF = replay.original.HERE/"report"


def members():
    for arm,n,_ in replay.original.jobs():
        for task in replay.original.TASKS:
            for kind in replay.KINDS:
                for suffix in (".json", ".json.gz"):
                    yield f"{arm}/{n}/{kind}/{task}{suffix}"


def recipe():
    native = read(HERE/"preflight"/replay.gen.ARCHIVE/"generation.json")
    shared = {k:native[k] for k in ("model","cache_implementation","depth","transformers_sources")}
    check(sha(REF/"records.zip") == replay.PUBLISHED, "Different published CRG records")
    return dict(**shared, tag=replay.TAG, source=sha(Path(replay.__file__)),
                generation=sha(Path(replay.gen.__file__)), batch_size=50,
                reference=sha(REF/"audit.json"), records_sha256=replay.PUBLISHED)


def blocks(archive, src):
    stem = "{arm}/{examples}/{kind}/{task}".format(**src)
    receipt = json.loads(archive.read(stem+".json"))
    raw = archive.read(stem+".json.gz")
    check(receipt["source"] == src and receipt["sha256"] == sha256(raw).hexdigest(),
          f"Changed native receipt {stem}")
    data = json.loads(gzip.decompress(raw))
    check([len(seqs) for _,_,seqs in data] == [50]*5+[6] and
          all(cap == replay.original.CAPS[src["task"]] for _,cap,_ in data),
          f"Changed native batch sizes or caps at {stem}")
    return data


def verify(folder=DEST, *, rescore=False):
    meta = read(folder/"summary.json")
    sheet = folder/"comparison.csv"
    code = recipe()
    check(meta["recipe"] == code and meta["comparison"] == sha(sheet), "Different cache evidence")
    with sheet.open() as fp:
        table = list(csv.DictReader(fp))
    check(len(table) == 200, "Incomplete CRG comparison")
    dev = replay.original.inputs("dev") if rescore else None
    posted = iter(table)
    with ZipFile(REF/"records.zip") as old, ZipFile(folder/"receipts.zip") as new:
        check(sorted(new.namelist()) == sorted(members()), "Missing or duplicate cache files")
        for arm,n,step in replay.original.jobs():
            stem = f"{arm}/{step:04}"
            key = json.loads(old.read(f"train/{stem}.json"))["sha256"]
            for task in replay.original.TASKS:
                rows = gzip.decompress(old.read(f"dev/{stem}/{task}.jsonl.gz"))
                ref = [json.loads(line) for line in rows.splitlines()]
                src = dict(arm=arm, examples=n, step=step, model=key, task=task,
                           ids=digest([r["id"] for r in ref]), code=code)
                primary, repeat = [blocks(new, dict(src, kind=k)) for k in replay.KINDS]
                check(primary == repeat, f"Different native token blocks at {stem}/{task}")
                row = next(posted)
                fixed = dict(arm=arm, examples=n, model=key, task=task, count=len(ref),
                             original_correct=sum(x["correct"] for x in ref), original=digest(ref))
                check(all(row[k] == str(v) for k,v in fixed.items()), "Wrong archived CRG comparison")
                if rescore:
                    items = replay.reconstruct(task, dev[task], primary)
                    stats = replay.comparison(arm,n,key,task,ref,items)
                    check(row == {k:str(v) for k,v in stats.items()}, f"Rescore mismatch at {stem}/{task}")
    totals = {k:sum(int(row[k]) for row in table) for k in table[0] if k.startswith("changed_")}
    check(next(posted, None) is None and meta["models"] == 20 and
          sum(int(r["count"]) for r in table) == meta["rows"] == 51200 and meta["totals"] == totals,
          "Wrong CRG coverage or totals")
    return totals


if __name__ == "__main__":
    cli = ArgumentParser()
    cli.add_argument("action", choices=("pack", "verify"))
    cli.add_argument("--rescore", action="store_true", help="Also decode and score from the pinned inputs.")
    args = cli.parse_args()
    if args.action == "pack":
        base = replay.folder()
        write_zip(base/"receipts.zip", {name:base/name for name in members()})
        print(verify(base, rescore=True))
    else:
        print(verify(rescore=args.rescore))
