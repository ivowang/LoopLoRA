"""Archive a finished trajectory and rebuild all its score evidence using only CPU."""
from argparse import ArgumentParser
import gzip
import json
import os
from tempfile import TemporaryDirectory
from unittest.mock import patch

from experiments.ouro_crg_full_sft.common import atomic, read, sha
from experiments.ouro_peft_order.archive import unpack, write_zip
from .audit import artifact, review
from .evaluate import KINDS, directory
from .ledger import verify_run
from .preflight import pilot_path
from .protocol import GRID, HERE, TAGS, check, inputs, root, settings
from .series import jobs
from .scope import TRACK


def scored(tag,cuts,prefix):
    """Only Ouro CRG currently compares methods at intermediate task boundaries."""
    if prefix is not None or tag==TRACK:
        return cuts
    return {key:r for key,r in cuts.items() if key[1]==len(settings(tag)[2])}


def archive(tag,budget,prefix):
    name = f"inflora-{budget}" if budget else f"lora-{prefix:02}"
    return HERE/"records"/tag/(name+".zip")


def responses(tag,folder,task):
    """Accept only generated tokens, predictions, IDs and their receipts."""
    meta = folder/f"{task}.json"
    data = folder/f"{task}.jsonl.gz"
    r = read(meta)
    fields = {"source","rows","score","texts","projection_sha256","rows_sha256","gpu","elapsed",
              "peak","sha256"}
    row = {"id","generated_tokens","finish_reason","prediction"}
    if tag.startswith("inkling"):
        fields |= {"batches","chunks","blocks","code","seconds","peak_bytes","vocab_staged"}
        row.add("token_ids_sha256")
    else:
        row.add("token_ids")
        if tag=="ouro-crg":
            fields |= {"batch","blocks_sha256","cache"}
            row |= {"correct","format_valid"}
        else:
            fields |= {"batches","cache_batches","recipe"}
    check(r.keys()==fields and r["source"]["task"]==task,"Invalid task receipt")
    with gzip.open(data,"rb") as f:
        check(all(json.loads(line).keys()==row for line in f),"Unexpected prediction field")
    yield meta
    yield data
    if tag.startswith("inkling"):
        for j in range(len(r["blocks"])):
            block = folder/"blocks"/task/f"{j:04}.json.gz"
            with gzip.open(block,"rb") as stream:
                check(json.load(stream).keys()=={"input","ids","gpu","seconds","peak"},
                      "Unexpected token block field")
            yield block
            yield block.with_suffix(".sha256")


def members(tag,where,cuts,mixed):
    yield pilot_path(tag,mixed)
    for name in ("manifest.json","latest.json"):
        yield where/name
    for rec in sorted((where/"records").glob("*.json")):
        check(rec.stem.isdecimal() and int(rec.stem)<=max(v["step"] for v in cuts.values()),
              "Uncommitted record")
        yield rec
    for rec in cuts.values():
        for kind in KINDS:
            folder = directory(where,rec["step"],kind)
            for task in settings(tag)[2]:
                yield from responses(tag,folder,task)


def verify(tag,budget,prefix,path):
    expected = jobs(tag,budget,prefix)
    mixed = prefix is not None
    answers = 0
    with TemporaryDirectory() as tmp, patch.dict(os.environ, INF_ROOT=tmp):
        count = unpack(path,root())
        where,cuts,cal = verify_run(tag,budget,prefix)
        check(list(cuts)==expected and read(where/"latest.json")["step"]==read(where/"manifest.json")["steps"],
              "Missing evaluation point or unfinished training")
        active = scored(tag,cuts,prefix)
        # Some sealed older archives also contain the paused prefix assessments.
        present = {key:r for key,r in cuts.items() if directory(where,r["step"],"primary").exists()}
        check(active and (present==active or present==cuts),"Missing scored endpoint or partial extra files")
        files = set(members(tag,where,present,mixed))
        check(len(files)==count and all(p.is_file() for p in files),"Extra or missing files")
        dev = inputs(tag,"dev")
        for (n,k),rec in active.items():
            rebuilt = review(tag,n,k,where,rec,mixed,cal,dev)
            check(rebuilt==read(artifact(tag,n,k,mixed)),"Raw data differ from published evidence")
            answers += sum(x["rows"] for x in rebuilt["scores"])
    return dict(tag=tag,method="lora" if mixed else "inflora",budget=budget,prefix=prefix,
                checkpoints=len(active),answers_per_pass=answers,files=count,sha256=sha(path))


def pack(tag,budget,prefix):
    where,cuts,_ = verify_run(tag,budget,prefix,tensors=True,final=True)
    path = archive(tag,budget,prefix)
    selected = scored(tag,cuts,prefix)
    if path.exists() and len(selected)<len(cuts):
        return verify(tag,budget,prefix,path)
    files = {p.relative_to(root()):p for p in members(tag,where,selected,prefix is not None)}
    with atomic(path) as draft:
        write_zip(draft,files)
        result = verify(tag,budget,prefix,draft)
        check(not path.exists() or sha(path)==result["sha256"], "Existing record bundle differs")
    return result


if __name__=="__main__":
    cli = ArgumentParser()
    cli.add_argument("action",choices=("pack","verify"))
    cli.add_argument("tag",choices=TAGS)
    pick = cli.add_mutually_exclusive_group(required=True)
    pick.add_argument("--budget",type=int,choices=GRID)
    pick.add_argument("--prefix",type=int)
    a = cli.parse_args()
    if a.action=="pack":
        print(pack(a.tag,a.budget,a.prefix))
    else:
        print(verify(a.tag,a.budget,a.prefix,archive(a.tag,a.budget,a.prefix)))
