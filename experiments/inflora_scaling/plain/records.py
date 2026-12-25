"""Archive a serial plain LoRA trajectory. Recompute all scores from the native responses."""
from argparse import ArgumentParser
import json
import os
from tempfile import TemporaryDirectory
from unittest.mock import patch
from zipfile import ZipFile

from experiments.ouro_crg_full_sft.common import atomic, digest, read, sha, write
from experiments.ouro_peft_order.archive import unpack, write_zip
from .. import evaluate, records
from ..diagonal.records import score
from ..extra.schedule import EXTRA, EXTRA_DIR, PANEL
from ..preflight import pilot_path
from ..protocol import GRID, HERE, check, inputs, root, settings
from ..scope import PLAIN, TRACK
from .runtime import DIR, binding, positions, resolve, source


def archive(n):
    return DIR/"records"/f"{n}.zip"


def evidence(n):
    return DIR/"evidence"/f"{n}.json"


def single_task(n,stage,logs):
    """The first task has no order treatment. Record any numeric or decoding discrepancy."""
    if n not in PANEL:
        return None
    folder = EXTRA_DIR if n in EXTRA else HERE
    base = "extra-lora" if n in EXTRA else "prefix-lora"
    control = read(folder/"evidence"/TRACK/f"lora-{n}-01.json")
    with ZipFile(folder/"records"/TRACK/"lora-01.zip") as z:
        paths = sorted(p for p in z.namelist() if p.startswith(f"{base}/{TRACK}/01/records/")
                       and p.endswith(".json") and int(p.split("/")[-1].split(".")[0])<=stage["step"])
        mixed = [json.loads(z.read(p)) for p in paths]
    seq = [read(p) for p in logs if int(p.stem)<=stage["step"]]
    check(mixed[-1]["model"]==control["model"] and seq[-1]["model"]==stage["model"]
          and all(stage[key]==control[key] for key in ("step","examples","tokens"))
          and mixed[0]["opened"]["initial"]==seq[0]["opened"]["initial"]
          and mixed[0]["opened"]["parameters"]==seq[0]["opened"]["parameters"]==1572864,
          "Different initialization or first task")
    def batches(seq):
        return [(u["g"],u["batch"],u["tokens"],u["micro"]) for x in seq for u in x["updates"]]
    check(batches(mixed)==batches(seq) and len(batches(seq))==stage["step"],"First-task batch drift")
    changed = []
    for x,y in zip(stage["scores"],control["scores"],strict=True):
        check(x["task"]==y["task"] and x["ids"]==y["ids"],"Unmatched control")
        if x["responses"]!=y["responses"]:
            changed.append(x["task"])
    return dict(initial=seq[0]["opened"]["initial"],batches=digest(batches(seq)),
                control=control["model"],same_factors=mixed[-1]["factors"]==seq[-1]["factors"],
                same_projection=stage["merged"]==control["merged"],changed_tasks=changed)


def review(n,*,tensors):
    where,cuts = resolve(n,tensors=tensors)
    spec = read(where/"manifest.json")
    logs = sorted((where/"records").glob("*.json"))
    check(all(p.stem.isdecimal() and int(p.stem)<=spec["steps"] for p in logs),"Uncommitted record")
    files = [pilot_path(TRACK,True),where/"manifest.json",where/"latest.json",*logs]
    dev = inputs(TRACK,"dev")
    tasks = settings(TRACK)[2]
    stages = []
    with patch.object(evaluate,"source",source):
        for (_,k),r in cuts.items():
            items,merged = [],set()
            for i in positions(n,k):
                for kind in evaluate.KINDS:
                    files.extend(records.responses(TRACK,evaluate.directory(where,r["step"],kind),tasks[i]))
                item,key,_ = score(TRACK,n,k,where,r,tasks[i],dev[i],lora=True)
                items.append(item)
                merged.add(key)
            check(len(merged)==1,"Different weights within one evaluation")
            stages.append(dict(k=k,step=r["step"],examples=r["examples"],tokens=r["tokens"],
                               model=r["model"],record=r["record"],merged=merged.pop(),scores=items))
    return dict(tag=TRACK,budget=n,method=PLAIN,training=digest(spec),producer=binding(),
                decoder=digest(evaluate.code_id()),schedule=spec["schedule"],stages=stages,
                single_task=single_task(n,stages[0],logs)),files


def check_zip(n,path,expected):
    with TemporaryDirectory() as tmp,patch.dict(os.environ,INF_ROOT=tmp):
        count = unpack(path,root())
        result,files = review(n,tensors=False)
        check(result==expected and count==len(set(files))==len(files) and all(p.is_file() for p in files),
              "Serial LoRA archive or score mismatch")
        return dict(tag=TRACK,budget=n,checkpoints=len(result["stages"]),
                    answers_per_pass=sum(x["rows"] for r in result["stages"] for x in r["scores"]),
                    single_task=result["single_task"],sha256=sha(path))


def verify(n):
    return check_zip(n,archive(n),read(evidence(n)))


def pack(n):
    result,files = review(n,tensors=True)
    target,out = archive(n),evidence(n)
    check(not out.exists() or read(out)==result,"Inconsistent published results")
    with atomic(target) as tmp:
        write_zip(tmp,{f.relative_to(root()):f for f in files})
        summary = check_zip(n,tmp,result)
        check(not target.exists() or sha(target)==summary["sha256"],"Changed serial LoRA archive")
    write(out,result)
    return summary


if __name__=="__main__":
    cli = ArgumentParser()
    cli.add_argument("action",choices=("pack","verify"))
    cli.add_argument("budgets",nargs="+",type=int,choices=GRID)
    args = cli.parse_args()
    for n in args.budgets:
        print((pack if args.action=="pack" else verify)(n),flush=True)
