"""Offline CPU reconstruction of the 36 fixed full-curriculum LoRA references."""
from argparse import ArgumentParser
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from zipfile import ZipFile

from experiments.ouro_crg_full_sft.common import atomic, digest, read, sha
from experiments.ouro_peft_order.archive import unpack, write_zip
from experiments.peft_replication import audit, crg_receipts, records
from experiments.peft_replication.ledger import micro_count
from experiments.peft_replication.variant import archive_name, native_ouro
from .baseline import entry
from .protocol import GRID, HERE, TAGS, check, crg, inputs, lengths, read_csv, rep, settings, target

INK = "inkling-trace"
SUPPLEMENT = HERE/"controls"/"inkling-trace.zip"


def ouro_crg_training():
    """Audit the original mixed chain, including its continuation, and select nine stops."""
    from experiments.ouro_peft_scaling import audit as original

    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        unpack(crg_receipts.REF/"records.zip",root)
        ref = read(root/"train"/crg.MIX/"manifest.json")["environment"]
        weights = read(root/"weights.json")
        original.check_continuity(root,ref,weights,partial=False)
        _,updates,models = original.train_records(root,crg.MIX,ref,original.load_lengths(root),
                                                  weights[crg.MIX],partial=False)
        selected = {}
        for n in GRID:
            step = crg.STEPS[n]
            check(models[step]["examples"]==n and
                  sum(u["tokens"] for u in updates[:step])==target("ouro-crg",n),"Old CRG budget")
            selected[n] = models[step]["sha256"]
        return selected


def ouro_crg(dev):
    """Rejudge only selected mixed checkpoints using the paired native token files."""
    tag = "ouro-crg"
    code = crg_receipts.recipe()
    with ZipFile(crg_receipts.DEST/"receipts.zip") as native:
        for n,model in ouro_crg_training().items():
            step = crg.STEPS[n]
            for task,rows in zip(settings(tag)[2],dev,strict=True):
                source = dict(arm="mixed",examples=n,step=step,task=task,model=model,code=code,
                              ids=digest([x["id"] for x in rows]))
                a,b = [crg_receipts.blocks(native,dict(source,kind=k)) for k in ("primary","replay")]
                check(a==b,"Different full-task native CRG outputs")
                items = crg_receipts.replay.reconstruct(task,rows,a)
                yield entry(tag,n,task,rows,items,model,step)


def trace_files():
    """Inkling TRACE is archived at 256k. Include only the requested part of the mixed stream."""
    yield Path("identity")/f"{INK}.json"
    where = Path("training")/INK/"mixed"
    yield where/"manifest.json"
    stop = int(rep.budget(INK,GRID[-1])["updates_per_arm"])
    for f in sorted((rep.root()/where/"records").glob("*.json")):
        if int(f.stem)<=stop:
            yield where/"records"/f.name
    for n in GRID:
        for kind in ("primary","replay"):
            folder = Path("eval")/INK/"mixed"/str(n)/kind
            yield folder/"evidence"/"placement.json"
            for task in settings(INK)[2]:
                meta = folder/f"{task}.json"
                for f in (meta,folder/f"{task}.jsonl.gz"):
                    records.check_fields(INK,rep.root()/f)
                    yield f
                for j in range(len(read(rep.root()/meta)["blocks"])):
                    block = folder/"blocks"/task/f"{j:04}.json.gz"
                    records.check_fields(INK,rep.root()/block)
                    yield block
                    yield block.with_suffix(".sha256")


def mixed_chain(tag):
    if tag=="ouro-trace":
        from experiments.peft_replication.ouro_native import RECIPE, code_id
        check(native_ouro(tag) and read(rep.root()/"native-ouro.json")==RECIPE,"Expected padded native SDPA")
    else:
        from experiments.peft_replication.inkling_recipe import code_id
    check(sha(rep.root()/"identity"/(tag+".json"))==
          sha(rep.HERE/"preflight"/archive_name(tag)/"dependencies.json"),"Wrong native dependencies")
    where = rep.root()/"training"/tag/"mixed"
    p = rep.plan(tag,"mixed")
    sizes = lengths(tag)
    spec = read(where/"manifest.json")
    check(spec["code"]==code_id(tag) and spec["tag"]==tag and spec["method"]=="lora" and
          spec["arm"]=="mixed" and spec["lr"]==.0003 and spec["rank"]==8 and spec["seed"]==101 and
          spec["depth"]==settings(tag)[3] and spec["schedule"]==p.key,"Wrong mixed control")
    parent = identity = digest(spec)
    g = tokens = examples = 0
    stop = int(rep.budget(tag,GRID[-1])["updates_per_arm"])
    for path in sorted((where/"records").glob("*.json")):
        if int(path.stem)>stop:
            break
        r = read(path)
        check(r["signature"]==identity and r["parent"]==parent and r["arm"]=="mixed" and
              r["tag"]==tag and r["updates"] and r["calibration"] is None, "Wrong legacy training record")
        for update in r["updates"]:
            b = p.batches[g]
            g += 1
            count = sum(sizes[t][j][1] for t,j in b)
            micro = micro_count(tag,(sizes[t][j][0] for t,j in b),native=True)
            check((update["batch"],update["g"],update["tokens"],update["micro"],update["reg"])==
                  (digest(b),g,count,micro,0.),"Different mixed updates")
            examples += len(b)
            tokens += count
        check(g==r["step"]==r["optimizer_step"]==int(path.stem) and examples==r["examples"]
              and tokens==r["tokens"] and (r["model"] is not None)==(g in p.outputs),"Wrong mixed totals")
        parent = sha(path)
        if g in p.outputs:
            check(examples==p.outputs[g] and tokens==target(tag,examples),"Wrong mixed endpoint")
            yield examples,r
    check(g==stop,"Missing mixed endpoint")


def replay(tag,dev,archive):
    with TemporaryDirectory() as tmp, patch.dict(os.environ,REP_ROOT=tmp):
        count = unpack(archive,rep.root())
        if tag==INK:
            files = set(trace_files())
            check(count==len(files) and all((rep.root()/f).is_file() for f in files),"Invalid supplement")
        points = dict(mixed_chain(tag))
        check(tuple(points)==GRID,"Mixed control coverage")
        for n,r in points.items():
            for task,rows in zip(settings(tag)[2],dev,strict=True):
                a,b = [audit.verify(tag,n,"mixed",r,task,rows,kind=k)[0] for k in ("primary","replay")]
                check(a==b,"Different token generation")
                yield entry(tag,n,task,rows,a,r["model"],r["step"])


def verify(tag,supplement=SUPPLEMENT):
    dev = inputs(tag,"dev")
    archive = supplement if tag==INK else rep.HERE/"report"/tag/"records.zip"
    data = list(ouro_crg(dev) if tag=="ouro-crg" else replay(tag,dev,archive))
    ref = read_csv(HERE/"controls"/(tag+".csv"))
    check([{k:str(v) for k,v in row.items()} for row in data]==ref,
          "Published control scores or provenance differ")
    return dict(tag=tag,models=len(GRID),answers_per_pass=sum(r["rows"] for r in data))


if __name__=="__main__":
    cli = ArgumentParser()
    cli.add_argument("tag",choices=TAGS)
    cli.add_argument("--pack",action="store_true",help="Pack the missing mixed Inkling TRACE archive")
    args = cli.parse_args()
    if args.pack:
        check(args.tag==INK,"The other three archives already exist")
        with atomic(SUPPLEMENT) as draft:
            write_zip(draft,{f:rep.root()/f for f in trace_files()})
            print(verify(INK,draft))
            check(not SUPPLEMENT.exists() or sha(SUPPLEMENT)==sha(draft),"Changed archived data")
    else:
        print(verify(args.tag))
