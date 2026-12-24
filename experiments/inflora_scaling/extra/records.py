"""Verify extra evaluations against their own mixed ledger or the original serial archive."""
from argparse import ArgumentParser
import os
from tempfile import TemporaryDirectory
from unittest.mock import patch

from experiments.ouro_crg_full_sft.common import atomic, read, sha
from experiments.ouro_peft_order.archive import unpack, write_zip
from .. import records as original
from ..evaluate import KINDS, directory
from ..protocol import TAGS, check, inputs, root, settings
from .runtime import artifact, jobs, resolve, review
from .schedule import EXTRA, EXTRA_DIR


def archive(tag,budget,prefix):
    jobs(tag,budget,prefix)
    name = f"recovered-{budget}" if budget else f"lora-{prefix:02}"
    return EXTRA_DIR/"records"/tag/(name+".zip")


def members(tag,where,cuts,mixed):
    if mixed:
        yield from original.members(tag,where,cuts,True)
        return
    yield where/"manifest.json"
    yield where/"recovery.json"
    for rec in cuts.values():
        for kind in KINDS:
            folder = directory(where,rec["step"],kind)
            for task in settings(tag)[2]:
                yield from original.responses(tag,folder,task)


def verify(tag,budget,prefix,path):
    mixed = prefix is not None
    answers = 0
    with TemporaryDirectory() as tmp, patch.dict(os.environ,INF_ROOT=tmp):
        if not mixed:
            # Reuse the exact series A journal; no second copy in the new package.
            unpack(original.archive(tag,budget,None),root())
        count = unpack(path,root())
        where,cuts,cal = resolve(tag,budget,prefix)
        files = set(members(tag,where,cuts,mixed))
        check(len(files)==count and all(f.is_file() for f in files),"Extra or missing files")
        dev = inputs(tag,"dev")
        for (n,k),rec in cuts.items():
            data = review(tag,n,k,where,rec,mixed,cal,dev)
            check(data==read(artifact(tag,n,k,mixed)),"Raw supplemental evaluation differs")
            answers += sum(r["rows"] for r in data["scores"])
    return dict(tag=tag,method="lora" if mixed else "inflora",budget=budget,prefix=prefix,
                checkpoints=len(cuts),answers_per_pass=answers,files=count,sha256=sha(path))


def pack(tag,budget,prefix):
    where,cuts,_ = resolve(tag,budget,prefix,tensors=True)
    files = {f.relative_to(root()):f for f in members(tag,where,cuts,prefix is not None)}
    path = archive(tag,budget,prefix)
    with atomic(path) as tmp:
        write_zip(tmp,files)
        summary = verify(tag,budget,prefix,tmp)
        check(not path.exists() or sha(path)==summary["sha256"],"Different existing bundle")
    return summary


if __name__=="__main__":
    cli = ArgumentParser()
    cli.add_argument("action",choices=("pack","verify"))
    cli.add_argument("tag",choices=TAGS)
    choices = cli.add_mutually_exclusive_group(required=True)
    choices.add_argument("--budget",type=int,choices=EXTRA)
    choices.add_argument("--prefix",type=int)
    a = cli.parse_args()
    key = (a.tag,a.budget,a.prefix)
    print(pack(*key) if a.action=="pack" else verify(*key,archive(*key)))
