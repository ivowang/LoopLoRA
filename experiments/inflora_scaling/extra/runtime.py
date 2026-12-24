"""Select extra schedules or already committed factors for the frozen native runners.

Each operation runs in its own process. The old entry points bind their data
providers at import, so only these providers are scoped to an extra job. The
optimizer, step, model, decoding, ledger checks and scoring functions are unchanged.
"""
from contextlib import contextmanager
from unittest.mock import patch

from experiments.ouro_crg_full_sft.common import log, read, sha, write
from .. import audit, evaluate, ledger, train
from ..protocol import check, inputs, read_csv, settings
from . import schedule
from .recover import recover
from .schedule import EXTRA, EXTRA_DIR, binding, proper


def jobs(tag,budget,prefix):
    check((budget is None)!=(prefix is None),"Choose a serial run or a prefix control")
    if prefix is not None:
        proper(tag,prefix)
        return [(n,prefix) for n in EXTRA]
    check(budget in EXTRA,"Not a supplemental budget")
    return [(budget,k) for k in range(1,len(settings(tag)[2]))]


@contextmanager
def short_inputs():
    # The checkpoint protocol and signature still come from the original runner.
    # The signature binds the new batch digest, update count and all three stops.
    binding()
    with (patch.object(train,"mixed_home",schedule.mixed_home),
          patch.object(train,"stream",schedule.stream),
          patch.object(train,"point",schedule.point),
          patch.object(ledger,"point",schedule.point)):
        yield


def fit(tag,prefix,stop=None):
    proper(tag,prefix)
    with short_inputs():
        train.train(tag,None,prefix,stop)


def resolve(tag,budget,prefix,*,tensors=False):
    binding()
    keys = jobs(tag,budget,prefix)
    if prefix is None:
        where,cuts,cal = recover(tag,budget,tensors=tensors)
        proofs = [v for v in read_csv(EXTRA_DIR/"recovered.csv")
                  if v["tag"]==tag and int(v["budget"])==budget]
        check(proofs==[{k:str(v) for k,v in r.items()} for r in read(where/"recovery.json")],
              "Unpublished recovery")
    else:
        with short_inputs():
            where,cuts,cal = ledger.verify_run(tag,None,prefix,tensors=tensors,final=tensors)
        check(where==schedule.mixed_home(tag,prefix),"Not a three-stop control")
    check(list(cuts)==keys,"Incomplete supplemental trajectory")
    for (n,k),rec in cuts.items():
        ref = schedule.point(tag,n,k)
        check((rec["step"],rec["examples"],rec["tokens"])==tuple(int(ref[key]) for key in
              ("updates","actual_examples","target_tokens")),"Wrong effective exposure")
    return where,cuts,cal


def checkpoint(tag,n,k,mixed):
    proper(tag,k)
    check(n in EXTRA,"Not a supplemental point")
    where,cuts,_ = resolve(tag,None if mixed else n,k if mixed else None)
    return where,cuts[n,k]


def decode(tag,n,k,mixed,kind):
    check(kind in evaluate.KINDS,"Unknown pass")
    # Only the source of (folder, committed record) changes. prepared() authenticates
    # the file and every tensor against that record before native generation.
    with patch.object(evaluate,"cut",checkpoint):
        evaluate.evaluate(tag,n,k,mixed,kind)


def artifact(tag,n,k,mixed):
    return EXTRA_DIR/"evidence"/tag/f"{'lora' if mixed else 'inflora'}-{n}-{k:02}.json"


def review(tag,n,k,where,rec,mixed,cal,dev):
    r = audit.review(tag,n,k,where,rec,mixed,cal,dev)
    r["extension"] = binding()
    if not mixed:
        r["recovery"] = read(where/"recovery.json")[k-1]
    return r


def publish(tag,n,k,mixed):
    where,cuts,cal = resolve(tag,None if mixed else n,k if mixed else None,tensors=True)
    out = review(tag,n,k,where,cuts[n,k],mixed,cal,inputs(tag,"dev"))
    dest = artifact(tag,n,k,mixed)
    if dest.is_file():
        check(read(dest)==out,"Supplemental reanalysis mismatch")
    else:
        write(dest,out)
    log("audited",tag=tag,budget=n,k=k,mixed=mixed,digest=sha(dest),
        rows=sum(v["rows"] for v in out["scores"]))
