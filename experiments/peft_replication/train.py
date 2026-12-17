"""Run one uninterrupted mixed stream or one fresh, budget-specific serial run.

An interrupted process can resume at a committed record, including inside a task.
The active factor pair, committed histories and AdamW moments remain distinct.
"""
from argparse import ArgumentParser
import os
from pathlib import Path
import time
import torch

from experiments.ouro_crg_full_sft.common import atomic, digest, lock, log, read, sha, write
from experiments.ouro_peft_order.train import save
from .engine import Engine, hashes, initialize, train_data
from .protocol import ARMS, GRID, HERE, TAGS, budget, check, plan, root, settings


def train_dir(tag, arm):
    return root()/"training"/tag/arm


def at_point(tag, arm, n):
    return train_dir(tag,arm)/"models"/f"{n}.pt"


def code_id(tag):
    names = ['train','engine','protocol','ouro' if tag.startswith('ouro') else 'inkling']
    return {n:sha(HERE/f"{n}.py") for n in names if (HERE/f"{n}.py").exists()}


def train(tag, arm, *, stop=None):
    home = train_dir(tag,arm)
    p = plan(tag,arm)
    mixed = arm == 'mixed'
    model, bench, tasks, depth = settings(tag)
    pilots = [read(root()/'preflight'/tag/(m+'.json')) for m in ('mixed','cl')]
    check(all(r['tag']==tag and r['restart_identical'] and r['merge_identical'] for r in pilots)
          and pilots[0]['initial']==pilots[1]['initial'], "Preflight mismatch")
    identity = dict(tag=tag, arm=arm, depth=depth, schedule=p.key, total=len(p.batches),
                    seed=101, lr=.0003, rank=8, method='lora' if mixed else 'shared_fisher_lora',
                    torch=str(torch.__version__), code=code_id(tag))
    manifest, latest = home/'manifest.json', home/'latest.json'
    if manifest.exists():
        check(read(manifest)==identity, "Changed training protocol")
    else:
        write(manifest,identity)
    stamp = digest(identity)
    gpu = os.environ['CUDA_VISIBLE_DEVICES']
    device = str(torch.cuda.get_device_properties(0).uuid)
    resumed = read(latest) if latest.exists() else None
    start = int(resumed['step']) if resumed else 0
    if start == len(p.batches) or (stop and start >= stop):
        log('complete' if start==len(p.batches) else 'paused', arm=arm, step=start)
        return
    log('loading',tag=tag,arm=arm,gpu=gpu,start=start,total=len(p.batches))
    backend = initialize(tag)
    data = train_data(tag,backend)
    e = Engine(tag,mixed,backend)
    prev, lastfile, closed = stamp, None, []
    if resumed:
        lastfile = home/'resume'/f'{start:06}.pt'
        check(resumed['signature']==stamp and sha(lastfile)==resumed['sha256'], "Damaged restart point")
        rec = home/"records"/f'{start:06}.json'
        check(sha(rec)==resumed['record'], "Restart record hash")
        prev = resumed['record']
        state = torch.load(lastfile, map_location='cpu', weights_only=True)
        check(state['step']==start and state['signature']==stamp, "Stale state")
        e.restore(state)
        closed = hashes(state['weights'])
        if e.opt is not None:
            closed = closed[:-1]
        del state
    on = sum(map(len,p.batches[:start]))
    tokens = sum(len(data[t][i].target_ids) for batch in p.batches[:start] for t,i in batch)
    lastend = max([g for g in p.ends if g<=start],default=0)
    log('ready',arm=arm,start=start,examples=on,tokens=tokens,stage=e.stage)
    torch.cuda.reset_peak_memory_stats()
    tic = time.monotonic()
    records = []
    for g in range(start+1,len(p.batches)+1):
        batch = p.batches[g-1]
        init = None
        if e.opt is None:
            init = e.activate()
            if e.stage == 1:
                check(init==pilots[0]['initial'], "Different initialization")
            log("begin_stage",stage=e.stage,step=g,init=init)
        check(mixed or all(t+1==e.stage for t,i in batch), "Stage drift")
        stats = e.update([data[t][i] for t,i in batch])
        on += len(batch)
        tokens += stats['tokens']
        records.append(dict(g=g,batch=digest(batch),init=init,**stats))
        if g%25==0 or g==start+1 or g in p.ends or g in p.outputs:
            log('progress',arm=arm,step=g,examples=on,stage=e.stage,ce=round(stats['ce'],6),
                seconds_per_step=round((time.monotonic()-tic)/len(records),4),
                peak_mib=round(torch.cuda.max_memory_allocated()/2**20))
        if (g not in p.ends and g not in p.outputs and g%128 and g!=stop):
            continue
        local = g-lastend
        check(all(int(e.opt.state[x]['step'])==local for x in e.params), "Incorrect AdamW step")
        cal = None
        if g in p.ends:
            ix = p.cal[e.stage-1]
            log("calibrate",stage=e.stage,task=tasks[e.stage-1],rows=len(ix))
            cal = e.calibrate([data[e.stage-1][i] for i in ix])
            cal.update(task=tasks[e.stage-1],indices=ix)
            lastend = g
        state = e.snapshot()
        branches = hashes(state['weights'])
        check(len(branches)==e.stage and branches[:len(closed)]==closed, "Changed old branch")
        if cal is not None:
            closed = branches
        state.update(signature=stamp,step=g)
        backup = home/'resume'/f'{g:06}.pt'
        restart_hash = save(backup,state)
        key = None
        if g in p.outputs:
            check(on==p.outputs[g] and tokens==int(budget(tag,on)['target_tokens_per_arm']),
                  "Unexpected cumulative exposure or tokens")
            key = save(at_point(tag,arm,on),state['weights'])
        rec = home/'records'/f'{g:06}.json'
        write(rec,dict(parent=prev,signature=stamp,stage=e.stage,optimizer_step=local,updates=records,
                       tag=tag,arm=arm,gpu=gpu,uuid=device,step=g,examples=on,tokens=tokens,
                       branches=branches,model=key,restart=restart_hash,calibration=cal,
                       peak_bytes=torch.cuda.max_memory_allocated(),seconds=time.monotonic()-tic))
        prev = sha(rec)
        write(latest,dict(signature=stamp,step=g,sha256=restart_hash,record=prev))
        if lastfile and lastfile != backup:
            lastfile.unlink(missing_ok=True)
        lastfile = backup
        del state
        log('commit',step=g,examples=on,tokens=tokens,stage=e.stage,model=key,seconds=round(time.monotonic()-tic,3))
        records,tic = [],time.monotonic()
        if stop and g>=stop and g<len(p.batches):
            log('paused',step=g)
            return
    log('complete',tag=tag,arm=arm,examples=on,step=len(p.batches))


if __name__ == '__main__':
    cli = ArgumentParser()
    cli.add_argument("tag",choices=TAGS)
    cli.add_argument("arm",choices=ARMS)
    cli.add_argument("--stop",type=int,help="Commit and release this worker after this update")
    args = cli.parse_args()
    with lock(train_dir(args.tag,args.arm)/'train.lock'):
        train(args.tag,args.arm,stop=args.stop)
