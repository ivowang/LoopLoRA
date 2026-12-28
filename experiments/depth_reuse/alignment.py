"""Read-only measurement of the actual output factors against their task-entry gradients."""
import argparse
from pathlib import Path
import os
import time

import torch

from experiments.loop_correction.prefix import load_backend
from experiments.loop_correction.train import write
from . import alignment_report as ar, calibration, guard, ledger as l, response, train


@torch.no_grad()
def inner(a, b, gradient):
    """Sufficient 2x2 statistics and two slopes. No retained gradients or examples."""
    n = b.shape[0]
    l.require(a.shape==(4,10,n) and b.shape==(n,10) and gradient.shape==(4,n,n),
              'Expected the full eight plus two directions')
    g = gradient.double()
    a, b = a.to(g), b.to(g)
    deriv = (g @ a.mT).sum(0)
    slope = -(deriv*b).sum(0)
    t = a[:,8:]
    return dict(shared=float(slope[:8].sum()),actual=float(slope[8:].sum()),
                norm=(deriv[:,8:].T @ deriv[:,8:]).tolist(),rows=(t @ t.mT).sum(0).tolist())


def measure(e, rows, current):
    start = time.monotonic()
    with torch.random.fork_rng(devices=[0]):
        gs = calibration.gradients(e, rows)
    stats = {}
    for name in sorted(e.layers):
        a,b = current[name]['updates'][-1]
        stats[name] = inner(a,b,gs.pop(name).cuda())
    e.check_base()
    l.require(not gs,'Unexpected gradient target')
    return dict(stats=stats, seconds=time.monotonic()-start)


def run(key,arm):
    from experiments.inflora_scaling import engine, protocol
    from experiments.ouro_crg_full_sft.common import lock,log
    tag,_ = ar.spec(key,arm)
    root = Path(os.environ['DEPTH_REUSE_ROOT'])
    guard.protocol_guard(root,'packed' if key=='trace' else 'train',tag,arm)
    folder=root/tag/'256000'/arm
    destination=folder/'alignment'
    tape, grams, design = ar.parents(key,arm)
    cfg = tape['manifest']
    l.require(l.read(folder/'manifest.json')==cfg and l.read(folder/'complete.json')==tape['complete'],
              'The measurement must use the original completed run')
    plan=protocol.plan(tag,256000)
    l.require(plan.key==cfg['schedule'] and l.digest(engine.identity(tag))==cfg['deps'],
              'Changed tasks, model, data or batches')
    sig=l.digest(cfg)
    all_records=[]
    with lock(destination/'run.lock'), load_backend(tag) as backend:
        data=engine.train_data(tag,backend)
        e=engine.Learner(tag,backend,mixed=False)
        train.setup(e)
        def load(k):
            path=folder/f'stage-{k}.pt'
            stage=tape['stages'][k-1]
            l.require(l.sha(path)==stage['weights'] and l.read(path.with_suffix('.json'))==stage,
                      'Changed stage weights')
            state=response.load(path)
            l.require(l.digest(response.factor_hashes(state))==stage['factors'],'Changed deployed parameters')
            return state
        previous=load(1)
        for k in range(2,len(data)+1):
            out=destination/f'stage-{k}.json'
            current=load(k)
            item=design[k-1]
            l.require(list(plan.cal[k-1])==item['cal'],'Changed calibration IDs')
            if out.exists():
                rec=l.read(out)
            else:
                e.bank.restore(previous)
                e.stage=k-1
                rec=ar.header(k, item, tape)
                for field in ar.PANELS:
                    rows=[data[k-1][idx] for idx in item[field]]
                    l.require(sum(len(x.target_ids) for x in rows)==rec['tokens'][field],
                              'Unmatched target count')
                    rec[field]=measure(e,rows,current)
            groups, _=ar.check_stage(rec,k,tape,grams,item)
            if not out.exists():
                write(out,rec)
            all_records.append(rec)
            previous=current
            log('alignment',key=key,arm=arm,stage=k,ratios=[q['ratio'] for q in groups],
                errors=[q['error'] for q in groups], signature=sig)
    ar.archive(key,arm,all_records)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('key',choices=['crg','trace'])
    p.add_argument('arm',choices=['ours','projected'])
    run(**vars(p.parse_args()))
