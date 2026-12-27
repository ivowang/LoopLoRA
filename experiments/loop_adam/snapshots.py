"""Collect the fixed 27 frozen states per loop run, without touching training files."""
import argparse
import hashlib
import json
import time
import torch

from experiments.loop_correction.train import digest,sha,write
from .train import root


def steps():
    return [1600*i+j for i in range(1,10) for j in (400,800,1200)]


def _digest(value):
    h=hashlib.sha256()
    def feed(x):
        if torch.is_tensor(x):
            h.update(str((x.shape,x.dtype)).encode())
            if x.numel():
                h.update(memoryview(x.contiguous().numpy()).cast('B'))
        elif isinstance(x,dict):
            for k in sorted(x):
                feed(k)
                feed(x[k])
        else:
            h.update(str((type(x),x)).encode())
    feed(value)
    return h.hexdigest()


def _seal(path,obj):
    tmp=path.with_suffix('.part')
    torch.save(obj,tmp)
    tmp.replace(path)
    return sha(path)


def persist(dest,payload):
    g=payload['g']
    step=g//1600+1
    sig=payload['signature']
    native=dict(payload['native'])
    custom=dict(payload['custom'])
    shared=dict(history=custom.pop('history'),memory=native.pop('memory'),signature=sig)
    if g not in steps() or shared['history']['count']!=step-1:
        raise ValueError('Unexpected state or historical coverage')
    dest.mkdir(exist_ok=True,parents=True)
    history=dest/f'history-{step}.pt'
    history_hash=_digest(shared)
    hrec=history.with_suffix('.json')
    if hrec.exists():
        meta=json.loads(hrec.read_text())
        if meta['signature']!=sig or meta['content']!=history_hash or not history.is_file():
            raise ValueError('History changed during stage')
        hs=meta['sha']
    else:
        hs=_seal(history,shared)
        write(hrec,dict(sha=hs,signature=sig,content=history_hash))
    state=dest/f'state-{g}.pt'
    s=_seal(state,dict(native=native,custom=custom,g=g,signature=sig))
    write(state.with_suffix('.json'),dict(g=g,sha=s,signature=sig,shared=hs,source=payload.get('records')))


def restore(dest,g,sig):
    path=dest/f'state-{g}.pt'
    hp=dest/f'history-{g//1600+1}.pt'
    rec=json.loads(path.with_suffix('.json').read_text())
    if (g not in steps() or rec['g']!=g or rec['signature']!=sig or sha(path)!=rec['sha']
            or sha(hp)!=rec['shared']):
        raise ValueError('Snapshot or shared history mismatch')
    snap=torch.load(path,weights_only=True,map_location='cpu')
    hist=torch.load(hp,weights_only=True,map_location='cpu')
    if snap['g']!=g or snap['signature']!=sig or hist['signature']!=sig or hist['history']['count']!=g//1600:
        raise ValueError('Different host or history span')
    snap['native']['memory']=hist['memory']
    snap['custom']['history']=hist['history']
    return snap


def collect(arm):
    source=root()/arm
    dest=root()/'snapshots'/arm
    cfg=json.loads((source/'manifest.json').read_text())
    sig=digest(cfg)
    if cfg['arm']!=arm or cfg['mode']!='loop' or cfg['budget']!=256000:
        raise ValueError('Expected a loop trajectory')
    for g in steps():
        record=dest/f'state-{g}.json'
        if record.exists():
            if json.loads(record.read_text())['signature']!=sig:
                raise ValueError('Stale snapshot')
            continue
        while not (source/'tip.json').exists() or json.loads((source/'tip.json').read_text())['g']<g:
            time.sleep(15)
        path=source/f'restart-{g:06}.pt'
        tip=json.loads((source/'tip.json').read_text())
        if tip['signature']!=sig or (tip['g']==g and tip['sha']!=sha(path)):
            raise ValueError('Uncommitted snapshot')
        snap=torch.load(path,map_location='cpu',weights_only=True,mmap=True)
        if snap['signature']!=sig or snap['g']!=g:
            raise ValueError('Wrong training checkpoint')
        persist(dest,snap)
        del snap
        print(record,flush=True)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('arm',choices=['lora-loop','inflora-loop'])
    collect(cli.parse_args().arm)
