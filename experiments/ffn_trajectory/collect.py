"""Old exit moments and held-in gradient statistics. Only training records enter here."""
import argparse
import time

import torch

from experiments.long_training_retention.catalog import sha, digest, require
from .runtime import Frozen, TAGS, Watch, root, signature, write_json, jsonfile
from . import core


class Collector:
    def __init__(self, layers, channels, width, grad, device):
        self.m = torch.zeros(2,layers,channels,4,4,device=device)
        self.y = torch.zeros(layers,device=device)
        self.g = (torch.zeros(2,layers,4,channels,width,device=device).permute(0,1,3,4,2)
                  if grad else None)
        self.count = 0

    def start(self,b):
        grad = self.g is not None
        self.count += len(b.valid)
        seq = [[] for _ in range(len(self.y))]
        self.missing = set(range(len(seq)))

        def hook(i,d,x,y):
            seq[i].append(x.detach().reshape(-1,x.shape[-1]).index_select(0,b.valid))
            if d != 3:
                return
            det = y.detach().reshape(-1,y.shape[-1]).index_select(0,b.valid)
            self.y[i].add_(det.float().square().sum()/det.shape[-1])
            z = torch.stack(seq[i])
            seq[i].clear()
            self.m[0,i].add_(core.moments(z))
            def shuffled():
                return torch.stack([z[t].index_select(0,b.past[t]) for t in range(3)] + [z[3]])
            self.m[1,i].add_(core.moments(shuffled()))
            if not grad:
                self.missing.remove(i)
                return
            if not y.requires_grad:
                y.requires_grad_(True)
            def back(dy):
                delta = dy.reshape(-1,dy.shape[-1]).index_select(0,b.valid)
                core.accumulate(self.g[0,i],z,delta)
                core.accumulate(self.g[1,i],shuffled(),delta)
                self.missing.remove(i)
            y.register_hook(back)
        return hook

    def check(self):
        require(not self.missing, 'Missing FFN observations')


def measure(net,k,ids,grad):
    obs = Collector(24,5632,2048,grad,'cuda')
    rows = net.examples(k,ids)
    targets = sum(len(r.target_ids) for r in rows)
    total = 0.
    for chunk in net.pieces(rows,calibration=True):
        b = net.batch(chunk,shuffle=True)
        with torch.set_grad_enabled(grad), Watch(net.layers,obs.start(b),4):
            h = net.hidden(b,4)
            if grad:
                ce = net.loss(b,h)
                total += float(ce.detach())
                (ce/targets).backward()
                del ce
            del h
        obs.check()
    require(obs.count == sum(len(row.ids)-1 for row in rows) and torch.isfinite(obs.m).all()
            and torch.isfinite(obs.y).all() and obs.y.min()>0, 'Invalid FFN observations')
    obs.m /= obs.count
    obs.y /= obs.count
    obs.info = dict(rows=len(ids), input=obs.count, targets=targets, ids=digest(ids),
                    mean_ce=total/targets if grad else None)
    return obs


def store(directory, name, payload, fields):
    from experiments.ouro_crg_full_sft.common import atomic
    p = directory/f'{name}.pt'
    with atomic(p) as tmp:
        torch.save(payload,tmp)
    meta = dict(fields, weights=sha(p),version=signature('collect'))
    write_json(p.with_suffix('.json'),meta)
    print(directory.name,name,meta['seconds'],'s',meta['peak_mib'],'MiB',flush=True)


def read(directory,name):
    p = directory/f'{name}.pt'
    meta = jsonfile(p.with_suffix('.json'))
    require(meta['weights']==sha(p) and meta['version']==signature('collect'), 'Changed calibration')
    return torch.load(p,weights_only=True,map_location='cpu'),meta


def history(net,k):
    t = time.monotonic()
    directory = root()/net.tag/'history'
    source = net.activate(k)
    a,b,_ = net.ids[k-1]
    obs = measure(net,k,a+b,False)
    payload = dict(m=obs.m.cpu(),y=obs.y.cpu())
    store(directory,str(k),payload,dict(source=source, train=obs.info, seconds=time.monotonic()-t,
              peak_mib=torch.cuda.max_memory_allocated()//2**20))


def previous(tag,k):
    records = []
    old, y = None, None
    for i in range(1,k):
        rec,meta = read(root()/tag/'history',str(i))
        require(meta['source']['tag']==tag and meta['source']['stage']==i, 'Wrong history')
        if old is None:
            old, y = rec['m'].clone(), rec['y'].clone()
        else:
            old.lerp_(rec['m'],1./i)
            y.lerp_(rec['y'],1./i)
        records.append(digest(meta))
    return old.cuda(), y.sqrt().cuda(), records


def select(net,k):
    t = time.monotonic()
    identity = net.activate(k-1)
    old,scale,history_hashes = previous(net.tag,k)
    a,b,c = net.ids[k-1]
    first = measure(net,k,a,True)
    print(net.tag,k,'A ready',first.info,flush=True)
    second = measure(net,k,b,True)
    ta,tb = first.info['targets'],second.info['targets']
    new = torch.lerp(first.m, second.m,second.count/(first.count+second.count))
    layers = []
    for i in range(len(net.layers)):
        items = {}
        for r,modes in enumerate([['final','mean','trajectory'], ['shuffled']]):
            items.update(core.choose(first.g[r,i],second.g[r,i],ta,tb,
                                     old[r,i],new[r,i],modes))
        layers.append(items)
    choices = {m:{key:torch.stack([x[m][key] for x in layers]).cpu()
                  for key in layers[0][m]} for m in layers[0]}
    payload = dict(choices=choices, scale=scale.cpu())
    meta = dict(source=identity,stage=k, history=history_hashes, a=first.info, b=second.info,
                held=digest(c),held_rows=len(c), peak_mib=torch.cuda.max_memory_allocated()//2**20,
                seconds=time.monotonic()-t)
    store(root()/net.tag/'selection',str(k),payload,meta)


def run(tag,job,stages):
    from experiments.ouro_crg_full_sft.common import lock
    net = Frozen(tag)
    print(tag,'ready',job,stages,flush=True)
    for k in stages:
        j = k if job=='history' else k-1
        require(1<=j<len(net.data),'Invalid stage')
        d = root()/tag/job
        d.mkdir(parents=True,exist_ok=True)
        with lock(d/f'{k}.lock'):
            if (d/f'{k}.json').exists():
                read(d,str(k))
                print('verified',tag,job,k,flush=True)
                continue
            torch.cuda.reset_peak_memory_stats()
            (history if job=='history' else select)(net,k)


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('tag',choices=TAGS)
    p.add_argument('job',choices=('history','selection'))
    p.add_argument('stages',nargs='+',type=int)
    args = p.parse_args()
    run(args.tag,args.job,args.stages)
