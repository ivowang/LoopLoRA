"""Observe the committed update on training-only historical input moments.

This is a read-only consumer of sealed stage / restart artifacts. It runs
beside training because full per-layer moments rotate after two boundaries.
"""
import argparse
import hashlib
import json
from pathlib import Path
import os
import time

import torch

from experiments.long_training_retention.catalog import digest, sha, require
from experiments.loop_correction.train import write
from . import evaluate


def project(a, b, cov, shared, extra):
    width = b.shape[0]
    rank = shared + extra
    require(0 <= shared <= 8 and 0 <= extra <= 2 and a.shape == (4, rank, width)
            and b.shape == (width, rank) and cov.shape == (4, width, width), 'Invalid factor shapes')
    require(torch.equal(a[:, :shared], a[0:1, :shared].expand(4, -1, -1)), 'Inconsistent shared basis')
    a, b = a.double(), b.double()
    return dict(shared=shared, extra=extra, input=(a @ cov.double() @ a.mT).tolist(),
                output=(b.T @ b).tolist())


def values(sig):
    """E[||BAx + CRx||^2] from small input and output Gram matrices."""
    shared, extra = sig['shared'], sig['extra']
    n = shared + extra
    require(0 <= shared <= 8 and 0 <= extra <= 2, 'Wrong effective rank')
    cov = torch.tensor(sig['input'], dtype=torch.float64).reshape(4, n, n)
    out = torch.tensor(sig['output'], dtype=torch.float64).reshape(n, n)
    for gram in (cov, out):
        require(torch.isfinite(gram).all() and torch.allclose(gram, gram.mT, atol=1.e-7, rtol=1.e-6),
                'Invalid projected Gram matrix')
        if n:
            require(torch.linalg.eigvalsh(gram).amin() >= -1.e-6 * gram.abs().amax(),
                    'Indefinite projected Gram matrix')
    vals = []
    for v in cov * out:
        x = float(v[:shared,:shared].sum())
        y = float(v[shared:,shared:].sum())
        t = float(v.sum())
        require(min(x,y,t) >= -1.e-8 * max(x,y,t,1.), 'Negative energy')
        vals.append(dict(shared=x, extra=y, joint=t, cross=t-x-y))
    return vals


def load(path):
    return torch.load(path, map_location='cpu', weights_only=True, mmap=True)


def read(path):
    return json.loads(path.read_text())


def receipt(folder, sig, k, boundary):
    tip = read(folder/'tip.json')
    path = folder / tip['file']
    require(tip['g'] >= boundary and tip['signature']==sig and path.name==f"restart-{tip['g']:06}.pt"
            and sha(path) == tip['sha'], 'Bad restart')
    data = load(path)
    entry = data['moments']
    require(data['signature']==sig and data['g']==tip['g'] and entry['stage']==k
            and entry['file']==f'moments-{k}.pt', 'Wrong historical statistics')
    return dict(entry, tip=tip, signature=sig)


def factor_hashes(state):
    """Hash inference factor pairs in chronological order, including the depth axis."""
    out = {}
    for name, layer in state.items():
        require(layer['subspace'] is None and layer['updates'], 'Expected pure inference factors')
        out[name] = []
        for a,b in layer['updates']:
            require(a.ndim in (2,3) and (a.ndim==2 or a.shape[0]==4)
                    and b.shape==(a.shape[-1],a.shape[-2]) and 0<a.shape[-2]<=10
                    and a.dtype==b.dtype==torch.float32 and torch.isfinite(a).all()
                    and torch.isfinite(b).all(), 'Invalid Q/V factors')
            out[name].append([hashlib.sha256(t.detach().cpu().contiguous().numpy().tobytes()).hexdigest()
                              for t in (a,b)])
    return out


def compress(folder, cfg, k, rec, stage):

    sig = digest(cfg)
    require(rec['stage'] == k-1 and rec['signature'] == sig and stage['stage']==k
            and stage['signature']==sig, 'Mismatched stage pair')
    source = folder / rec['file']
    require(source.name==f'moments-{k-1}.pt' and sha(source)==rec['sha'], 'Changed moment file')
    history = load(source)
    state = load(folder/f'stage-{k}.pt')
    require(history['stage']==k-1 and history['signature']==sig and len(state)==48
            and history['layers'].keys()==state.keys()
            and digest(factor_hashes(state))==stage['factors'], 'Mismatched state')
    active = stage['opened']
    stats = {}
    totals = dict(shared=0.,extra=0.,joint=0.,cross=0.)
    for name,layer in state.items():
        require(len(layer['updates'])==k, 'Incomplete update history')
        a, b = layer['updates'][-1]
        p, q = active['projections'][name]['rank'], active['branch'][name]['effective_rank']
        small = project(a, b, history['layers'][name], p, q)
        if cfg['arm']=='tied':
            require(torch.equal(a, a[:1].expand(4,-1,-1)), 'Tied basis differs between calls')
        for row in values(small):
            for metric in totals:
                totals[metric] += row[metric]
        stats[name] = small
    return dict(stage=k, source=sha(__file__), history=rec, factors=stage['factors'],
                signature=sig, weights=stage['weights'], stats=stats, totals=totals)


def run(tag,arm,budget=256000,follow=False):
    from experiments.ouro_crg_full_sft.common import lock
    path = Path(os.environ['DEPTH_REUSE_ROOT'])/tag/str(budget)
    folder, out = path/arm, path/'response'/arm
    cfg = read(folder/'manifest.json')
    expected,cuts = evaluate.course(tag,arm,budget)
    require(all(cfg.get(key)==value for key,value in expected.items()), 'Changed cohort')
    sig = digest(cfg)
    with lock(out/'consumer.lock'):
        for k in range(2,len(cuts)+1):
            prev = cuts[k-1]['g']
            recpath, target = out/f'moment-{k-1}.json', out/f'stage-{k}.json'
            while not target.exists():
                tip = read(folder/'tip.json') if (folder/'tip.json').exists() else None
                g = tip['g'] if tip else 0
                if g>=prev and not recpath.exists():
                    rec = receipt(folder,sig,k-1,prev)
                    write(recpath,rec)
                    print('Bound moments',k-1,rec['sha'])
                if g>=cuts[k]['g']:
                    info = evaluate.stage(folder,expected,cuts,k)
                    item = compress(folder,cfg,k,read(recpath),info)
                    write(target,item)
                    print('Measured update',k,item['totals'])
                    break
                if not follow:
                    return
                if (folder/'complete.json').exists() and read(folder/'tip.json')['g']<cuts[k]['g']:
                    raise ValueError('Incomplete training stream')
                time.sleep(20)
            done = read(target)
            require(done['signature']==sig and done['stage']==k and done['source']==sha(__file__),
                    'Changed consumer or output')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('tag', choices=['ouro-crg','ouro-trace'])
    p.add_argument('arm',choices=['ours','pooled','tied'])
    p.add_argument('--budget', type=int, default=256000,choices=[256000])
    p.add_argument('--follow',action='store_true')
    run(**vars(p.parse_args()))
