"""Verify only committed prefixes. A standalone file without a valid successor is ignored."""
import math
from functools import lru_cache
from experiments.ouro_crg_full_sft.common import digest, read, sha
from .protocol import HERE, budget, check, lengths, plan, root, settings


def directory(tag, arm):
    return root()/'training'/tag/arm


@lru_cache(maxsize=3)
def prepared(tag, arm):
    return plan(tag,arm), lengths(tag)


def chain(tag, arm, *, recovery=False, tensors=False):
    """Check all links, per-update inputs, immutable previous branches and requested final tensors."""
    home = directory(tag,arm)
    if not (home/'latest.json').exists():
        return {}
    p, lens = prepared(tag, arm)
    latest = read(home/'latest.json')
    spec = read(home/'manifest.json')
    model,bench,tasks,depth = settings(tag)
    identity = digest(spec)
    check(spec['tag']==tag and spec['arm']==arm and spec['schedule']==p.key
          and spec['seed']==101 and spec['lr']==.0003 and spec['rank']==8 and spec['depth']==depth
          and spec['total']==len(p.batches) and latest['signature']==identity, "Identity")
    check(all(sha(HERE/(name+'.py'))==key for name,key in spec['code'].items()),"Source drift")
    points = {}
    parent, closed = identity, []
    g = on = nt = prev = 0
    last = None
    for f in sorted((home/'records').glob('*.json')):
        if int(f.stem)>latest['step']:
            continue
        r = read(f)
        check(r['parent']==parent and r['signature']==identity and r['updates'] and
              r['tag']==tag and r['arm']==arm and r['gpu'] in ('4','5','6','7'), f"Broken link at {f}")
        for u in r['updates']:
            g+=1
            group = p.batches[g-1]
            check(u['g']==g and u['batch']==digest(group) and
                  sum(lens[t][j][1] for t,j in group)==u['tokens'], f"Schedule drift at {g}")
            check(all(math.isfinite(u[k]) and u[k]>=0 for k in ('ce','norm','reg')) and
                  (len(closed)>0 or u['reg']==0.) and 1<=u['micro']<=len(group), f"Loss at {g}")
            check((u['init'] is not None)==(g==prev+1),f"Activation at {g}")
            if g==1:
                check(u['init']==read(root()/'preflight'/tag/'mixed.json')['initial'],"Initial model")
            on += len(group)
            nt += u['tokens']
            if g in p.ends or g in p.outputs:
                check(g==r['step'],"Missing observation")
        check(g==int(f.stem)==r['step'] and nt==r['tokens'] and on==r['examples'] and
              r['stage']==len(closed)+1==len(r['branches']) and closed==r['branches'][:len(closed)]
              and r['optimizer_step']==g-prev, f"State at {g}")
        c = r['calibration']
        check((c is not None)==(g in p.ends), "Calibration boundary")
        if c:
            k = len(closed)
            ix = p.cal[k]
            expected = sum(lens[k][i][1] for i in ix)
            passes = {'2':2,'3':2,'4':2} if depth==4 else {'2':3,'3':3}
            check(c['indices']==ix and c['task']==tasks[k] and c['rank']==24 and c['rows']==len(ix)
                  and c['micro']==math.ceil(len(ix)/(4 if depth==4 else 1))
                  and c['tokens']==expected and c['readout_passes']==passes and
                  c['tokens_by_depth']=={d:v*expected for d,v in passes.items()} and
                  0 <= c['captured_trace_sum'] <= c['trace_sum']*1.00001, "Fisher summary")
            prev = g
            closed = r['branches']
        check((r['model'] is not None)==(g in p.outputs), "Unexpected checkpoint")
        if g in p.outputs:
            n = p.outputs[g]
            path = home/'models'/f'{n}.pt'
            check(on==n and nt==int(budget(tag,n)['target_tokens_per_arm']) and sha(path)==r['model'],
                  f"Model or budget at {g}")
            if tensors:
                import torch
                from .engine import hashes
                check(hashes(torch.load(path,weights_only=True,map_location='cpu'))==r['branches'],"Export")
            points[n] = r
        last, parent = r, sha(f)
    check(last and g==latest['step'] and parent==latest['record'] and
          last['restart']==latest['sha256'],"Last receipt")
    if recovery:
        import torch
        from .engine import hashes
        pth = home/'resume'/f'{g:06}.pt'
        check(sha(pth)==latest['sha256'],"Recovery integrity")
        s = torch.load(pth,map_location="cpu",weights_only=True)
        check(s['step']==g and s['signature']==identity and s['stage']==last['stage']
              and hashes(s['weights'])==last['branches'],"Recovery version")
        check(all(len(h)==len(closed) and all(c.shape[1]==24 and torch.isfinite(c).all() for c in h)
                  for h in s['history']),"Fisher history")
        if g in p.ends:
            check(s['optimizer'] is None,"Committed branch still training")
        else:
            state = s['optimizer']['state']
            check(len(state)==(96 if depth==4 else 48) and all(int(v['step'])==g-prev
                  and all(torch.isfinite(v[k]).all() for k in ('exp_avg','exp_avg_sq')) for v in state.values()),
                  "Optimizer state")
    return points
