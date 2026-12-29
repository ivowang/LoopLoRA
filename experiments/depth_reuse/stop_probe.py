"""One-stage-only rank-two switches for the two supplementary TRACE runs.

The original training and vLLM drivers are immutable. Never feed the switched
model back into training or treat the sequence of switches as a CL trajectory.
"""
import argparse
import math
import os
from pathlib import Path
from statistics import fmean
from tempfile import TemporaryDirectory

from . import intervention as iv, ledger as l, scores as s
from .ledger import digest, require, sha

TAG = 'ouro-trace'
PROBES = ('last-call-off', 'orthogonal-off')


def parent(probe):
    require(probe in PROBES, 'Unknown supplementary current-off switch')
    return probe.removesuffix('-off')


def coefficients(k):
    return iv.scales('current-off', k, [1.] * k)


def compare(source, view, stages):
    """Independently check each tensor, including the inactive first three loops."""
    import torch
    require(source.keys()==view.keys() and len(stages)>0, 'Changed projection list')
    for key, layer in source.items():
        src, dest = layer['updates'], view[key]['updates']
        require(layer['subspace'] is view[key]['subspace'] is None and
                len(src)==len(dest)==len(stages), 'Wrong parent prefix')
        for i, ((a,b),(x,y)) in enumerate(zip(src,dest,strict=True),1):
            require(torch.equal(a,x) and b.shape==y.shape and a.dtype==x.dtype and b.dtype==y.dtype,
                    'Changed inputs or output dimensions')
            if i<len(stages) or i==1:
                require(torch.equal(b,y), 'Changed earlier commit or first task')
            else:
                op = stages[-1]['opened']
                r = op['projections'][key]['rank']
                q = op['branch'][key]['effective_rank']
                require(r+q==b.shape[1] and torch.equal(b[:,:r],y[:,:r]) and
                        torch.count_nonzero(y[:,r:]).item()==0, 'Wrong output columns removed')


def mask(source, stages):
    view = iv.scale_model(source, stages, coefficients(len(stages)))
    compare(source,view,stages)
    return view


def design(probe, root=l.ROOT):
    arm = parent(probe)
    tape = l.load(root/'trace'/f'{arm}-training.json.gz')
    record = l.load(root/'trace'/f'{arm}-scores.json.gz')
    l.verify('trace',arm,tape)
    s.verify('trace',arm,record,root=root)
    base = record['scores']
    require(tape['manifest']==record['manifest'] and base['stages']==tape['stages'],
            'Original decode used different checkpoints')
    cfg = {k:base[k] for k in ('tag','budget','schedule','depth','seed')}
    cfg.update(arm=probe, clock='stage', compute='packed', training='decoder_intervention',
               method=sha(__file__), switch=sha(iv.__file__), parent=base['receipt'],
               original=arm, coefficients=[coefficients(i) for i in range(1,9)])
    return cfg,base


def meta(cfg, row, weights, factors):
    return dict({j:row[j] for j in ('stage','g','examples','tokens','optimizer_step')},
                signature=digest(cfg), parent=row['weights'], factors=factors, weights=weights,
                coefficients=cfg['coefficients'][row['stage']-1],training=cfg['training'])


def derive(probe, source, *, verify_only=False):
    import torch
    from experiments.loop_correction.train import write
    from . import response
    cfg,base = design(probe)
    require('packed' in source.name, 'Expected the packed training root')
    origin = source/TAG/'256000'/parent(probe)
    target = origin.parent/probe
    require(target.resolve()==target and (target.exists() or not verify_only), 'Invalid switch directory')
    present = target.exists()
    evidence = []
    with TemporaryDirectory(prefix='.current-off-',dir=origin.parent) as td:
        folder = target if present else Path(td)
        tip = dict(signature=digest(cfg),g=l.STEPS[TAG],source='parent')
        for name,record in [('manifest',cfg),('tip',tip)]:
            file = folder/f'{name}.json'
            if not present:
                write(file,record)
            require(l.read(file)==record,'Unexpected derived protocol')
        for k,row in enumerate(base['stages'],1):
            path = origin/f'stage-{k}.pt'
            require(row==l.read(path.with_suffix('.json')) and sha(path)==row['weights'],
                    'Different parent checkpoint')
            state = response.load(path)
            require(digest(response.factor_hashes(state))==row['factors'], 'Changed source factors')
            stages = base['stages'][:k]
            out = folder/path.name
            if not present:
                torch.save(mask(state,stages),out)
            actual = response.load(out)
            compare(state,actual,stages)
            info = meta(cfg,row,sha(out),digest(response.factor_hashes(actual)))
            if not present:
                write(out.with_suffix('.json'),info)
            require(l.read(out.with_suffix('.json'))==info,'Changed switch metadata')
            evidence.append(dict(stage=k,source=row['weights'],factors=info['factors'],weights=info['weights']))
            del state,actual
        if not present:
            folder.rename(target)
    return evidence


def stops(on, off):
    """Sum paired score differences. The categories are defined by both generations."""
    require(all(on[k]==off[k] for k in ('task','position','k','item_ids','rows'))
            and on['task']=='MeetingBank' and on['position']==3, 'Unpaired summary rows')
    n = on['rows']
    for row in (on,off):
        require(len(row['item_ids'])==len(row['tokens'])==len(row['length'])==len(row['values'])==n
                and math.isclose(100*row['score'], fmean(row['values']), abs_tol=1.e-9)
                and all(t!=1 or (flag==0 and v==0.) for t,flag,v in
                        zip(row['tokens'],row['length'],row['values'],strict=True)), 'Invalid stop score')
    active = {i for i,x in enumerate(on['tokens']) if x==1}
    inactive = {i for i,x in enumerate(off['tokens']) if x==1}
    diffs = [x-y for x,y in zip(on['values'],off['values'],strict=True)]
    union = active | inactive
    def contribution(ids):
        return math.fsum(diffs[i] for i in ids)/n
    return dict(on=len(active),off=len(inactive),both=len(active & inactive),
                only_on=len(active-inactive),only_off=len(inactive-active),neither=n-len(union),
                stop_effect=contribution(union),other_effect=contribution(set(range(n))-union),
                effect=fmean(diffs))


def verify(probe, proof, root=l.ROOT):
    """Verify the full vLLM panel, not just the task where the effect was noticed."""
    cfg,base = design(probe,root)
    data = proof['scores']
    require(proof['manifest']==cfg and data['arm']==probe and data['complete'] is True
            and all(data[k]==base[k] for k in ('tag','tasks','reference','schedule','budget','depth',
                                               'seed','driver','decoder'))
            and data['receipt']==digest({k:v for k,v in data.items() if k!='receipt'}),
            'Different switch driver, weights or panel')
    iv.prove(data['stages'],base['stages'],cfg['coefficients'],proof['verified_factors'])
    for row,orig in zip(data['stages'],base['stages'],strict=True):
        require(row==meta(cfg,orig,row['weights'],row['factors'])
                and all(s.valid_hash(row[k]) for k in ('factors','weights')), 'Wrong switched checkpoint')
    require(s.validate(TAG,probe,data['cells'])==13464, 'Incomplete TRACE score panel')
    s.same_first(data['cells'],base['cells'])
    for cell,orig in zip(data['cells'],base['cells'],strict=True):
        k = cell['k']
        row = data['stages'][k-1]
        require(all(cell[f]==orig[f] for f in ('k','position','task','prompts','seed','budget','depth',
                 'tag','ids','item_ids','cluster','engine','kind','schedule','rows','decoder','cap'))
                and cell['method']==probe and cell['signature']==row['signature']
                and cell['checkpoint']==digest(row) and cell['model']==row['weights']
                and cell['receipt']!=orig['receipt'] and s.valid_hash(cell['receipt'])
                and (cell['projection_sha256']==orig['projection_sha256'])==(k==1)
                and (k!=1 or cell['rows_sha256']==orig['rows_sha256']), 'Changed switch or pairing')
        if cell['task']=='MeetingBank' and k>=3:
            stops(orig,cell)
    return base,data


def archive(probe, source):
    folder = source/TAG/'256000'/probe
    proof = dict(manifest=l.read(folder/'manifest.json'), scores=s.blob(folder/'records.json.gz'),
                 verified_factors=derive(probe,source,verify_only=True))
    base,data = verify(probe,proof)
    for r in data['cells']:
        sub = folder/'eval'/f"stage-{r['k']}"
        for suffix,keyname in (('.json','receipt'),('.jsonl.gz','sha256')):
            require(sha(sub/(r['task']+suffix))==r[keyname], 'Changed raw generation')
    l.store(l.ROOT/'trace'/f'{probe}-scores.json.gz',proof)
    return data['receipt']


def series(probe, root=l.ROOT):
    base,data = verify(probe,l.load(root/'trace'/f'{probe}-scores.json.gz'),root)
    stats = {}
    for k in range(1,9):
        on,off = [[r for r in src['cells'] if r['k']==k] for src in (base,data)]
        fields = {'task/'+r['task']:100*r['score'] for r in off}
        effects = [100*(a['score']-b['score']) for a,b in zip(on,off,strict=True)]
        fields['effect/current'] = effects[k-1]
        if k>1:
            fields['effect/old'] = fmean(effects[:k-1])
        if k>=3:
            fields.update({'meeting/'+key:val for key,val in stops(on[2],off[2]).items()})
        stats[f'step-{l.END[TAG][k-1]}'] = fields
    return stats,digest(dict(original=base['receipt'],switch=data['receipt']))


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('probe',choices=PROBES)
    parser.add_argument('action',choices=('prepare','archive'))
    args = parser.parse_args()
    src = Path(os.environ['DEPTH_REUSE_ROOT']).resolve()
    if args.action=='prepare':
        print(args.probe,'verified',len(derive(args.probe,src)),'prefixes')
    else:
        print(args.probe,'archived',archive(args.probe,src))
