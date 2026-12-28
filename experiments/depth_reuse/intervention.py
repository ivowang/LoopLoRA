"""Two fixed decoder-only interventions. No new optimizer or changed training stream."""
import argparse
import math
import os
from pathlib import Path
from tempfile import TemporaryDirectory

from experiments.long_training_retention.catalog import digest,require,sha
from . import ledger as l

MODES = ('current-off','bounded')


def limit(item):
    """Largest rho with E_e rho² + E_cross rho <= E_shared / 4."""
    a,b,x,total = (item[k] for k in ('shared','extra','cross','joint'))
    require(all(math.isfinite(v) for v in (a,b,x,total)) and min(a,b,total)>=0
            and math.isclose(a+b+x,total,abs_tol=1.e-8,rel_tol=1.e-10)
            and abs(x)<=2*math.sqrt(a*b)+1.e-8, 'Invalid measured energies')
    cap = a/4.
    if b+x<=cap:
        return 1.
    require(b>0.,'Missing additional direction')
    root = math.sqrt(x*x+4*b*cap)
    rho = 2*cap/(root+x) if x>0. else (root-x)/(2*b)
    require(0<=rho<=1. and math.isclose(b*rho*rho+x*rho,cap,abs_tol=1.e-8,rel_tol=1.e-9),
            'Bad response limit')
    return rho


def scales(mode,k,coefficients):
    require(mode in MODES and 1<=k<=len(coefficients) and coefficients[0]==1.,'Invalid cutoff')
    if mode=='current-off':
        return [1.] if k==1 else [1.]*(k-1)+[0.]
    return list(coefficients[:k])


def scale_model(state,stages,coefficients):
    """Clone the output factors before modifying them. Keep the original depth axis, even at zero."""
    require(len(stages)==len(coefficients)>0 and coefficients[0]==1. and all(0<=x<=1. for x in coefficients),
            'Invalid stage coefficients')
    out = {}
    for name,layer in state.items():
        require(len(layer['updates'])==len(stages) and layer['subspace'] is None, 'Invalid prefix')
        updates = []
        for k,((a,b),row,rho) in enumerate(zip(layer['updates'],stages,coefficients,strict=True),1):
            op = row['opened']
            r = op['projections'][name]['rank']
            q = op['branch'][name]['effective_rank'] if k>1 else 0
            require(row['stage']==k and a.shape[-2]==b.shape[1]==r+q and b.shape[0]==a.shape[-1]
                    and ((k==1 and a.ndim==2) or (k>1 and a.ndim==3 and a.shape[0]==4)),
                    'Unexpected shared and depth-specific rank')
            target = b.clone()
            if q:
                target[:,r:].mul_(rho)
            updates.append((a,target))
        out[name] = dict(subspace=None,updates=updates)
    return out


def design(key,mode,root=l.ROOT):
    require(mode in MODES and key in ('crg','trace'),'No intervention outside primary cohort')
    from .audit import responses
    tape = l.load(root/key/'ours-training.json.gz')
    records = l.load(root/key/'ours-response.json.gz')
    l.verify(key,'ours',tape)
    responses(tape,records)
    tag,packed = l.GROUPS[key]
    factors = [1.] + [limit(r['totals']) for r in records]
    cfg = dict(arm=mode,tag=tag,seed=101,budget=256000,schedule=l.SCHEDULE[tag],depth=4,clock='stage',
               training='decoder_intervention',compute='packed' if packed else 'native',
               method=sha(__file__),parent=digest(tape['manifest']),
               checkpoints=[row['weights'] for row in tape['stages']],response=digest(records),
               coefficients=[scales(mode,k,factors) for k in range(1,len(factors)+1)])
    return tape,cfg


def prove(stages,parent,coefficients,evidence):
    require(len(stages)==len(parent)==len(coefficients)==len(evidence), 'Missing weight evidence')
    for k,(r,orig,co,c) in enumerate(zip(stages,parent,coefficients,evidence,strict=True),1):
        require(c==dict(stage=k,source=orig['weights'],factors=r['factors'],weights=r['weights'])
                and r['stage']==orig['stage']==k and len(co)==k,
                'Unverified factor or weight receipt')
        if min(co)==1.:
            require(r['factors']==orig['factors'],'A unit coefficient changed a projection')
        elif min(co)<1.-1.e-6:
            require(r['factors']!=orig['factors'] and r['weights']!=orig['weights'],
                    'Unexpectedly unchanged extra branch')


def run(key,mode,*,verify_only=False,source=None):
    import torch
    from . import response,evaluate
    from experiments.loop_correction.train import write
    tag,packed = l.GROUPS[key]
    root = Path(source or os.environ['DEPTH_REUSE_ROOT']).resolve()
    require(('packed' in root.name)==packed,'Wrong source cohort')
    parent = root/tag/'256000'/'ours'
    folder = parent.parent/mode
    tape,cfg = design(key,mode)
    sig = digest(cfg)
    expected,cuts = evaluate.course(tag,mode,256000)
    require(l.read(parent/'manifest.json')==tape['manifest'] and folder.resolve()==folder,
            'Different training manifest')
    exists = folder.exists()
    evidence = []
    require(exists or not verify_only,'No diagnostic weights to verify')
    if exists:
        require(l.read(folder/'manifest.json')==cfg,'Changed intervention')
    with TemporaryDirectory(prefix='.derived-',dir=folder.parent) as td:
        tmp = Path(td)
        write(tmp/'manifest.json',cfg)
        for k,cut in cuts.items():
            row = tape['stages'][k-1]
            model = parent/f'stage-{k}.pt'
            require(sha(model)==row['weights'] and row==l.read(model.with_suffix('.json')),
                    'Incorrect original weight')
            weights = response.load(model)
            coefficients = cfg['coefficients'][k-1]
            view = scale_model(weights,tape['stages'][:k],coefficients)
            h = digest(response.factor_hashes(view))
            require(k>1 or h==row['factors'],'First task affected')
            if exists:
                info = evaluate.stage(folder,expected,cuts,k)
                state = response.load(folder/model.name)
                require(info['factors']==h==digest(response.factor_hashes(state))
                        and info['parent']==row['weights'] and info['coefficients']==coefficients,
                        'Existing intervention differs')
                evidence.append(dict(stage=k,source=row['weights'],factors=h,weights=info['weights']))
                continue
            path = tmp/model.name
            torch.save(view,path)
            info = dict(cut,stage=k,signature=sig,weights=sha(path),factors=h,coefficients=coefficients,
                        optimizer_step=row['optimizer_step'],optimizer_step_source='parent',
                        parent=row['weights'],training=cfg['training'])
            write(path.with_suffix('.json'),info)
            require(digest(response.factor_hashes(response.load(path)))==h,'Changed exported projection')
        if not exists:
            write(tmp/'tip.json',dict(signature=sig,g=tape['complete']['g'],source='parent'))
            for k in cuts:
                evaluate.stage(tmp,expected,cuts,k)
            tmp.rename(folder)
    if exists:
        entries = [l.read(folder/f'stage-{k}.json') for k in cuts]
        prove(entries,tape['stages'],cfg['coefficients'],evidence)
    if verify_only:
        return evidence
    print(key,mode,'scales',cfg['coefficients'][-1])


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('key',choices=['crg','trace'])
    p.add_argument('mode',choices=MODES)
    run(**vars(p.parse_args()))
