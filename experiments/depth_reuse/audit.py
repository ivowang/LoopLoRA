"""Import fully sealed training, response and evaluation logs. Recheck with no GPU or text."""
import argparse
import json
import math
import os
from pathlib import Path

from . import ledger as l, scores as s
from .score_tracking import evaluation
from experiments.long_training_retention.catalog import digest, require, sha

# Prefix of the complete, locally archived CRG InfLoRA journal. The digest of all
# 16,000 rows is in loop_adam/records/inflora-adam.json.gz (training.complete.records).
FIRST_CRG = '5e7132e150cd8dfa0de692e2c72d2739a544e5f286a7fa261bb9c042b5d3aa83'


def decompose(stats):
    """Independently reconstruct the four energies from the small double Gram matrices."""
    r,q = stats['shared'],stats['extra']
    n = r+q
    require(0<=r<=8 and 0<=q<=2 and n>0 and len(stats['input'])==4,'Wrong Gram layout')
    out = stats['output']
    for g in [out,*stats['input']]:
        require(len(g)==n and all(len(row)==n for row in g)
                and all(g[i][i]>=-1.e-8 for i in range(n))
                and all(math.isfinite(v) and math.isclose(v,g[j][i],rel_tol=1.e-6,abs_tol=1.e-7)
                        for i,row in enumerate(g) for j,v in enumerate(row)), 'Invalid response Gram')
    result = []
    for g in stats['input']:
        def energy(ii,jj):
            return math.fsum(out[i][j]*g[i][j] for i in ii for j in jj)
        shared = energy(range(r),range(r))
        extra = energy(range(r,n),range(r,n))
        joint = energy(range(n),range(n))
        cross = joint-shared-extra
        require(min(shared,extra,joint)>=-1.e-9 and
                abs(cross)<=2*math.sqrt(max(shared*extra,0.))+1.e-7, 'Invalid response energies')
        result.append(dict(shared=shared,extra=extra,cross=cross,joint=joint))
    return result


def responses(tape,reports):
    stages = tape['stages']
    cfg = tape['manifest']
    require(len(reports)==len(stages)-1 and cfg['arm'] in l.BRANCH, 'Incomplete response history')
    details = []
    for k,record in enumerate(reports,2):
        row = stages[k-1]
        prev = stages[k-2]
        h = record['history']
        require(h['stage']==k-1 and record['stage']==k and record['source']==sha(l.HERE/'response.py')
                and record['signature']==row['signature']==h['signature']==h['tip']['signature']==digest(cfg)
                and prev['g']<=h['tip']['g']<row['g'] and h['file']==f'moments-{k-1}.pt'
                and s.valid_hash(h['sha']) and s.valid_hash(h['tip']['sha'])
                and record['weights']==row['weights'] and record['factors']==row['factors']
                and record['stats'].keys()==l.PROJECTIONS, 'Unmatched stage or history')
        totals = dict(shared=0.,extra=0.,cross=0.,joint=0.)
        for name,gram in record['stats'].items():
            op = row['opened']
            require(gram['shared']==op['projections'][name]['rank']
                    and gram['extra']==op['branch'][name]['effective_rank'], 'Changed rank split')
            if cfg['arm']=='orthogonal':
                from .roundoff import check
                check(gram)
            else:
                require('roundoff' not in gram, 'Unexpected precision record')
            for d,energies in enumerate(decompose(gram),1):
                if cfg['arm']=='last-call' and d<4:
                    require(energies['extra']==energies['cross']==0.,'Nonzero response at an earlier loop')
                if cfg['arm']=='projected':
                    s0 = energies['shared']
                    require((gram['shared'],gram['extra'])==(8,2)
                            and max(energies['extra'], energies['joint']-s0)<=(.25+1.e-5)*s0+1.e-14,
                            'Committed model violates its per-call response bound')
                details.append(dict(stage=k,layer=name,d=d,**energies))
                for key,value in energies.items():
                    totals[key] += value
        require(all(math.isclose(v,record['totals'][key],rel_tol=1.e-10,abs_tol=1.e-8)
                    for key,v in totals.items()), 'Changed response summary')
    return details


def first_task(key,arm,tape):
    if key=='crg' and arm in l.BRANCH:
        reference = s.blob(l.REPO/'experiments/loop_adam/records/inflora-adam.json.gz')['training']
        require(digest(tape['events'][:1600])==FIRST_CRG and
                tape['stages'][0]['factors']==reference['stages'][0]['factors'],
                'CRG common prefix does not match static InfLoRA')


def cohorts(key,arms):
    """Check the shared entry across separately trained methods and their greedy answers."""
    checked = {}
    for mode in s.intervention.MODES:
        if mode not in arms:
            continue
        require('ours' in arms,'Missing parent arm')
        a,b = arms[mode]['cells'],arms['ours']['cells']
        n = s.same_first(a,b)
        require(a[0]['projection_sha256']==b[0]['projection_sha256'],'Changed first deployed projection')
        checked[mode] = dict(answers=n)
    if key=='trace-native' or 'inflora' not in arms:
        return checked
    for method in sorted(set(arms)&l.BRANCH):
        n = s.same_first(arms['inflora']['cells'],arms[method]['cells'])
        if key=='trace':
            g = l.same_first(arms['inflora']['tape'],arms[method]['tape'])
        else:
            first_task(key,method,arms[method]['tape'])
            g = 1600
        checked[method] = dict(steps=g,answers=n)
    return checked


def tracking(key,arm,tag,cells,binding,folder):
    path = folder/'tracking'/f'{arm}.json'
    require(path.exists(),'Missing API metric check')
    proof = l.read(path)
    extra = {}
    base = None
    if arm in s.intervention.MODES:
        reference = l.load(folder/'ours-scores.json.gz')
        s.verify(key,'ours',reference,root=folder.parent)
        base = reference['scores']['cells']
        extra.update(role='decoder_intervention',parent=reference['scores']['receipt'])
    data = evaluation(tag,arm,cells,base=base)
    series = digest(data)
    sig = digest(dict(project='loora',cohort=key,tag=tag,arm=arm,budget=256000,seed=101,depth=4,
                      series=series,binding=binding,**extra))
    n = sum(len(x) for x in data.values())
    require(proof==dict(name=f'depth-reuse-eval-{key}-{arm}-256k',project='loora',state='FINISHED',
                        signature=sig,series=series,metrics=len(set().union(*data.values())),scalars=n),
            'Evaluation metric audit does not match score cells')
    return n


def forecast_tracking(key,arm,root=l.ROOT):
    """Bind the archived CE measurements to the separately uploaded forecast series."""
    from .score_tracking import build
    require(key in ('crg','trace') and arm in ('forecast','locality'),'Wrong probe protocol')
    path = root/key/'tracking'/f'{arm}.json'
    require(path.is_file(), 'Missing probe receipt')
    name,sig,_,series = build(key,arm)
    tag = l.GROUPS[key][0]
    expected = 18 if arm=='forecast' else 45
    require(set(series)=={f'step-{g}' for g in l.END[tag][:-1]} and
            all(len(r)==expected for r in series.values()), 'Missing probe points')
    scalars = len(series)*expected
    require(l.read(path)==dict(name=name,project='loora',state='FINISHED',signature=sig,series=digest(series),
                              metrics=expected,scalars=scalars), 'Forecast metric audit does not match CE')
    return scalars


def verify(key,arm,root=l.ROOT):
    """Return only complete, source-bound matrices. There is no extrapolated row."""
    require(arm in s.allowed(key), 'Unknown cohort')
    tag,_ = l.GROUPS[key]
    base = root/key
    summary = dict(key=key,tag=tag,arm=arm,examples=256000)
    if key=='crg' and arm in s.FROZEN:
        cells = s.existing(arm)
        count = s.validate(tag,arm,cells)
        binding = s.FROZEN[arm][1]
    else:
        path = base/f'{arm}-scores.json.gz'
        require(path.exists(), 'No complete evaluation')
        record = l.load(path)
        count = s.verify(key,arm,record,root=root)
        data = record['scores']
        cells = data['cells']
        binding = data['receipt']
        if arm in l.ARMS:
            tape = l.load(base/f'{arm}-training.json.gz')
            summary.update(l.verify(key,arm,tape))
            first_task(key,arm,tape)
            require(tape['manifest']==record['manifest'] and tape['stages']==data['stages'],
                    'Training and inference used different checkpoints')
            summary.update(tape=tape)
            if arm in l.BRANCH:
                rec = l.load(base/f'{arm}-response.json.gz')
                summary.update(response=responses(tape,rec))
    if key=='trace' and arm in ('orthogonal','last-call') and (base/f'{arm}-restart.json.gz').exists():
        from . import restart_check
        summary['repeat'] = restart_check.bound(arm,data,l.load(base/f'{arm}-restart.json.gz'))
    synced = tracking(key,arm,tag,cells,binding,base)
    return dict(summary,count=count,cells=cells,scores_synced=synced)


def archive(key,arm,part):
    tag,packed = l.GROUPS[key]
    require(arm in s.allowed(key) and not (key=='crg' and arm in s.FROZEN), 'Wrong local run')
    root = Path(os.environ['DEPTH_REUSE_ROOT'])
    require(('packed' in root.resolve().name)==packed, 'Wrong experiment root')
    if part in ('train','all') and arm in l.ARMS:
        metric = l.archive(key,arm,root)
        tape = l.load(l.ROOT/key/f'{arm}-training.json.gz')
        first_task(key,arm,tape)
        print(key,arm,'training',metric)
        if arm in l.BRANCH:
            location = root/tag/'256000'/'response'/arm
            rows = [l.read(location/f'stage-{k}.json') for k in range(2,len(l.TASKS[tag])+1)]
            print(key,arm,'responses',len(responses(tape,rows)))
            l.store(l.ROOT/key/f'{arm}-response.json.gz',rows)
    if part in ('eval','all'):
        print(key,arm,'generations',s.archive(key,arm,root))


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('key',choices=list(l.GROUPS))
    p.add_argument('arm')
    p.add_argument('--archive',choices=['train','eval','all'])
    args=p.parse_args()
    if args.archive:
        archive(args.key,args.arm,args.archive)
    else:
        item = verify(args.key,args.arm)
        print(json.dumps({k:v for k,v in item.items() if k not in ('tape','response','cells')}))
