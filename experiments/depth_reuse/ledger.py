"""Rebuild the frozen ID stream and audit local training from text-free CPU records."""
from functools import lru_cache
import gzip
import json
import math
from random import Random

from experiments.long_training_retention.catalog import digest, require, sha
from .forecast_report import REPO, TASKS, SCHEDULE, PROJECTIONS

HERE = REPO/'experiments/depth_reuse'
ROOT = HERE/'records'
SOURCE = '56da0881bb3b1119746452cff5ddea658d1acd22'
DEPENDENCIES = {
    'ouro-crg':'5b38b23fea91a7021f55795eb84e3b419218aba499539521e9dff9946b80a18b',
    'ouro-trace':'13a0e80c97bc3a5930b799af5d9d198ebaf3d19af568378250afa1e42af55bca',
}
PACKED = '2d1757c8a9ad35ba480b3119109c9bae8bb3b64284c82f515e54c4b8103afceb'
STEPS = {'ouro-crg':16000,'ouro-trace':16163}
TARGETS = {'ouro-crg':4616784,'ouro-trace':15981753}
END = {'ouro-crg':list(range(1600,16001,1600)), 'ouro-trace':[2291,4583,6875,9167,11460,11829,13870,16163]}
GROUPS = {'crg':('ouro-crg',False), 'trace':('ouro-trace',True), 'trace-native':('ouro-trace',False)}
BRANCH = {'ours','tied','pooled','projected','orthogonal','last-call'}
ARMS = BRANCH|{'lora','inflora','r10'}
BASE_FILES = ('experiments/depth_reuse/train.py','experiments/loop_adam/train.py',
              'experiments/lgr/train.py','experiments/loop_correction/train.py',
              'experiments/loop_correction/prefix.py','experiments/loop_correction/learn.py',
              'looplora/inflora_layer.py','looplora/inflora.py','looplora/training.py','looplora/backends.py')


def read(path):
    return json.loads(path.read_bytes())


def gz(text):
    return gzip.compress(text.encode(), compresslevel=6, mtime=0)


def store(path,data):
    if path.exists():
        require(load(path)==data, f'Refusing to replace receipt {path}')
        return
    path.parent.mkdir(exist_ok=True,parents=True)
    tmp = path.with_suffix('.part')
    body = json.dumps(dict(payload=data,digest=digest(data)), sort_keys=True, allow_nan=False,
                      separators=(',',':'))
    tmp.write_bytes(gz(body))
    require(load(tmp)==data,'Archive failed round-trip')
    tmp.replace(path)


def load(path):
    obj = json.loads(gzip.decompress(path.read_bytes()))
    require(set(obj)=={'payload','digest'} and obj['digest']==digest(obj['payload']),
            f'Changed data in {path}')
    return obj['payload']


def configuration(tag, packed, arm):
    require(arm in ARMS and (tag,packed) in GROUPS.values(), 'Unknown experiment')
    files = list(BASE_FILES)
    if arm in BRANCH:
        files.extend(['experiments/depth_reuse/calibration.py','looplora/depth_reuse.py'])
    if arm=='projected':
        require(tag=='ouro-crg' and not packed,'Supplement limited to CRG')
        files.append('experiments/depth_reuse/projected.py')
    if arm=='orthogonal':
        require((tag,packed) in (GROUPS['crg'],GROUPS['trace']),'Wrong orthogonal training path')
        files.append('experiments/depth_reuse/orthogonal.py')
    if arm=='last-call':
        require((tag,packed) in (GROUPS['crg'],GROUPS['trace']),'Wrong last call training path')
        files.append('experiments/depth_reuse/last_call.py')
    if packed:
        files.append('experiments/depth_reuse/packed.py')
    cfg = dict(arm=arm, tag=tag, budget=256000, objective='CE4', clip=1., depth=4, seed=101,
               clock='continuous' if arm=='lora' else 'stage', lr=.0003 if arm=='lora' else .0005,
               rank=10 if arm=='r10' else 8, extra_rank=2 if arm in BRANCH else 0, torch='2.14.0+cu130',
               schedule=SCHEDULE[tag], total_steps=STEPS[tag], source=SOURCE, deps=DEPENDENCIES[tag],
               sources={file:sha(REPO/file) for file in files})
    if packed:
        cfg.update(compute='packed',packed_source=PACKED)
    if arm=='projected':
        cfg.update(update='per_projection_per_depth')
    if arm=='orthogonal':
        cfg.update(direction_space='orthogonal')
    if arm=='last-call':
        cfg.update(extra_calls=[4])
    return cfg


def splits(sizes, limit, packed):
    groups = []
    start = 0
    for j in range(len(sizes)):
        if j>start and (j-start==limit or max(sizes[start:j+1])*(j-start+1)>8192):
            groups.append(sizes[start:j])
            start = j
    groups.append(sizes[start:])
    count = len(groups)
    if packed:
        for group in groups:
            used = 0
            for length in group:
                if used+length-1>3840:
                    used = 0
                    count += 1
                used += length-1
    return count


def rebuild(tag,packed,blocks):
    """Expand per-task shuffles and archived batch widths, then check the *whole* locked digest."""
    require((tag,packed) in GROUPS.values(), 'Wrong training cohort')
    root = REPO/'experiments/mixed-lora-seed11'
    lengths = read(root/'logs/lengths'/f'{tag}.json')
    require(digest(lengths)==read(root/'report'/f'{tag}.json')['replay']['lengths_sha256'],
            'Versioned token counts do not match')
    widths = [w for w,m in blocks for _ in range(m)]
    require(len(widths)==STEPS[tag] and sum(widths)==256000 and min(widths)>0, 'Wrong update widths')
    batches, events, fields = [], [], []
    total = n = 0
    for k,(pool,stop) in enumerate(zip(lengths, END[tag], strict=True),1):
        rng = Random(101*1009+k)
        sizes = widths[len(batches):stop]
        ids = []
        while len(ids)<sum(sizes):
            perm = list(range(len(pool)))
            rng.shuffle(perm)
            ids.extend(perm)
        cal = ids[:128]
        offset = 0
        for count in sizes:
            idx = ids[offset:offset+count]
            group = [(k-1,j) for j in idx]
            batches.append(group)
            token = sum(pool[j][1] for j in idx)
            micro = splits([pool[j][0] for j in idx],17 if tag=='ouro-crg' else 16,packed)
            events.append(dict(g=len(batches),stage=k,batch=digest(group),rows=count,tokens=token,micro=micro))
            total += token
            offset += count
            n += count
        fields.append(dict(stage=k,g=stop,tokens=total,examples=n,calibration=digest(cal),
                           inputs=4*sum(pool[j][0] for j in cal)))
    require(digest(batches)==SCHEDULE[tag] and total==TARGETS[tag], 'Unmatched seed or order')
    return events,fields


@lru_cache(maxsize=3)
def schedule(tag,packed):
    return rebuild(tag,packed,read(ROOT/'schedule.json')[tag])


def event(row,ref,retention,projected=False):
    require(all(row[key]==val for key,val in ref.items()), 'Changed order, split, stage or targets')
    allowed = {'ce','motion','norm'}
    require(all(isinstance(row[k],(float,int)) and math.isfinite(row[k]) and row[k]>=0.
                for k in allowed), 'Invalid training event')
    if 'retain_source' in row:
        require(retention and row['retain_source']==retention and type(row['retain_check']) is bool
                and (not row['retain_check'] or row['micro']>1), 'Changed checkpoint policy')
        allowed.update(['retain_source','retain_check'])
    if projected and ref['stage']>1:
        keys = {'scaled','rho_min','rho_mean','excess'}
        require(keys<=row.keys(), 'Missing projection scalars')
        n, lo, avg = row['scaled'], row['rho_min'], row['rho_mean']
        require(type(n) is int and 0<=n<=48 and all(type(row[k]) is float for k in keys-{'scaled'})
                and 0.<=lo<=avg<=1. and (n==0)==(lo==1.)
                and 48-n+n*lo<=48*avg+1.e-10 and 48*avg<=47+lo-max(0,n-1)*2.**-24+1.e-10
                and 0.<=row['excess']<=1.e-5, 'Invalid per-step response projection')
        allowed.update(keys)
    require(set(row)==allowed|ref.keys(), 'Unexpected event field')
    return row.get('retain_check',False)


def same_first(a,b):
    first = [[v for v in src['events'] if v['stage']==1] for src in (a,b)]
    require(first[0] and first[0]==first[1] and a['stages'][0]['factors']==b['stages'][0]['factors'],
            'The common first task did not match')
    return len(first[0])


def check_orthogonal(geom, rank, factors, memory):
    """Check dimensions, the two disjoint fractions, and the actual DualGPM source."""
    require(geom['residual_dim']==2048-geom['protected_dim']-rank>=0
            and 0<=geom['residual_fraction']<=1.00001-geom['blocked_fraction']
            and 0<=geom['history_error']<2.e-6 and 0<=geom['shared_error']<2.e-6
            and factors['memory']==memory and all(len(factors[k])==64 and
                set(factors[k])<=set('0123456789abcdef') for k in ('memory','input')),
            'Incorrect protected or unused subspace')


def check_directions(a, rank, opened, key, tensor_hash):
    """Recompute overlap with the shared rows from committed FP32 inference weights."""
    t=a[:,rank:]
    require(tensor_hash(t)==opened['orthogonal_factors'][key]['input'],'Changed residual factor')
    if rank and t.size(1):
        err=(t.double() @ a[0,:rank].double().T).norm(dim=-1).amax().item()
        require(err<2.e-6,'Shared and extra rows overlap')


def check_last_call(a, rank):
    import torch
    extra=a[:,rank:]
    require(extra.shape[0]==4 and not extra[:3].count_nonzero().item() and
            torch.all((extra[3].double().norm(dim=-1)-2.).abs()<1.e-5).item(),
            'Last call factor changed support or norm')


def verify_stage(cfg, row, expected, previous):
    arm, k = cfg['arm'], row['stage']
    serial = arm!='lora'
    old = previous['g'] if previous and serial else 0
    require(all(row[key]==expected[key] for key in ('stage','examples','tokens','g'))
            and row['signature']==digest(cfg) and row['optimizer_step']==row['g']-old
            and row['calibration']==(expected['calibration'] if serial else None),
            'Invalid task entry, exposure or optimizer clock')
    op, cl = row['opened'],row['closed']
    if not serial:
        require(cl is None and op['parameters']==1572864 and 'branch' not in op, 'Unexpected LoRA mechanism')
        return
    require(all(r['rows']==128 and r['inputs']==expected['inputs'] and r['seconds']>0
                and r['projections'].keys()==PROJECTIONS for r in (op,cl))
            and math.isclose(cl['threshold'],.95+.05*(k-1)/len(TASKS[cfg['tag']])), 'Changed DualGPM')
    extra = arm in BRANCH and k>1
    require(extra==('branch' in op), 'Missing or premature branch')
    residual = arm=='orthogonal' and extra
    require(('orthogonal_factors' in op)==residual and
            (not residual or op['orthogonal_factors'].keys()==PROJECTIONS),
            'Incorrect complement factor record')
    if extra:
        require(op['gradient_rows']==128 and op['gradient_seconds']>0 and op['branch'].keys()==PROJECTIONS,
                'Incomplete calibration')
    ranks = 0
    for name in PROJECTIONS:
        a = op['projections'][name]
        u = cl['projections'][name]
        r = a['rank']
        require(0<=r<=cfg['rank'] and a['orth_error']<2.e-6 and a['protected_norm']<2.e-6
                and u['width']==2048 and 0<=u['available']<=2048 and u['mode'] in ('remove','retain'),
                'Invalid subspace')
        if extra:
            b = op['branch'][name]
            if residual:
                check_orthogonal(b,r,op['orthogonal_factors'][name],previous['closed']['projections'][name]['memory'])
            if arm=='last-call':
                require(0<=b['final_gradient_fraction']<=1.00001,'Invalid final call data')
            require(b['protected_dim']==2048-previous['closed']['projections'][name]['available']
                    and 0<=b['effective_rank']<=2 and 0<=b['response']<=1.00001
                    and 0<=b['blocked_fraction']<=1.00001 and 0<=b['coherence']<=1.00001
                    and all(math.isfinite(v) and v>=0 for v in b.values()),'Invalid reuse geometry')
            r += b['effective_rank']
        ranks += r
    require(ranks*2048==op['parameters'], 'Unexpected parameter count')


def mirror(events):
    return {f"step-{r['g']}":{'train/'+k:r[k] for k in ('stage','norm','ce','motion','tokens')}
            for j,r in enumerate(events)
            if j==0 or j==len(events)-1 or (j+1)%10==0 or r['stage']!=events[j-1]['stage']}


def remote(events,sig,proof):
    rows = mirror(events)
    expected = dict(project='loora',state='FINISHED',signature=sig,metrics=5,
                    scalars=5*len(rows),series=digest(rows))
    require(all(proof[k]==v for k,v in expected.items()), 'SwanLab receipt does not match the journal')


def verify(key,arm,tape):
    tag,packed = GROUPS[key]
    cfg = configuration(tag,packed,arm)
    require(cfg==tape['manifest'], 'Training protocol changed')
    events, stages = tape['events'],tape['stages']
    refs, limits = schedule(tag,packed)
    sig = digest(cfg)
    require(len(stages)==len(limits)==len(tape['boundaries']) and len(events)==len(refs),
            'Incomplete training')
    native = sha(HERE/'retention.py') if key=='trace-native' and arm=='ours' else None
    marked = False
    checks = 0
    for row,ref in zip(events,refs,strict=True):
        require(not marked or 'retain_source' in row, 'Missing activation policy')
        checks += event(row,ref,native,projected=arm=='projected')
        marked |= 'retain_source' in row
    if marked:
        require(checks>0, 'No replay checks on split updates')
    previous = None
    elapsed = 0.
    for stage,limit,timing in zip(stages,limits,tape['boundaries'],strict=True):
        verify_stage(cfg,stage,limit,previous)
        committed = arm in BRANCH and stage['stage']<len(limits)
        require(timing['stage']==stage['stage'] and timing['signature']==sig
                and timing['elapsed']>elapsed and timing['peak']>0 and timing['history_seconds']>=0
                and committed==(timing['history_seconds']>0), 'Mismatched calibration or timing')
        previous,elapsed = stage,timing['elapsed']
    end = tape['complete']
    require(end['elapsed']>=elapsed and end['peak']>=tape['boundaries'][-1]['peak']
            and end['signature']==sig and end['records']==digest(events)
            and end['g']==len(refs) and end['tokens']==TARGETS[tag] and end['examples']==256000
            and tape['tip']['g']==len(refs) and tape['tip']['signature']==sig,'Wrong final receipt')
    remote(events,sig,tape['swanlab'])
    return dict(steps=len(events),examples=end['examples'],tokens=end['tokens'],
                checks=checks,micro=sum(row['micro'] for row in events),elapsed=end['elapsed'],
                peak=end['peak'],synced=tape['swanlab']['scalars'])


def crosscheck(folder,cfg,stages):
    """Check the branch list and its prefix invariants against actual saved tensors."""
    from experiments.inflora_scaling import engine
    from . import response
    import torch

    prior = None
    for k,row in enumerate(stages,1):
        path = folder/f'stage-{k}.pt'
        require(sha(path)==row['weights'], 'Model bytes changed')
        state = response.load(path)
        hashes = response.factor_hashes(state)
        require(hashes.keys()==PROJECTIONS and digest(hashes)==row['factors'], 'Factor receipt differs')
        serial = cfg['arm']!='lora'
        branch = cfg['arm'] in BRANCH and k>1
        for key,layer in state.items():
            pairs = layer['updates']
            a,b = pairs[-1]
            require(a.size(-1)==2048 and len(pairs)==(k if serial else 1), 'Wrong rank or chronology')
            if prior and serial:
                require(hashes[key][:-1]==prior[key], 'Changed an earlier committed task')
            if not serial:
                require(a.shape==(8,2048) and b.shape==(2048,8), 'Unexpected LoRA rank')
                continue
            item = row['opened']['projections'][key]
            r = item['rank']
            if branch:
                q = row['opened']['branch'][key]['effective_rank']
                require(a.shape==(4,r+q,2048) and torch.equal(a[:,:r],a[:1,:r].expand(4,-1,-1))
                        and (cfg['arm']!='tied' or torch.equal(a,a[:1].expand(4,-1,-1))),
                        'Changed occurrence-specific factor')
                if q:
                    norms = a[:,r:].double().square().sum(-1).mean(0)
                    require(torch.allclose(norms,torch.ones_like(norms),rtol=1.e-5),'Invalid direction scale')
                if cfg['arm']=='orthogonal':
                    check_directions(a,r,row['opened'],key,engine.tensor_hash)
                if cfg['arm']=='last-call':
                    check_last_call(a,r)
                a = a[0,:r]
            require(a.shape==(r,2048) and engine.tensor_hash(a)==item['input'],
                    'Fixed shared factor changed')
        prior = hashes


def archive(key,arm,source):
    tag,packed = GROUPS[key]
    folder = source/tag/'256000'/arm
    cfg = read(folder/'manifest.json')
    require(cfg==configuration(tag,packed,arm),'Wrong arm or base directory')
    nr = len(TASKS[tag])
    prefix = 'depth-reuse-packed' if packed else 'depth-reuse'
    name = f'{prefix}-{tag}-{arm}-256k'
    swan = read(source/'swanlab'/name/'verified.json')
    safe = {k:swan[k] for k in ('project','signature','metrics','scalars','state','series')}
    require(swan['name']==name, 'Changed tracking name')
    tape = dict(manifest=cfg,events=[json.loads(row) for row in (folder/'events.jsonl').read_text().splitlines()],
                stages=[read(folder/f'stage-{k}.json') for k in range(1,nr+1)],
                boundaries=[read(folder/f'boundary-{k}.json') for k in range(1,nr+1)],
                complete=read(folder/'complete.json'), tip=read(folder/'tip.json'), swanlab=safe)
    summary = verify(key,arm,tape)
    require(sha(folder/tape['tip']['file'])==tape['tip']['sha'],'Changed final restart')
    crosscheck(folder,cfg,tape['stages'])
    store(ROOT/key/f'{arm}-training.json.gz',tape)
    return summary
