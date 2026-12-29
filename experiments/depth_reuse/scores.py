"""Validate the same complete native vLLM panel for current and archived arms."""
from functools import lru_cache
import gzip
import json
import math
import re
from statistics import fmean

from experiments.long_training_retention.catalog import digest, require, sha
from . import ledger as l, intervention
from .forecast_report import TASKS, REPO

MAIN = ('lora','inflora','r10','tied','pooled','ours','fisher','mixed')
SUPPLEMENT = ('historical','penalty')
EXTRA = ('projected','orthogonal','last-call')
EXPECTED = {
    'crg':MAIN+SUPPLEMENT,
    'trace':MAIN,
    'trace-native':('ours','historical','fisher','mixed'),
}
def allowed(key):
    extra = {'crg':EXTRA,'trace':('orthogonal','last-call'),'trace-native':()}[key]
    return EXPECTED[key]+extra+(intervention.MODES if key in ('crg','trace') else ())


NAMES = {'current-off':'关闭当期额外分支','bounded':'按响应上限缩放','lora':'LoRA', 'inflora':'InfLoRA 8','r10':'InfLoRA 10','tied':'共享方向',
         'pooled':'合并二阶矩','ours':'逐轮复用','fisher':'Multi-depth Fisher 8','projected':'逐步约束复用',
         'orthogonal':'补空间逐轮增量','last-call':'仅末轮额外分支',
         'mixed':'Mixed LoRA','historical':'历史 InfLoRA 8','penalty':'InfLoRA 8 + 历史响应正则'}
FROZEN = {
    'penalty':('loop_adam/records/inflora-penalty','6604404004e9d0278bb4e1fdbda24294cc24856f5089ca5fb64b90faef60dbb1'),
    'lora':('loop_adam/records/lora-adam','c08aa6bee7375c9ea8174ff88af840502d958ca3e77c1495fa19afa113d048d0'),
    'inflora':('loop_adam/records/inflora-adam','991d6e4c4ddc7d8ba519a12357344b65d9d2c0c691edb6e3f91568013ec9c038'),
    'fisher':('lgr/records/256000/fisher','0974f3863c264cf5b1eae72a8b878ba5bef783fb55179cf50f9d175bfca3bd2c'),
    'mixed':('lgr/records/256000/mixed','d6d6ffb3e1d555024a2d082761489d7c4c9e96820c204732efce2dcc735b3413'),
    'historical':('lgr/records/256000/inflora','a02586b92e779c19c85512e64819ee7a30de7ab9a661f2b3599be01939869daa'),
}
REFERENCE_MANIFEST = {
    ('trace','fisher'):'8f8d11761eadcb1e65136013635af96224f7e71849947c18b3aed3858afb95e9',
    ('trace','mixed'):'bb78cb750f97eed0182f0a2954bdb1fd231bab04f1888849491c95c5491cfd18',
    ('trace-native','historical'):'135f4429f4d2bd7a96fd0dfdbb761b54dcdd70b22dd7292c7018b30d992bfd13',
    ('trace-native','fisher'):'4a96a2092007a0e6346b120a95109d2e71e435e0e2161d6cae9b004aa2f49cd8',
    ('trace-native','mixed'):'94305ef79a81b238fe3898a46cd80e07f63b89e31aeabe4e5e241ab1b497c458',
}
PANELS = {
    'ouro-trace':'c7047cd06afa69f3fae80b8ac20d10efe3ae9025290fc2378397e4d9efd27f4c',
    'ouro-crg':'ef27c7e023adf42e1c58edd7e63daefda7474875bd16a65136738d32a34bda5f',
}
MIXED = {
    'ouro-crg':'efc3b7c11bc66297020ae43adc87a3cc4fae8e9ca479d5a03255d6f5e9b41522',
    'ouro-trace':'0eeaaf47123a6849b46df07b99f745b5febd12911bc1b6cc671052b756d95f91',
}
DRIVER = ('experiments/depth_reuse/evaluate.py','experiments/depth_reuse/deploy.py',
          'experiments/depth_mix/generate.py','experiments/loop_adam/evaluate.py',
          'experiments/long_training_retention/measure.py','looplora/scoring.py','looplora/crg_scoring.py')
PANEL_KEYS = ('task','ids','prompts','cap','hardware','decoder')
ID = '7a5f47be70cbdf05b3039e434603d0516e449c808efbb1bae51ddbc22fdec914'


def blob(path):
    return json.loads(gzip.decompress(path.read_bytes()))


@lru_cache(maxsize=2)
def panel(tag):
    path = REPO/f'experiments/loop_correction/report/records/{tag}-64k/vllm.json.gz'
    require(sha(path)==PANELS[tag], 'Evaluation panel provenance mismatch')
    out = {}
    for entry in blob(path)['entries']:
        j = entry['j']
        info = {k:entry[k] for k in PANEL_KEYS}
        info.update(cluster=[x['cluster'] for x in entry['values']])
        require(info['task']==TASKS[tag][j-1] and info['decoder']==ID and out.setdefault(j,info)==info,
                'Inconsistent frozen prompts')
    return [out[j] for j in range(1,len(TASKS[tag])+1)]


def valid_hash(value):
    return isinstance(value,str) and re.fullmatch('[a-f0-9]{64}',value)


def validate(tag,arm,cells):
    expected = panel(tag)
    m = len(expected)
    stages = [m] if arm=='mixed' else range(1,m+1)
    require([(r['k'],r['position']) for r in cells]==[(i,j) for i in stages for j in range(1,m+1)],
            'Missing, duplicate, out-of-order or undeclared evaluation')
    seen = {}
    for r in cells:
        ref = expected[r['position']-1]
        require(all(r[key]==val for key,val in ref.items()), 'Changed model hardware, prompts or decoding')
        n = len(ref['cluster'])
        require(all(len(r[k])==n for k in ('values','tokens','valid','length','trim'))
                and all(0<=v<=100 for k in ('values','trim') for v in r[k])
                and math.isclose(100*r['score'], fmean(r['values']), abs_tol=1.e-9, rel_tol=0.),
                'Changed example weights or score')
        require(set(r['length'])<={0,1} and all(0<t<=r['cap'] for t in r['tokens'])
                and r['elapsed']>0 and r['peak']>0, 'Invalid generation counters')
        require(all(valid_hash(r[k]) for k in ('model','projection_sha256','texts','sha256','rows_sha256')),
                'Invalid model or response digest')
        key = (r['model'],r['projection_sha256'])
        require(seen.setdefault(r['k'],key)==key,'Different models within a single evaluation stage')
        if tag=='ouro-crg':
            require(set(r['valid'])<={0,1} and set(r['pass'])<={0,1}
                    and r['values']==[x*100 for x in r['pass']]==r['trim']
                    and all(val<=ok for val,ok in zip(r['pass'],r['valid'],strict=True)),
                    'Wrong strict pass decision')
        else:
            require(set(r['valid'])=={-1},'Unexpected TRACE validity flag')
    return sum(len(r['values']) for r in cells)


def existing(arm):
    """The two earlier CRG experiments store each binary verdict and prompt digest."""
    slug,key = FROZEN[arm]
    path = REPO/'experiments'/f'{slug}.json.gz'
    require(sha(path)==key,'Changed CRG control')
    data = blob(path)
    tag = 'ouro-crg'
    require(data['tag']==tag and data.get('budget',data.get('n'))==256000
            and tuple(data['tasks'])==TASKS[tag] and digest(data['decoder'])==ID
            and data['schedule']==(MIXED[tag] if arm=='mixed' else l.SCHEDULE[tag]),'Mismatched CRG source')
    for row in data['cells']:
        v = [100*x for x in row['pass']]
        row.update(values=v,trim=v,cluster=list(range(len(v))))
    validate(tag,arm,data['cells'])
    return data['cells']


def same_first(a,b):
    keys = ('position','task','values','texts','ids','decoder','tokens','length','valid')
    first = [[{k:r[k] for k in keys} for r in rows if r['k']==1] for rows in (a,b)]
    require(first[0] and first[0]==first[1], 'First-stage generation changed')
    return sum(len(r['values']) for r in first[0])


def check_reference(cfg,rows):
    proof = cfg['archive']
    serial = cfg['arm']!='mixed'
    refs = l.schedule(cfg['tag'],cfg['compute']=='packed')[1]
    if not serial:
        refs = refs[-1:]
    require(len(rows)==len(refs)==len(proof['hashes']) and cfg['clock']==('stage' if serial else 'continuous'),
            'Unmatched archive cutoffs')
    prior = 0
    for info,ref,key in zip(rows,refs,proof['hashes'],strict=True):
        expected = dict(method=proof['method'],path=proof['path'],model=proof['model'],fingerprint=key)
        require(info['source']==cfg['compute'] and info['archive']==expected
                and info['signature']==digest(cfg) and info['training']=='external_archive'
                and info['optimizer_step_source']=='archive_schedule' and info['optimizer_step']==ref['g']-prior
                and all(info[k]==ref[k] for k in ('g','stage','tokens','examples')),
                'Changed reference provenance or optimizer step')
        prior = ref['g']


def verify(key,arm,record,root=l.ROOT):
    tag,packed = l.GROUPS[key]
    require(arm in allowed(key) and not (key=='crg' and arm in FROZEN), 'Wrong evaluation group')
    manifest, data = record['manifest'], record['scores']
    serial = arm!='mixed'
    schedule = l.SCHEDULE[tag] if serial else MIXED[tag]
    expected = dict(tag=tag,arm=arm,schedule=schedule,depth=4,seed=101,budget=256000)
    require(all(manifest[k]==data[k]==v for k,v in expected.items())
            and data['complete'] is True and data['reference']==PANELS[tag]
            and data['receipt']==digest({k:v for k,v in data.items() if k!='receipt'})
            and tuple(data['tasks'])==TASKS[tag] and digest(data['decoder'])==ID
            and data['driver']==digest({p:sha(REPO/p) for p in DRIVER}),
            'Evaluation source or header mismatch')
    if arm in l.ARMS:
        require(manifest==l.configuration(tag,packed,arm),'Unexpected model configuration')
    elif arm in intervention.MODES:
        parent, cfg = intervention.design(key,arm,root=root)
        intervention.prove(data['stages'],parent['stages'],cfg['coefficients'],record.get('verified_factors',[]))
        require(manifest==cfg and len(data['stages'])==len(parent['stages'])
                and all(a['parent']==b['weights'] and a['coefficients']==co
                        and a['optimizer_step']==b['optimizer_step'] and a['training']==cfg['training']
                        for a,b,co in zip(data['stages'],parent['stages'],cfg['coefficients'],strict=True)),
                'Invalid counterfactual model lineage')
    else:
        require(manifest['training']=='external_archive' and manifest['protocol']==l.SOURCE
                and digest(manifest)==REFERENCE_MANIFEST[(key,arm)]
                and manifest['compute']==('packed' if packed else 'native'), 'Unmatched archived model')
    if arm in ('fisher','mixed','historical'):
        check_reference(manifest,data['stages'])
    count = validate(tag,arm,data['cells'])
    stages = {s['stage']:s for s in data['stages']}
    require(list(stages)==sorted({r['k'] for r in data['cells']}) and len(stages)==len(data['stages']),
            'Changed checkpoint list')
    for r in data['cells']:
        info = stages[r['k']]
        require(r['model']==info['weights'] and r['checkpoint']==digest(info)
                and r['signature']==info['signature']==digest(manifest)
                and r['ids']==digest(r['item_ids']) and r['engine']=='vllm'
                and len(set(r['item_ids']))==r['rows']==len(r['values']) and r['kind']=='primary'
                and r['method']==arm and r['depth']==4 and r['schedule']==schedule
                and r['tag']==tag and r['seed']==101 and r['budget']==256000,
                'Score and stage inputs disagree')
    return count


def archive(key,arm,source):
    tag,_ = l.GROUPS[key]
    folder = source/tag/'256000'/arm
    raw = blob(folder/'records.json.gz')
    record = dict(manifest=l.read(folder/'manifest.json'),scores=raw)
    if arm in intervention.MODES:
        record['verified_factors'] = intervention.run(key,arm,verify_only=True,source=source)
    n = verify(key,arm,record)
    for r in raw['cells']:
        sub = folder/'eval'/f"stage-{r['k']}"
        for suffix,keyname in (('.json','receipt'),('.jsonl.gz','sha256')):
            require(sha(sub/(r['task']+suffix))==r[keyname], 'Prediction file changed')
    for stage in raw['stages']:
        require(stage==l.read(folder/f"stage-{stage['stage']}.json")
                and stage['weights']==sha(folder/f"stage-{stage['stage']}.pt"), 'Checkpoint replaced')
    l.store(l.ROOT/key/f'{arm}-scores.json.gz',record)
    return n
