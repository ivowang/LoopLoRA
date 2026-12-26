"""Measure preservation on stored weights. No optimizer or model selection."""
import gzip
from hashlib import sha256
import json
import os

import numpy as np
import torch

from . import memory, metrics, model
from .metrics import require
from .report import ARMS, HERE

N = 256000
METHODS = ['inflora', *('fork-'+k for k in ARMS)]
RECORDS = HERE/'records'/str(N)


def decision(old, new, baseline, after, phi0, phi1):
    """Original generated prefix. A bound using the tail as a possible competitor."""
    n = len(old)
    require(n==len(baseline)==len(after)>0 and phi0.shape==phi1.shape and phi0.shape[0]==n,
            'Inconsistent rollout length')
    first = next((t for t,(a,b) in enumerate(zip(old,new)) if a!=b), None)
    require(first is not None or old==new, 'Unexplained truncation under a common cap')
    square = np.square(phi0.astype(float)-phi1.astype(float)).sum(1)
    path_match = old==baseline
    gap = np.maximum(0.,phi0[:,0].astype(float)-phi0[:,1:].max(1))
    threshold = float(gap.min()**2/(2*n)) if path_match else 0.
    # A sufficient bound for greedy stability on these readouts is checked independently of vLLM.
    require(after==old or float(square.mean())+1.e-7>=threshold, 'Greedy margin bound contradicted')
    seen = first+1 if first is not None else n
    return dict(risk=float(square.mean()),threshold=threshold,path_match=path_match,
                torch_unchanged=after==old,agree=old[:seen]==baseline[:seen] and new[:seen]==after[:seen],
                first=first+1 if first is not None else 0,at_first=float(square[first]) if first is not None else None)


def outputs(base, method, cell, raw, tok):
    from experiments.long_training_retention.catalog import sha
    from looplora.training import prompt_ids
    path = (base/'eval'/'vllm'/method/'ouro-crg'/str(N)/f"stage-{cell['k']}"/(cell['task']+'.jsonl.gz'))
    require(sha(path)==cell['sha256'],'Different generation archive')
    with gzip.open(path,'rt') as stream:
        items = [json.loads(s) for s in stream]
    prompts = [prompt_ids(tok,r['prompt'],2048-cell['cap']) for r in raw]
    require(metrics.digest(items)==cell['rows_sha256'] and metrics.digest(prompts)==cell['prompts']
            and [r['id'] for r in raw]==[r['id'] for r in items], 'Unpaired generated prefixes')
    return prompts,[r['token_ids'] for r in items]


def encoded(raw, prompts, tokens, correct, tokenizer):
    """Reuse identical reference and generated paths, otherwise measure them separately."""
    from looplora.training import Encoded, encode_pair
    rows = [encode_pair(tokenizer,r,2048) for r in raw]
    keys = {}
    for j,(prompt,tgt,ok) in enumerate(zip(prompts,tokens,correct,strict=True)):
        require(rows[j].ids[:-len(rows[j].target_ids)]==prompt, 'Different prompt context')
        if ok:
            keys[j]=j
            if tgt!=rows[j].target_ids:
                keys[j]=len(rows)
                rows.append(Encoded(prompt+tgt,tgt))
    return rows,keys


def install(bank, state, cell):
    from experiments.loop_correction.deploy import hash_projection
    bank.install(state)
    h = sha256()
    for index in range(24):
        for name in ('q','v'):
            key = f'core.{index}.{name}_proj'
            hash_projection(h,key,[bank.layers[key].weight]*4)
    require(h.hexdigest()==cell['projection_sha256'], 'Readout and generation weights differ')


def describe(bank, rows, refs=None, entry=None):
    """Measure exit-anchored risks and track the same stage-eight generated tokens."""
    result, choices, table = [], [], []
    for a in range(0,len(rows),8):
        group = rows[a:a+8]
        z, target = bank.logits(bank.pack(group))
        sizes = [len(x.target_ids) for x in group]
        require(target.tolist()==[v for row in group for v in row.target_ids], 'Target offset mismatch')
        def buckets(source):
            ids = torch.cat([pair[0] for pair in source[a:a+len(group)]]).to(z.device)
            return ids,memory.phi(memory.buckets(z,ids))
        if refs is not None:
            _,current = buckets(refs)
            q = torch.cat([pair[1] for pair in refs[a:a+len(group)]]).to(z.device)
            dif = (current-q).double().square().sum(1)
            result.extend([float(t.mean()) for t in dif.cpu().split(sizes)])
        ids, phis = memory.teacher(z) if entry is None else buckets(entry)
        choices.extend(x.tolist() for x in z.argmax(-1).cpu().split(sizes))
        table.extend(zip(ids.cpu().split(sizes),phis.cpu().split(sizes),strict=True))
    return result,choices,table


def cell(data, k, i):
    return next(c for c in data['cells'] if c['k']==k and c['position']==i+1)


def panels(base, bank, state, counts, ref, raw, cache):
    from . import train
    teachers, data = [], []
    tok = bank.backend.tokenizer
    for i in range(8):
        c = cell(ref,8,i)
        prompts, old = outputs(base,'inflora',c,raw[i],tok)
        rows, keys = encoded(raw[i],prompts,old,c['pass'],tok)
        install(bank,train.sliced(state,counts[i]),cell(ref,i+1,i))
        teachers.append(describe(bank,rows)[2])
        data.append((rows,keys,old))
    install(bank,state,cell(ref,8,0))
    entries, before = [], []
    for i,(rows,_,_) in enumerate(data):
        risk, choices, anchors = describe(bank,rows,teachers[i])
        before.append(dict(dev=risk[:256],train=cache[i]))
        entries.append((choices,anchors))
    return data,teachers,entries,before


@torch.no_grad()
def run():
    from experiments.inflora_scaling import engine, protocol
    from experiments.long_training_retention.catalog import sha
    from experiments.loop_correction.archive import read_gz, save_gz
    from experiments.loop_correction.prefix import load_backend
    from . import evaluate, finite, train
    from .protection_report import render
    base = train.root()
    require(os.environ['CUDA_VISIBLE_DEVICES'] in ('0','1','2','3'), 'Unexpected GPU')
    files = {k:RECORDS/(k+'.json.gz') for k in METHODS}
    source = {k:read_gz(path) for k,path in files.items()}
    metrics.validate(list(source.values()))
    path = RECORDS/'single-step.json.gz'
    measured = read_gz(path)
    shot = base/'diagnostic'/'snapshots'/'loop'/'restart-013000.pt'
    require(sha(shot)==measured['windows'][0]['snapshot'],'Need the original 200-step snapshot')
    tip = torch.load(shot,weights_only=True,map_location='cpu')
    anchors = train.restore_memory(tip['memory'])
    initial,counts,start = train.opening('fork',N)
    _,order,schedule = train.curriculum(N)
    cfg = train.specification('fork','loop',N,start,schedule,engine.identity(train.TAG))
    require(metrics.digest(cfg)==tip['signature']==measured['signature'] and
            set(anchors)=={(i,j) for i,row in enumerate(memory.selection(order,8)) for j in row},
            'Old teacher or model changed')
    result = dict(records={k:sha(p) for k,p in files.items()},frozen=sha(path),
                  code=sha(__file__),signature=tip['signature'],after={})
    raw = protocol.inputs(train.TAG,'dev')[:8]
    with load_backend(train.TAG) as backend:
        backend.model.eval()
        bank = model.Bank(backend)
        training = engine.train_data(train.TAG,backend)
        cache = finite.anchor_risks(bank,initial,training,anchors)
        require(np.allclose(cache,measured['anchors']['before'],rtol=1.e-6,atol=1.e-8),
                'The entry cache risk changed')
        data,teachers,entries,before = panels(base,bank,initial,counts,source['inflora'],raw,cache)
        result['before'] = before
        print('Verified old teachers and common entry',flush=True)
        for name,rec in source.items():
            if name=='inflora':
                state, key = evaluate.control_stage('inflora',N,9)
            else:
                arm = rec['arm']
                state, key = evaluate.candidate_stage(train.get_work('fork',arm,N),'fork',arm,N,9,schedule)
            c = cell(rec,9,0)
            require(c['model']==key, 'Different trained model')
            install(bank,state,c)
            cache = finite.anchor_risks(bank,state,training,anchors)
            if name=='fork-loop':
                require(np.allclose(cache,measured['anchors']['after'],rtol=1.e-6,atol=1.e-8),
                        'The exit cache risk changed')
            after = []
            for i,(rows,keys,old) in enumerate(data):
                c = cell(rec,9,i)
                _,new = outputs(base,name,c,raw[i],backend.tokenizer)
                choices,initial_refs = entries[i]
                risk,last,dist = describe(bank,rows,teachers[i],initial_refs)
                audit = {str(j):decision(old[j],new[j],choices[a],last[a],
                                         initial_refs[a][1].numpy(),dist[a][1].numpy())
                         for j,a in keys.items()}
                after.append(dict(train=cache[i],dev=risk[:256],answers=audit))
            result['after'][name] = after
            print(name,'checked',sum(len(r['answers']) for r in after),'greedy prefixes',flush=True)
    dest = base/'diagnostic'/'protection.json.gz'
    save_gz(dest,result)
    render(RECORDS,HERE/'report',dest)
    save_gz(RECORDS/'protection.json.gz',result)


if __name__=='__main__':
    run()
