"""Paired vLLM generation checks on the exact frozen panels used to evaluate CE."""
import argparse
from contextlib import nullcontext
import json
import math
import os
from pathlib import Path
import time

import numpy as np
from experiments.lgr.metrics import digest,require
from experiments.lgr.report import save,table,text
from . import transfer_report as tr
from .report import HERE,HOSTS,read,verified_events


def check_capture(cells,aliases,stage,n):
    names=set(aliases.values())
    require({'adam','loop','global_free','raw_loop'}<=set(aliases)<=
            {'adam','loop','global_free','raw_loop','equal_chord'} and
            all(aliases.get(k)==k for k in names) and len(cells)==len(names)*stage,'Invalid proposals')
    by={name:np.empty((stage,n),np.int16) for name in names}
    seen=set()
    ids,models={},{}
    for c in cells:
        name,j=c['name'],c['position']
        values=c['status']
        key=c['ids'],c['prompts']
        require(1<=j<=stage and (name,j) not in seen and name in names and
                len(values)==n and set(values)<={0,1} and ids.setdefault(j,key)==key and
                models.setdefault(name,c['projection'])==c['projection'],'Inconsistent paired generation')
        seen.add((name,j))
        by[name][j-1]=values
    return {key:by[name] for key,name in aliases.items()}


def summarize(x,y):
    d=x.astype(np.int32)-y
    return dict(new=float(d[-1].mean()),old=float(d[:-1].mean()),
                new_lost=int((d[-1]<0).sum()),new_won=int((d[-1]>0).sum()),
                old_lost=int((d[:-1]<0).sum()),old_won=int((d[:-1]>0).sum()))


def check_model(body,k,meta,cell):
    prev=body['training']['stages'][k-2]['weights'] if body['arm']=='inflora-loop' else None
    j=cell['position']
    require(1<=j<=k and body['tasks'][j-1]==cell['task'] and
            cell['model']==digest([meta['file'],cell['name'],prev]) and
            math.isclose(sum(cell['status']),len(cell['status'])*cell['score'],abs_tol=1.e-10,rel_tol=0),
            'Unmatched proposal, prompt panel or score')


def process(root,arm,info,plan,ev,names,dev,spec,backend,worker,tok):
    from experiments.long_training_retention.measure import grade
    from experiments.ouro_crg_full_sft.common import lock
    from . import evaluate as e,proposals
    code=e.decoder_id(spec)
    ident,res=info['identity'],info['result']
    k,g,sig=ident['stage'],ident['step'],ident['signature']
    require(ident['arm']==arm and ident['verifier']==tr.sha(HERE/'transfer.py') and
            sig==digest(e.read(root/arm/'manifest.json')),'Different frozen state or source')
    tr.check_panels(info)
    step=f'step-{g}'
    proposal_dir=root/'transfer'/arm
    meta=res['updates']
    obj=proposals.load(proposal_dir/(step+'.pt'),meta,res['replay_sha256'],arm)
    require(('equal_chord' in meta['aliases'])==(res['matched']['chord'] is not None) and
            meta['aliases']['loop']==meta['aliases']['raw_loop' if res['actual']['accepted'] else 'adam'],
            'Incorrect realized proposal')
    prefix=None
    previous=None
    if arm=='inflora-loop':
        previous=e.stage(root/arm,plan,k-1)['weights']
        prefix=e.torch.load(root/arm/f'stage-{k-1}.pt',map_location='cpu',weights_only=True)
    keys=[f'core.{i}.{kind}_proj' for i in range(24) for kind in ('q','v')]
    out=root/'transfer-eval'/arm/step
    driver=tr.sha(Path(__file__))
    cells=[]
    with lock(out/'decode.lock'):
        for name in obj['tensors']:
            weight=proposals.folded(obj,name,keys,prefix)
            model=digest([meta['file'],name,previous])
            folder=out/name
            install=e.common.installed(backend,worker,weight,'inflora',4) if backend is not None else nullcontext()
            with install as key:
                for j,p in enumerate(res['panels'],1):
                    task=names[j-1]
                    rows=[dev[j-1][i] for i in p['indices']]
                    cap=ev.EVAL_TOKENS[task]
                    src=e.source(arm,k,model,task,j,cap,rows,code)
                    src.update(kind='counterfactual',step=g,probe=digest(info),choice=name)
                    if backend is not None and not (folder/(task+'.json')).exists():
                        start=time.monotonic()
                        raw,extras=e.common.generate_vllm(backend,worker,rows,cap)
                        extras.update(driver=driver,projection_sha256=key,elapsed=time.monotonic()-start,
                                      hardware=e.torch.cuda.get_device_name(),torch=str(e.torch.__version__))
                        e.common.store_file(folder,src,rows,raw,extras)
                    header,raw=e.common.verify_file(folder,src,rows)
                    e.common.check_vllm(header,raw,rows,tok)
                    require((key is None or key==header['projection_sha256']) and header['driver']==driver
                            and header['hardware']=='NVIDIA A800-SXM4-40GB'
                            and header['torch']==spec['torch'],'Altered deployment')
                    scores=grade(task,rows,raw,header['score'])
                    cells.append(dict(name=name,position=j,task=task,ids=src['ids'],prompts=header['prompts'],
                              model=model,score=header['score'],projection=header['projection_sha256'],outputs=header['rows_sha256'],
                              status=[int(r['value']/100) for r in scores],elapsed=header['elapsed']))
            del weight
    check_capture(cells,meta['aliases'],k,len(res['panels'][0]['indices']))
    return dict(probe=digest(info),driver=driver,decoder=code,cells=cells)


def decode(arm,ingest=False,only=None):
    from experiments.inflora_scaling import evaluate as ev,protocol
    from experiments.ouro_crg_full_sft.common import write
    from . import evaluate as e,snapshots
    root=Path(os.environ['LOOP_ADAM_ROOT'])
    plan=protocol.plan(e.TAG,e.N)
    names=ev.settings(e.TAG)[2]
    dev=ev.inputs(e.TAG,'dev')
    folder=root/'transfer'/arm
    probes=[json.loads((folder/f'step-{g+1}.json').read_bytes()) for g in (only or snapshots.steps())]
    if ingest:
        from transformers import AutoTokenizer
        from experiments.loop_correction.archive import save_gz
        from .audit import _decoder
        require(not only and probes==read(HERE/'records'/f'transfer-{arm}.json.gz'),'Unaudited local losses')
        tok=AutoTokenizer.from_pretrained(os.environ['LOOPLORA_OURO_SNAPSHOT'],trust_remote_code=True,local_files_only=True)
        ctx=nullcontext((None,None))
        code=digest(read(HERE/'records'/(arm+'.json.gz'))['decoder'])
        spec=_decoder(root/'transfer-eval',code,ev)
    else:
        require(os.environ['CUDA_VISIBLE_DEVICES'] in ('0','1','2','3') and e.torch.cuda.device_count()==1
                and os.environ['CUDA_DEVICE_ORDER']=='PCI_BUS_ID','Expected one local GPU')
        spec=e.decoder(ev)
        code=e.decoder_id(spec)
        write(root/'transfer-eval'/'decoders'/(code+'.json'),spec)
        ctx=e.common.engines(e.TAG,'vllm',ev)
    items=[]
    with ctx as (backend,worker):
        if not ingest:
            tok=backend.tokenizer
        for p in probes:
            result=process(root,arm,p,plan,ev,names,dev,spec,backend,worker,tok)
            items.append(result)
            print(arm,p['identity']['step'],len(result['cells']),'cells checked',flush=True)
    if ingest:
        save_gz(HERE/'records'/('generation-'+arm+'.json.gz'),items)


def rows_for(probes,generations,body):
    rows=[]
    require(len(probes)==len(generations)==27,'Incomplete local evaluation')
    for info,r in zip(probes,generations,strict=True):
        ident,res=info['identity'],info['result']
        require(r['probe']==digest(info) and r['driver']==tr.sha(Path(__file__)) and
                r['decoder']==digest(body['decoder']),'Wrong proposal or decoder')
        k=ident['stage']
        n=len(res['panels'][0]['indices'])
        for c in r['cells']:
            check_model(body,k,res['updates'],c)
        by=check_capture(r['cells'],res['updates']['aliases'],k,n)
        pairable=res['original']['chord']>0 and res['matched']['chord'] is not None
        for name,baseline in [('loop','adam'),('global_free','adam')]+([('raw_loop','equal_chord')] if pairable else []):
            result=summarize(by[name],by[baseline])
            rows.append(dict(arm=ident['arm'],stage=k,step=ident['step'],n=n,method=name,baseline=baseline,
                            both_pass=bool(res['original']['accepted'] and res['matched']['accepted']),**result))
    return rows


def report(records=HERE/'records',out=HERE/'report'):
    rows,summary,orig=[],[],[]
    out.mkdir(parents=True,exist_ok=True)
    for h in HOSTS:
        arm=h+'-loop'
        probes=read(records/('transfer-'+arm+'.json.gz'))
        path=records/('generation-'+arm+'.json.gz')
        body=read(records/(arm+'.json.gz'))
        tr.verify(probes,body,verified_events(records,arm,body['training']))
        logs=read(path)
        group=rows_for(probes,logs,body)
        rows.extend(group)
        for name,label in [('loop','跨轮对 Adam'),('global_free','全空间对 Adam'),
                           ('raw_loop','跨轮对同弦长'),('passed','跨轮对同弦长，共同通过')]:
            part=[r for r in group if r['method']==name or
                  (name=='passed' and r['method']=='raw_loop' and r['both_pass'])]
            def pp(col):
                return f'{100*tr.weighted(part,col):+.3f}' if part else '—'
            summary.append([HOSTS[h],label,len(part),pp('new'),pp('old'),*(sum(v[key] for v in part)
                             for key in ('new_won','new_lost','old_won','old_lost'))])
        orig.append([f'[{HOSTS[h]}](../records/{path.name})',sum(len(c['status']) for r in logs for c in r['cells']),
                     tr.sha(path)])
    save(out/'transfer-generation.csv',rows)
    text(out/'transfer-generation.md',['# 同状态下一步更新后的贪心生成',
         '[完整训练结果](README.md) · [同一批题的交叉熵与方向导数](transfer.md) · [逐状态 CSV](transfer-generation.csv)',
         '与一步重放使用相同的 27 个状态及开发题分片。候选均按主实验的 FP32 合并和 BF16 权重写入路径部署，使用同一 vLLM 版本、原生四轮和每项相同的解码上限。相同的参数只解码一次。前两行类型包括回退到 Adam 的状态。同弦长比较只含非零且可配对的原始候选，另列共同通过复核的子集。',
         '新题与旧题列为前者减后者的 pass@1 差，单位为百分点。每个状态先对旧任务平均，再按分片题数加权。后四列为配对答题变化的原始题次数，后期阶段包含更多旧任务，因此旧题原始计数与旧题百分比分母不同。每个宿主完整比较含 2,304 个新题次与 11,520 个旧题次。旧题跨阶段重复。这里不使用生成结果决定任何更新或检查点。',
         table(['宿主','前者与参照','状态','新题','旧题','新题多答对','新题失答','旧题多答对','旧题失答'],summary,2),
         '每个状态的备选更新共享同一参数起点及优化器状态。该实验估计给定轨迹中的单步生成变化。完整顺序训练的分差另列于结果汇总。',
         table(['逐题得分记录','去重后实际生成数','SHA-256'],orig)])


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('arm',nargs='?',choices=['lora-loop','inflora-loop'])
    cli.add_argument('--ingest',action='store_true')
    cli.add_argument('--only',type=int,nargs='+')
    args=cli.parse_args()
    if args.arm:
        decode(**vars(args))
    elif not args.ingest and not args.only:
        report()
    else:
        cli.error('Specify an arm for generation or audit')
