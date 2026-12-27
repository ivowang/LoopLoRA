"""Offline Q/V drift on the same historical input distributions for each native/loop pair."""
import argparse
from itertools import product
import json
import math
import os
from pathlib import Path
import time

import numpy as np
from experiments.lgr.metrics import digest,require
from experiments.lgr.report import save,text,table,fmt
from .report import HERE,HOSTS,read,cube,check_panels
from .transfer_report import sha

PAIR=('adam','loop')
MODELS=(*PAIR,'penalty')


def branches(state,plain):
    if not plain:
        return state
    out={}
    for k,layer in state.items():
        require(len(layer['updates'])==1,'Sequential LoRA requires exactly one pair')
        a,b=layer['updates'][0]
        out[k]={'all':{'branches':[dict(a=a,b=b)]}}
    return out


def mapping(state,width,device):
    """Use FP32 branch products and submission order, then FP64 comparisons."""
    import torch
    M=torch.zeros(len(state),width,width,device=device,dtype=torch.float32)
    for z,layer in zip(M,state.values(),strict=True):
        for a,b in layer['updates']:
            z.addmm_(b.to(device),a.to(device))
    return M.double()


def energy(M,c):
    require(M.dtype==c.dtype and len(M)==2*len(c) and M.shape[1:]==c.shape[1:],'Wrong Q/V layout')
    pair=M.view(len(c),-1,M.size(-1))
    e=float(((pair@c)*pair).sum())
    require(math.isfinite(e) and e>=0.,'Invalid response norm')
    return e


def grouped(rows,k,old=None):
    ids=range(1,k) if old is None else [old]
    labels=set(product(PAIR,PAIR,ids))
    require(len(labels)==len(rows) and {(r['model'],r['source'],r['old']) for r in rows}==labels
            and all(r['stage']==k and 1<=r['old']<k and math.isfinite(r['response']) and
                    r['response']>=0 and math.isfinite(r['energy']) and r['energy']>0 for r in rows),
            'Missing or duplicate matched feature measurement')
    base=float(np.mean([r['energy'] for r in rows]))
    out=dict(shared_energy=base)
    for m in PAIR:
        x=[r for r in rows if r['model']==m]
        own=[r for r in x if r['source']==m]
        pooled=float(np.mean([r['response'] for r in x]))
        out[m+'_pooled']=pooled
        out[m+'_relative']=pooled/base
        out[m+'_self']=float(np.mean([r['response'] for r in own]))
        out[m+'_energy']=float(np.mean([r['energy'] for r in own]))
    return out


def check_anchors(rows):
    base,shared={},{}
    for r in rows:
        i=r['old']
        key=(i,r['model'],r['source']) if i!=1 else (1,)
        require(base.setdefault(key,r['energy'])==r['energy'],'Historical energy changed')
        if i==1:
            require(shared.setdefault((r['model'],r['stage']),r['response'])==r['response'],
                    'Identical first-task inputs with unequal scores')


def fixed_penalty(rows,x,k,base,old=None):
    """Evaluate a third trajectory on exactly the two primary input distributions."""
    ids=range(1,k) if old is None else [old]
    subset=[r for r in rows if r['stage']==k and r['old'] in ids]
    require(len(subset)==2*len(ids) and {(r['source'],r['old']) for r in subset}==set(product(PAIR,ids))
            and all(r['model']=='penalty' and math.isfinite(r['response']) and r['response']>=0.
                    and math.isfinite(r['energy']) and r['energy']>0. for r in subset)
            and math.isfinite(base) and base>0.,'Invalid regularizer measurements')
    pooled=float(np.mean([r['response'] for r in subset]))
    return dict(penalty_pooled=pooled,penalty_relative=pooled/base,
                penalty_retention=float(100*np.mean([x[k-1,j-1]-x[j-1,j-1] for j in ids])))


def run(host):
    import torch
    from experiments.inflora_scaling import engine
    from experiments.loop_correction.prefix import load_backend
    from experiments.loop_correction.train import write
    from . import optimizer,train
    t=time.monotonic()
    device=torch.device('cuda',0)
    plain=host=='lora'
    data={}
    manifests={}
    info={}
    for m in MODELS:
        folder=train.root()/f'{host}-{m}'
        cfg=json.loads((folder/'manifest.json').read_bytes())
        require(cfg==train.configuration(host,m,train.SCHEDULE,engine.identity(train.TAG)),'Training source mismatch')
        sig=manifests[m]=digest(cfg)
        require(json.loads((folder/'complete.json').read_bytes())['signature']==sig,'Expected finished run')
        data[m]={k:train.load_stage(folder,k,sig) for k in range(1,11)}
        info[m]=[json.loads((folder/f'stage-{k}.json').read_bytes())['weights'] for k in range(1,11)]
    require(len({info[m][0] for m in MODELS})==1,'First checkpoint differs')
    stats=[]
    extra=[]
    timing=[]
    with torch.no_grad(),load_backend(train.TAG) as backend:
        e=engine.Learner(train.TAG,backend,mixed=plain)
        pool=engine.train_data(train.TAG,backend)
        require(all(list(d)==list(e.layers) for seq in data.values() for d in seq.values()),'Layer order')
        history=None
        for i in range(1,10):
            start=time.monotonic()
            cov={}
            for m in PAIR:
                if i==1 and m=='loop':
                    cov[m]=cov['adam']
                    continue
                e.bank.restore(branches(data[m][i],plain))
                c,positions=optimizer.calibrate(e,pool[i-1],2048,device)
                cov[m]=c.double()
            history=c.clone() if history is None else history.lerp_(c,1/i)
            saved=train.root()/'snapshots'/f'{host}-loop'/f'history-{i+1}.pt'
            meta=json.loads(saved.with_suffix('.json').read_bytes())
            require(meta['signature']==manifests['loop'] and train.sha(saved)==meta['sha'],'Substituted history')
            original=torch.load(saved,weights_only=True,map_location='cpu',mmap=True)
            require(original['signature']==manifests['loop'] and original['history']['count']==i and
                    torch.equal(history.cpu(),original['history']['c']),'Online and offline input moments differ')
            del original
            for m in MODELS:
                anchor=mapping(data[m][i],2048,device)
                dest=stats if m in PAIR else extra
                base={source:energy(anchor,cc) for source,cc in cov.items()}
                for k in range(i+1,11):
                    change=mapping(data[m][k],2048,device).sub_(anchor)
                    for source,cc in cov.items():
                        dest.append(dict(stage=k,old=i,model=m,source=source,energy=base[source],
                                         response=energy(change,cc)))
                    del change
                del anchor
            e.check_base()
            timing.append(dict(old=i,positions=positions,passes=1 if i==1 else 2,history_exact=True,
                               seconds=time.monotonic()-start))
            print(host,timing[-1],flush=True)
    check_anchors(stats+extra)
    write(train.root()/'cumulative'/(host+'.json'),dict(host=host,signatures=manifests,weights=info,
          driver=sha(Path(__file__)),rows=stats,penalty=extra,timing=timing,elapsed=time.monotonic()-t))


def measure(rows,arrays,k,names,old=None):
    ids=list(range(1,k)) if old is None else [old]
    stats=grouped([r for r in rows if r['stage']==k and r['old'] in ids],k,old)
    for m in PAIR:
        x=arrays[m]
        stats[m+'_retention']=float(100*np.mean([x[k-1,j-1]-x[j-1,j-1] for j in ids]))
    return dict(stage=k,anchor=old,task=names[old-1] if old is not None else 'combined',**stats,
                drift_reduction=stats['adam_relative']-stats['loop_relative'],
                retention_gain=stats['loop_retention']-stats['adam_retention'])


def verify(obj,host,records):
    require(obj['host']==host and len(obj['rows'])==180 and len(obj['timing'])==9 and
            obj['driver']==sha(Path(__file__)),'Wrong drift experiment')
    require(len(obj['penalty'])==90,'Incomplete secondary trajectory')
    check_anchors(obj['rows']+obj['penalty'])
    runs={m:read(records/f'{host}-{m}.json.gz') for m in MODELS}
    check_panels(list(runs.values()))
    for m,r in runs.items():
        train=r['training']
        require(r['arm']==host+'-'+m and digest(train['manifest'])==obj['signatures'][m]
                and [s['weights'] for s in train['stages']]==obj['weights'][m],'Changed weights')
    require(len({obj['weights'][m][0] for m in MODELS})==1,'Not matched at first exit')
    loop=runs['loop']['training']['stages']
    panels={m:cube(r) for m,r in runs.items()}
    def one(k,old=None):
        primary=measure(obj['rows'],panels,k,runs['loop']['tasks'],old)
        extra=fixed_penalty(obj['penalty'],panels['penalty'],k,primary['shared_energy'],old)
        return dict(host=host,**primary,**extra)
    aggregate=[]
    task=[]
    for k in range(2,11):
        b=loop[k-1]['boundary']
        timing=obj['timing'][k-2]
        require(timing['old']==k-1 and timing['positions']==loop[k-2]['boundary']['history_positions']
                and timing['passes']==(1 if k==2 else 2) and timing['history_exact'],'Input coverage changed')
        r=one(k)
        r['error']=abs(r['loop_self']-b['exit_risk'])/r['loop_energy']
        require(r['error']<=2.e-5 and math.isclose(r['loop_energy'],b['prior_energy'],rel_tol=2.e-5),
                'Historical response mismatch')
        aggregate.append(r)
        task.extend(one(k,j) for j in range(1,k))
    return aggregate,task


def report(ingest=False,records=HERE/'records',out=HERE/'report'):
    out.mkdir(exist_ok=True,parents=True)
    total,detail,links=[],[],[]
    for host,label in HOSTS.items():
        path=records/f'cumulative-{host}.json.gz'
        if ingest:
            from experiments.loop_correction.archive import save_gz
            raw=json.loads((Path(os.environ['LOOP_ADAM_ROOT'])/'cumulative'/(host+'.json')).read_bytes())
        else:
            raw=read(path)
        a,b=verify(raw,host,records)
        if ingest:
            save_gz(path,raw)
        total.extend(a)
        detail.extend(b)
        links.append([f'[{label}](../records/{path.name})',f"{raw['elapsed']/60:.1f}",f"{max(t['error'] for t in a):.3g}",sha(path)])
    save(out/'cumulative.csv',total)
    save(out/'cumulative-tasks.csv',detail)
    def display(data,bytask):
        rows=[]
        for r in data:
            scale=lambda x:f"{100*x:.4f}"
            rows.append([HOSTS[r['host']],r['task'] if bytask else r['stage'],
                         scale(r['adam_relative']),scale(r['loop_relative']),scale(r['drift_reduction']),
                         fmt(r['adam_retention'],True),fmt(r['loop_retention'],True),fmt(r['retention_gain'],True)])
        return table(['宿主','旧任务' if bytask else '阶段','Adam 偏移','跨轮偏移','偏移减少','Adam 保留','跨轮保留','保留增益'],rows,2)
    def compare(data):
        return table(['宿主','旧任务','Adam 偏移','跨轮偏移','正则偏移','Adam 保留','跨轮保留','正则保留'],
                     [[HOSTS[r['host']],r['task'] if r['anchor'] else '合计',
                       *(f"{100*r[m+'_relative']:.4f}" for m in MODELS),
                       *(fmt(r[m+'_retention'],True) for m in MODELS)] for r in data],2)
    text(out/'cumulative.md',['# 相同历史输入上的累计响应偏移',
         '[主结果](README.md) · [协议](../README.md#累计响应核对) · [逐阶段 CSV](cumulative.csv) · [逐阶段与旧任务 CSV](cumulative-tasks.csv)',
         '每个旧任务分别用两种方法在刚学完该任务时的模型读取训练池。两份输入二阶矩等权混合，供两种方法共同计分。每种方法均相对于自己刚学完时的 Q/V 增量测量平方响应差。分母为两种方法刚学完时在共同输入上的平均增量能量。合并多项时先分别对分子、分母平均，再求比例。偏移乘 100，偏移减少取 Adam 减跨轮。',
         '保留列为该阶段旧题 pass@1 减去各项刚学完的 pass@1，单位为百分点。保留增益为跨轮减 Adam。偏移减少和保留增益同为正时，对应旧响应偏移更小且生成保留更好。各阶段重复使用同一任务的题目。以下为事后描述。',
         '## 旧任务合计',display(total,False),'## 终点的九个旧任务',display([r for r in detail if r['stage']==10],True),
         '## 在同一组历史输入上计量历史正则的终点偏移',
         '看到历史正则的生成成绩后加入。分子中的适配权重来自历史正则组，输入和分母固定为上述两条主轨迹的平均值。正则组没有提供输入，故这里的正则偏移与其训练中记录的历史目标不同。保留均为终点相对刚学完的得分变化。',
         compare([r for h in HOSTS for r in total+detail if r['stage']==10 and r['host']==h]),
         '## 与训练记录的核对',
         '另在跨轮组自己的历史输入上复算训练时记录的响应偏移。跨轮组每阶段的 FP32 输入二阶矩与训练时保存的值逐位一致。将 FP32 适配增量提升至 FP64 后直接计算逐任务响应差，再与训练时汇总计算的误差核对。最后一列之前的最大差取绝对误差除以各阶段的历史平均能量。每个宿主共 17 次整池无梯度前向，首项模型相同只读取一次，额外 27,200 题次均发生在训练完成后。',
         table(['记录','耗时 min','最大归一化差','SHA-256'],links)])


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('host',nargs='?',choices=tuple(HOSTS))
    cli.add_argument('--ingest',action='store_true')
    args=cli.parse_args()
    if args.host and not args.ingest:
        run(args.host)
    elif not args.host:
        report(args.ingest)
    else:
        cli.error('Use --ingest with completed results for both hosts')
