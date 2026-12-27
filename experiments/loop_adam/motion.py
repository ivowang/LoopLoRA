"""Compare full path lengths with changes between two adjacent raw checkpoints."""
import argparse
from itertools import pairwise
import json
import math

import numpy as np

from experiments.lgr.metrics import digest, require
from experiments.lgr.report import save,table,text
from .report import HERE, ORDER, label, read, select_arms, selection_options, verified_events


def displacements(before,after,plain):
    """D in trainable factor coordinates and norm of the effective change in Q/V."""
    require(list(before)==list(after) and len(after)>0,'Projection layout changed')
    factor,effective=[],[]
    for key in after:
        old,new=before[key]['updates'],after[key]['updates']
        if plain:
            require(len(old)==len(new)==1,'Shared LoRA branch expected')
            a,b,x,y=[np.asarray(t,dtype=np.float64) for t in (*old[0],*new[0])]
            require(a.shape==x.shape and b.shape==y.shape,'Shared factor shape changed')
            factor.extend([np.sum((x-a)**2),np.sum((y-b)**2)])
            # yx - ba = [y,-b] [x;a]. No layer-size dense matrices needed.
            x,y=np.concatenate((x,a)),np.concatenate((y,-b),axis=1)
        else:
            require(len(new)-len(old) in (0,1) and all(np.array_equal(x,y)
                    for lhs,rhs in zip(old,new[:len(old)],strict=True)
                    for x,y in zip(lhs,rhs,strict=True)),'Older InfLoRA update changed')
            if len(new)==len(old):
                continue
            # The newly trained output starts at zero. Its fixed input does not move.
            x,y=[np.asarray(t,dtype=np.float64) for t in new[-1]]
            factor.append(np.sum(y*y))
        effective.append(np.sum((x@x.T)*(y.T@y)))
    return math.sqrt(math.fsum(factor)),math.sqrt(max(0.,math.fsum(effective)))


def travel(rows,distance):
    def loss(part):
        return math.fsum(r['ce']*r['tokens'] for r in part)/sum(r['tokens'] for r in part)
    path=math.fsum(r['motion'] for r in rows)
    rss=math.sqrt(math.fsum(r['motion']**2 for r in rows))
    require(path>0 and rss>0 and 0<=distance<=path*(1+1e-5),'Invalid path metrics')
    angles=[]
    for r in rows:
        if r.get('accepted'):
            q=r['motion']/r['radius']
            cosine=(1+q*q-r['shift']**2)/(2*q)
            require(abs(cosine)<=1+1e-6,'Inconsistent accepted step geometry')
            angles.append(math.degrees(math.acos(max(-1.,min(1.,cosine)))))
    return dict(path=path,rss=rss,fraction=100*distance/path,relative=distance/rss,
                accepted=len(angles),angle=float(np.median(angles)) if angles else None,
                first_ce=loss(rows[:400]),last_ce=loss(rows[-400:]))


def response_percent(boundary,has_history):
    if not has_history:
        require('exit_risk' not in boundary,'Native trajectory unexpectedly has history')
        return None
    old=boundary.get('prior_energy')
    value=boundary.get('exit_risk')
    require(old is not None and math.isfinite(old) and old>0 and value is not None and math.isfinite(value),
            'Missing previous response or energy')
    return 100*value/old


def collect(arms,through):
    import torch
    from experiments.inflora_scaling import protocol
    from . import audit,train
    plan=protocol.plan(train.TAG,train.N)
    sizes=protocol.lengths(train.TAG)
    require(2<=through<=10 and plan.key==train.SCHEDULE==digest(plan.batches),'Different course')
    entries=[]
    for arm in arms:
        folder=train.root()/arm
        tr,hist=audit.training(folder,plan,sizes,partial=through<10)
        require(len(tr['stages'])>=through,'Incomplete stage')
        def load(k):
            return torch.load(folder/f'stage-{k}.pt',map_location='cpu',weights_only=True)
        before=load(1)
        for left,right in pairwise(tr['stages'][:through]):
            k=right['stage']
            after=load(k)
            d,w=displacements(before,after,arm.startswith('lora-'))
            rows=hist[(k-1)*1600:k*1600]
            entries.append(dict(arm=arm,stage=k,start=left['weights'],end=right['weights'],
                                distance=d,increment=w,journal=digest(rows),
                                response_pct=response_percent(right['boundary'],not arm.endswith('-adam')),
                                **travel(rows,d)))
            before=after
        print(arm,'through stage',through,flush=True)
    return dict(through=through,arms=arms,entries=entries)


def recheck(data,records):
    through,arms,entries=data['through'],data['arms'],data['entries']
    require(2<=through<=10 and [(r['arm'],r['stage']) for r in entries]==
            [(arm,k) for arm in arms for k in range(2,through+1)],'Incomplete movement archive')
    for arm in arms:
        path=records/(arm+'.json.gz')
        if not path.exists() and through<10:
            continue
        body=read(path)
        tr=body['training']
        hist=verified_events(records,arm,tr)
        for q in entries:
            if q['arm']!=arm:
                continue
            k=q['stage']
            rows=hist[(k-1)*1600:k*1600]
            require(q['start']==tr['stages'][k-2]['weights'] and q['end']==tr['stages'][k-1]['weights']
                    and q['journal']==digest(rows)
                    and q['response_pct']==response_percent(tr['stages'][k-1]['boundary'],not arm.endswith('-adam')),
                    'Movement is from different weights or steps')
            for key,value in travel(rows,q['distance']).items():
                require(q[key]==value or (q[key] is not None and value is not None
                        and math.isclose(value,q[key],rel_tol=1e-10,abs_tol=1e-12)), 'Movement mismatch')
            if through==10:
                c,=[c for c in body['cells'] if c['k']==c['position']==k]
                q['immediate']=100*c['score']


def run(ingest=False,primary=False,controls=None,through=10,records=HERE/'records',out=HERE/'report'):
    file=records/'motion.json'
    if ingest:
        data=collect(select_arms(primary,controls),through)
        checks=json.dumps(data,sort_keys=True,allow_nan=False,separators=(',',':'))+'\n'
    else:
        require(not primary and controls is None and through==10,'Only specify scope when reading the raw checkpoints')
        data=json.loads(file.read_bytes())
    require(tuple(data['arms'])==tuple(a for a in ORDER if a in data['arms']) and len(data['arms'])>=4,
            'Unexpected movement archive')
    recheck(data,records)
    if ingest:
        file.write_text(checks)
    rows=data['entries']
    complete=data['through']==10
    out.mkdir(exist_ok=True,parents=True)
    save(out/'motion.csv',rows)
    def value(x):
        return '—' if x is None else f'{x:.3f}'
    def detail(items):
        return table(['更新','阶段','总长 L','净位移 D','D/L %','D/S','Q/V 变化','转角 °','响应偏移 %','末 400 步 CE']+
                     (['即时分数'] if complete else []),
                     [[label(r['arm']),r['stage'],*[value(r[name]) for name in
                       ('path','distance','fraction','relative','increment','angle')],
                       '—' if r['response_pct'] is None else f"{r['response_pct']:.4g}",f"{r['last_ce']:.4g}",
                       *([f"{r['immediate']:.2f}"] if complete else [])] for r in items])
    lines=['# 同样长的一步，累积后走了多远',
           '[成绩](README.md) · [接收与回退](training.md) · [逐阶段 CSV](motion.csv) · [核验记录](../records/motion.json) · [计算](../motion.py)',
           '事后诊断。比较每项的 1,600 个实际更新。第 1 项没有历史约束，从第 2 项开始统计。顺序 LoRA 的净位移 D 是共享 A、B 训练前后差的联合范数。InfLoRA 的输入方向固定，历史分支冻结，D 等于本项从零初始化的所有输出因子的联合范数。Q/V 变化是该项前后有效适配矩阵之差的联合 Frobenius 范数。两种宿主的参数坐标不同。',
           r'记第 $t$ 步实际写入的因子增量为 $s_t$，$L=\sum_t\|s_t\|$，$S=\sqrt{\sum_t\|s_t\|^2}$，$D=\|\sum_t s_t\|$。因此 $D^2-S^2=2\sum_{t<u}\langle s_t,s_u\rangle$。D/S 小于 1 表示阶段内成对内积之和为负，大于 1 表示为正。该等式不区分相邻与相距较远的步骤。',
           '转角是实际接受的提议与同状态原生 Adam 步夹角的中位数。每一步约束仅在同一状态下比较两个提议。不同轨迹后续状态改变，路径总长可以不同。末 400 步 CE 按答案 token 数加权，未包含历史正则。',
           r'响应偏移用本阶段退出时的历史响应误差除以该阶段开始时的历史响应能量，记作 $100\mathcal R/\sum_\ell b_\ell$。每组使用自己先前各项的历史输入与锚点。该百分数可以超过 100，原生 Adam 没有在训练中计算这个统计量。Q/V 变化直接比较相邻阶段的有效权重，响应偏移则使用全部旧阶段的输入分布。',
           '表中响应偏移使用训练日志的 FP32 历史统计，极小读数可能受相近数相减时的舍入影响。InfLoRA 全空间组第二项的日志值为 0.00005508%，直接用新分支和首项输入二阶矩复算为 0.00005456%。[精度复核](../README.md#全空间组的微小响应读数)']
    if complete:
        summary=[]
        for arm in data['arms']:
            subset=[r for r in rows if r['arm']==arm]
            summary.append([label(arm),sum(r['relative']<1 for r in subset),
                            *(value(float(np.median([r[key] for r in subset]))) for key in
                              ('path','distance','fraction','relative','increment'))])
        lines.extend(['## 第 2 至 10 阶段',
                      '第一列数字为 D/S 小于 1 的阶段数，其余各列分别取九个阶段的中位数。下方各表的即时分数为开发集 pass@1 百分数。',
                      table(['更新','内积和为负','总长 L','净位移 D','D/L %','D/S','Q/V 变化'],summary)])
    else:
        lines.append('阶段性记录。只含已封存训练步骤和相邻阶段权重的统计，不含未完成训练流的评测结果。')
    for k in range(2,data['through']+1):
        lines+=['## 第 '+str(k)+' 阶段',detail([r for r in rows if r['stage']==k])]
    text(out/'motion.md',lines)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--ingest',action='store_true')
    cli.add_argument('--through',type=int,default=10)
    selection_options(cli)
    run(**vars(cli.parse_args()))
