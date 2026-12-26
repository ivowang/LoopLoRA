"""Follow the next appearance of the same old training example after a measured check."""
import argparse
from collections import Counter
import gzip
import json
import os
from pathlib import Path

import numpy as np

from .metrics import digest, require
from .report import HERE, METHODS, label, save, table, text

EPS, TOL = .01, .000001
FIELDS=('reads','pairs','delay','moves','safe','crossed','recovered','increase')


def count(events, signature):
    require(digest(events)==signature, 'Different training events')
    groups,waiting={},{}
    moves=0
    for row in events:
        g,k=row['g'],row['stage']
        require(len(row['old_ids'])==len(row['risk'])==k-1,'Missing task')
        if row['checks']:
            require(len(row['measured'])==k-1, 'Missing measured risk')
        for i,(j,risk) in enumerate(zip(row['old_ids'],row['risk'],strict=True)):
            key=(k,i,j)
            if key in waiting:
                total,start,step,prior=waiting.pop(key)
                require(g>step and 0<=moves-prior<=g-step-1, 'Broken update order')
                safe=start<=EPS+TOL
                now_safe=risk<=EPS+TOL
                total.update(pairs=1,delay=g-step-1,moves=moves-prior,safe=int(safe),
                             crossed=int(safe and not now_safe),recovered=int(not safe and now_safe),
                             increase=int(risk>max(EPS,start)+TOL))
            if row['checks']:
                measured=row['measured'][i]
                require(measured<=float(np.float32(max(EPS,risk))+np.float32(TOL)), 'Invalid check')
                total=groups.setdefault((k,i+1,int(row['motion']==0)),Counter())
                total['reads']+=1
                waiting[key]=(total,measured,g,moves+int(row['motion']>0))
        moves+=int(row['motion']>0)
    return [dict(k=k,old=j,zero=zero,**{f:group[f] for f in FIELDS})
            for (k,j,zero),group in sorted(groups.items())]


def summarise(rows):
    sums={f:sum(r[f] for r in rows) for f in FIELDS}
    require(0<=sums['crossed']<=sums['safe']<=sums['pairs']<=sums['reads']
            and 0<=sums['recovered']<=sums['pairs']-sums['safe'] and 0<=sums['moves']<=sums['delay']
            and sums['crossed']<=sums['increase']<=sums['pairs'], 'Inconsistent pairing')
    return sums


def read_archive(name):
    path=HERE/'records'/'256000'/(name+'.json.gz')
    if not path.exists() or name.split('-')[0] not in ('fork','stream'):
        return None
    data=json.loads(gzip.decompress(path.read_bytes()))
    if data['arm'] in ('plain','replay'):
        return None
    require(data['method']==name and data['n']==256000,'Different training run')
    return data


def archive(path):
    items={}
    for name in METHODS:
        item=read_archive(name)
        if item is None:
            continue
        sig=item['training']['completion']['records']
        f=Path(os.environ['LGR_ROOT'])/item['scope']/'256000'/item['arm']/'events.jsonl'
        rows=count([json.loads(line) for line in f.read_bytes().splitlines()],sig)
        items[name]=dict(signature=sig,rows=rows)
    require(items,'No training data')
    path.write_bytes(gzip.compress(json.dumps(items,sort_keys=True).encode(),mtime=0))


def render(path,output):
    items=json.loads(gzip.decompress(path.read_bytes()))
    sequence,stages,points=[],[],[]
    for name in METHODS:
        if name not in items:
            continue
        data=read_archive(name)
        require(data and items[name]['signature']==data['training']['completion']['records'],
                'Unmatched replay signatures')
        rows=items[name]['rows']
        names=data['tasks']
        for r in rows:
            points.append(dict(method=name,current=names[r['k']-1],task=names[r['old']-1],**r))
        for k in sorted({r['k'] for r in rows}):
            group=summarise([r for r in rows if r['k']==k])
            stages.append(dict(method=name,k=k,task=names[k-1],**group))
        for zero in (None,0,1):
            group=summarise([r for r in rows if zero is None or r['zero']==zero])
            sequence.append(dict(method=name,zero=zero,**group))
        for k in {b['k'] for b in data['training']['diagnostics']}:
            checks=sum(b['checks'] for b in data['training']['diagnostics'] if b['k']==k)
            for j in range(1,k):
                require(sum(r['reads'] for r in rows if r['k']==k and r['old']==j)==checks, 'Incomplete checks')
    save(output/'revisit.csv',sequence)
    save(output/'revisit-stages.csv',stages)
    save(output/'revisit-tasks.csv',points)
    def view(rows,head,key):
        output=[]
        for r in rows:
            p=r['pairs']
            averages=[f"{r[v]/p:.1f}" if p else '—' for v in ('delay','moves')]
            output.append([r[key],r['reads'],p,*averages,r['safe'],r['crossed'],r['recovered'],r['increase']])
        return table([head,'核验题次','配对','间隔','非零更新','起点低','低转高','高转低','超过上限'],output)
    doc=['# 间隔核验后再次抽到同一道旧题',
         '[结果入口](README.md) · [汇总](revisit.csv) · [逐阶段](revisit-stages.csv) · [逐任务及步长](revisit-tasks.csv)',
         '同一训练阶段内，将每次实测后的旧题风险与该题下一次被抽到时、更新前的风险配对。'
         '从实测后的状态开始，零步沿用原读数。下次不必恰好碰上核验步。跨阶段和没有下次的题不配对。'
         '只纳入带间隔核验的训练组。题次可能重复，配对数不等于不同题数。',
         '间隔为两个端点之间的平均优化步数，非零更新只计其中实际有因子位移的步。'
         '低指风险不超过 0.010001。低转高、高转低为两次读数跨过此线的次数。'
         '超过上限指下次读数大于 $\\max(0.01,R_{\\mathrm{after}})+10^{-6}$，也包含起点已高的情况。',
         '原始日志保留当时的批次和计算精度，配对两端可能有不同的同批样本。'
         '核验固定在首步和每 16 步，抽题按周期置换。两种周期可能对齐，因此间隔只代表有实测记录的这批起点。'
         '下表统计抽到的训练题，未用于选择参数或评测开发集。']
    for scope,title in [('fork','同一前缀下的第九项'),('stream','独立十任务流')]:
        vals=[dict(r,method=label(r['method'])) for r in sequence if r['method'].startswith(scope+'-')
              and r['zero'] is None]
        if vals:
            doc+=['## '+title,view(vals,'方法','method')]
    loop=[r for r in stages if r['method']=='stream-loop']
    if loop:
        doc+=['## LGR 各阶段',view(loop,'当前任务','task')]
    text(output/'revisit.md',doc)


if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('--archive',action='store_true')
    p=HERE/'records'/'256000'/'revisit.json.gz'
    if cli.parse_args().archive:
        archive(p)
    render(p,HERE/'report')
