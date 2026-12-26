"""Offline check of the full, frozen 1,600-step history. No raw training IDs."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import gzip
from hashlib import sha256
import json
import multiprocessing
import os
from pathlib import Path

import numpy as np

from . import finite_report, pressure
from .metrics import digest, require
from .report import HERE, save, table, text

ROOT=HERE/'records'/'256000'
PATH=ROOT/'trajectory.json.gz'


def displacement(slots,pre,post,start,end):
    """Telescope all transitions, keeping the two committed-model edges distinct."""
    idx=np.asarray(slots)
    a,b,s,e=(np.asarray(v,float) for v in (pre,post,start,end))
    n=s.size
    require(n>0 and a.shape==b.shape==idx.shape==(a.size,) and s.shape==e.shape==(n,)
            and all(np.isfinite(t).all() and (t>=0).all() for t in (a,b,s,e))
            and np.issubdtype(idx.dtype,np.integer) and np.array_equal(np.unique(idx),np.arange(n))
            and np.all(np.bincount(idx)==a.size//n), 'Incomplete visit history')
    order=np.argsort(idx,kind='stable').reshape(n,-1)
    a,b=a[order],b[order]
    def high(t):
        return (t>.01).astype(int)
    def transitions(x,y):
        d=high(y)-high(x)
        return int((d>0).sum()),int((d<0).sum())
    left=a[:,0]-s
    right=e-b[:,-1]
    selected=(b-a).sum(1)
    gap=(a[:,1:]-b[:,:-1]).sum(1)
    require(np.allclose(e-s,left+selected+gap+right,rtol=0.,atol=1.e-10), 'Risk change unbalanced')
    result=dict(visits=a.shape[1],before=float(s.mean()),after=float(e.mean()),head=float(left.mean()),
                selected=float(selected.mean()),gaps=float(gap.mean()),tail=float(right.mean()),
                net=float((e-s).mean()),above_before=int(high(s).sum()),above_after=int(high(e).sum()))
    for name,x,y in [('selected',a,b),('gap',b[:,:-1],a[:,1:]),
                     ('edge',np.r_[s,b[:,-1]],np.r_[a[:,0],e])]:
        result[name+'_up'],result[name+'_down']=transitions(x,y)
    require(result['above_after']-result['above_before']==
            sum(result[k+'_up']-result[k+'_down'] for k in ('selected','gap','edge')),
            'Threshold crossings do not telescope')
    return result


def transition(step):
    pre,full,post=[np.array(step[k],np.float32) for k in ('before','full','after')]
    require(pre.shape==full.shape==post.shape==(len(pre),) and all(
            np.isfinite(x).all() and (x>=0).all() for x in (pre,full,post)), 'Broken measured risks')
    limit=np.maximum(pre,np.float32(.01))+np.float32(1.e-6)
    scale=step['scale']
    require(scale in (1.,.5,.25,.125,0.) and (step['checked'] or scale==1.)
            and (not step['checked'] or (post<=limit).all())
            and (scale==1. or (full>limit).any())
            and (scale!=1. or np.array_equal(full,post))
            and (scale!=0. or np.array_equal(pre,post)), 'Inconsistent acceptance decision')
    return dict(full=int((full>limit).sum()),after=int((post>limit).sum()))


def excess(before,after):
    a,b=[np.asarray(v,dtype=np.float32) for v in (before,after)]
    require(a.shape==b.shape and a.size>0 and np.isfinite(a).all() and np.isfinite(b).all(),
            'Incomplete risk readings')
    delta=b-(np.maximum(a,np.float32(.01))+np.float32(1.e-6))
    high=delta[delta>0].astype(float)
    return dict(violations=high.size,median_excess=float(np.median(high)) if high.size else None,
                max_excess=float(high.max()) if high.size else None,over_milli=int((high>.001).sum()),
                over_cent=int((high>.01).sum()))


def read(path):
    return json.loads(gzip.decompress(path.read_bytes()))


def key(path):
    return sha256(path.read_bytes()).hexdigest()


def check_window(step,v):
    require(step['original']==v['exact'] and step['scale']==v['scale'] and step['g']==v['g']
            and digest(step['game'])==digest(v['game'])
            and np.allclose(step['before'],v['risk'],rtol=1.e-6,atol=1.e-8)
            and np.allclose(step['full'],v['updates']['loop']['observed'],rtol=1.e-6,atol=1.e-8),
            'Disagreement with earlier replay')


def verify(record,windows):
    """Bind all updates to the training receipt, and 64 of them to independent finite readouts."""
    official=read(ROOT/'fork-loop.json.gz')['training']
    ref=official['completion']
    require(record['window']==key(finite_report.RECORD) and
            record['training']==windows['training']==ref['records'] and
            record['signature']==windows['signature']==windows['anchors']['signature']==ref['signature'] and
            record['finite']==windows['anchors']['source'], 'Incompatible source trajectory')
    steps=record['steps']
    require(len(steps)==1600 and all(
        s['g']==12800+j and s['checked']==(j==1 or j%16==0) and len(s['slots'])==len(s['before'])==8
        for j,s in enumerate(steps,1)), 'Expected 1,600 updates on eight old tasks')
    for b in official['diagnostics']:
        stop=b['g']-12800
        block=steps[stop-b['steps']:stop]
        require(sum(s['zero'] for s in block)==b['zero'] and sum(s['checked'] for s in block)==b['checks']
                and sum(s['scale']<1 for s in block)==b['reduced']
                and np.allclose(np.mean([s['before'] for s in block],axis=0),b['risk'],rtol=1.e-6,atol=1.e-8)
                and abs(sum(s['game']['chosen'] for s in block)-b['gain'])<1.e-5,
                'Training summary differs from logged block')
    for w,cut in zip(windows['windows'],finite_report.CUTS,strict=True):
        require(w['cut']==cut and w['signature']==record['signature'] and
                [s['g'] for s in w['steps']]==list(range(12801+cut,12817+cut)), 'Wrong window')
        for v in w['steps']:
            check_window(steps[v['g']-12801],v)
    return [transition(s) for s in steps]


def task_game(row):
    try:
        return dict(g=row['g'],digest=digest(row['game']),**pressure.shapley(row['game']))
    except (ValueError, ArithmeticError) as exc:
        raise ArithmeticError(f"Subset solve failed on step {row['g']}") from exc


def archive(source,workers):
    from . import trajectory
    from experiments.loop_correction.archive import save_gz
    data=read(source/'diagnostic'/'trajectory.json.gz')
    require(data['code']==key(Path(trajectory.__file__)),'Changed replay code')
    verify(data,read(finite_report.RECORD))
    events=source/'fork'/'256000'/'loop'/'events.jsonl'
    history=[json.loads(line) for line in events.read_bytes().splitlines()]
    require(data['training']==digest(history), 'Wrong optimizer records')
    keys=[sorted({r['old_ids'][j] for r in history}) for j in range(8)]
    require(all(len(group)==32 for group in keys), 'Wrong memory size')
    for r,e in zip(data['steps'],history,strict=True):
        finite_report.check_game(r['game'],e)
        require(digest(e)==r['original'] and r['scale']==e['scale']
                and r['slots']==trajectory.positions(keys,e['old_ids'])
                and np.allclose(r['before'],e['risk'],rtol=1.e-6,atol=1.e-8)
                and (not e['checks'] or np.allclose(r['after'],e['measured'],rtol=1.e-6,atol=1.e-8)),
                'Different old example or update')
    with ProcessPoolExecutor(workers,mp_context=multiprocessing.get_context('spawn')) as pool:
        costs=[]
        for k,entry in enumerate(pool.map(task_game,data['steps'],chunksize=4),1):
            costs.append(entry)
            if k%100==0:
                print('solved every subset through',k,flush=True)
    save_gz(PATH,dict(data,costs=costs,seal=digest([data['steps'],costs])))


def aggregate(data,windows,names):
    steps=data['steps']
    require(data['seal']==digest([steps,data['costs']]),'Changed audit record')
    measured=verify(data,windows)
    anchor=windows['anchors']
    costs=data['costs']
    require(len(costs)==len(steps) and all(s['g']==c['g'] and digest(s['game'])==c['digest']
            and abs(s['game']['chosen']-c['all'])<1.e-6 and c['min_loss']>=-1.e-6
            and len(c['shares'])==len(c['alone'])==8
            and abs(sum(c['shares'])-c['unrestricted']+c['all'])<1.e-9
            for s,c in zip(steps,costs,strict=True)), 'Changed constraint attribution')
    pressure_rows=pressure.influence(costs,400,100)
    total=pressure_rows[0]
    task_rows=[]
    for j,task in enumerate(names):
        def field(k):
            return [r[k][j] for r in steps]
        stats=displacement(field('slots'),field('before'),field('after'),anchor['before'][j],anchor['after'][j])
        require(stats['visits']==50, 'Unequal visit counts')
        task_rows.append(dict(j=j+1,task=task,share=total['share'+str(j)],**stats,
                              **excess(field('before'),field('after'))))
    checks=[]
    for name,flag in [('all',None),('checked',True),('unchecked',False)]:
        pairs=[(s,x) for s,x in zip(steps,measured) if flag is None or s['checked']==flag]
        item=dict(group=name,n=len(pairs),zero=sum(x['scale']==0. for x,_ in pairs),
                  reduced=sum(x['scale']<1. for x,_ in pairs))
        for k in ('full','after'):
            item[k+'_steps']=sum(y[k]>0 for _,y in pairs)
            item[k+'_items']=sum(y[k] for _,y in pairs)
        item.update(excess([x['before'] for x,_ in pairs],[x['after'] for x,_ in pairs]))
        require(item['violations']==item['after_items'],'Inconsistent observed excess')
        checks.append(item)
    require(sum(r['violations'] for r in task_rows)==checks[0]['violations'],'Unassigned violations')
    return task_rows,checks


def render(output=HERE/'report'):
    data=read(PATH)
    names=read(ROOT/'fork-loop.json.gz')['tasks'][:8]
    rows,checks=aggregate(data,read(finite_report.RECORD),names)
    save(output/'trajectory-tasks.csv',rows)
    save(output/'trajectory-steps.csv',checks)
    costs=data['costs']
    retries=[(c['g'],r) for c in costs for r in c.get('recoveries',[])]
    require(all(-1.e-9<=r['gap']<=1.e-8 and 0<=r['violation']<=1.e-9 for _,r in retries),
            'Uncertified recovered subset')
    err=max(abs(s['game']['chosen']-c['all']) for s,c in zip(data['steps'],costs,strict=True))
    note=(f"共 {2*256*len(costs):,} 个子问题，含合并方向的对照。"
          f"全部约束下的局部目标与当时记录的最大绝对差为 {err:.3g}。"
          f"逐项加入约束后，目标下降量的最小值为 {min(r['min_loss'] for r in costs):.3g}。"
          "理论下界为零，数值检查容差为 $10^{-6}$。")
    for g,r in retries:
        local='、'.join(str(i+1) for i in r['omitted'])
        note+=(f"第 {g-12800:,} 步子集 {r['subset']} 发生数值失败。"
               f"复算时证明原第 {local} 行在更新球内冗余，并复核所有原约束。"
               f"最大可行性误差为 {r['violation']:.3g}，目标值与支持上界的差为 {r['gap']:.3g}。"
               "[离线核验规则](../README.md#整段重放与累计风险)")
    a,b=[np.mean([r[k] for r in costs]) for k in ('unrestricted','all')]
    bound=table(['核验','步数','缩步','至零','完整步超限步数','完整步超限题次','实际超限步数','实际超限题次'],
        [[name,row['n'],row['reduced'],row['zero'],row['full_steps'],row['full_items'],
          row['after_steps'],row['after_items']] for row,name in zip(checks,['全部','有','无'],strict=True)])
    budget=table(['任务','约束贡献 %','入口','首次前','抽中时','两次抽中之间','末次后','总变化','终点'],
        [[r['task'],f"{r['share']:.2f}",*[f"{r[k]:.5f}" for k in ('before','head','selected','gaps','tail','net','after')]]
         for r in rows])
    levels=table(['任务','入口高','抽中时 ↑ / ↓','两次抽中之间 ↑ / ↓','两端 ↑ / ↓','终点高'],
        [[r['task'],r['above_before'],*[str(r[k+'_up'])+' / '+str(r[k+'_down']) for k in ('selected','gap','edge')],
          r['above_after']] for r in rows])
    def number(v):
        return '—' if v is None else f"{v:.6f}"
    severity=table(['旧任务','超限题次','超额中位数','超额最大值','超额 > 0.001','超额 > 0.01'],
        [[r.get('task','合计'),r['violations'],number(r['median_excess']),number(r['max_excess']),
          r['over_milli'],r['over_cent']] for r in [*rows,checks[0]]])
    drift=table(['缓存题均值','首次前','抽中时','两次抽中之间','末次后','总变化'],
        [['全部 256 题',*[f"{np.mean([r[k] for r in rows]):.5f}" for k in ('head','selected','gaps','tail','net')]]])
    text(output/'trajectory.md',['# 完整重放第九项的 1,600 次更新',
        '[结果入口](README.md) · [局部对照](finite.md) · [分项数据](trajectory-tasks.csv) · [实测超限](trajectory-steps.csv)',
        '在 64 个状态中观测到约束代价集中后追加。按原批次、动量和随机符号重放第九项，'
        '核对全部 1,600 条原始记录、四个历史断点的因子和动量、终点因子。'
        '增加的前向只读取旧题，未改变任何训练更新。',
        '## 预测上限和实际写入',
        '每步各读八项中的一道旧训练题，共 12,800 个题次。完整步使用缩步前的提议，实际步使用原轨迹接受的更新。'
        '对每题比较更新后的风险与 $\\max(0.01,R_{\\mathrm{pre}})+10^{-6}$。缩步含缩至零。',
        bound,'下表只取实际写入后超过当步上限的题次。超额为实测风险减去该题当步上限。'
        '每个任务共 1,600 个题次，一道题可多次超限。最后两列按超额大小计数，0.001 和 0.01 为事后描述阈值。',
        severity,'## 约束代价及各旧任务的累计风险变化',
        '每一步重新求解全部 256 个旧题约束子集，固定含八道旧题的修复方向与候选空间。'
        f'平均一阶下降量由无旧题约束时的 {a:.6f} 变为 {b:.6f}。按 Shapley 值分配这些差额之和。'
        '贡献基于缩步前的局部目标。风险项基于实际写入的提议，单位为每道题在训练全程的累计变化，正值表示偏离退出时的教师。',
        budget,drift,
        '每项的 32 道缓存题各出现 50 次。首次前为第一次更新前的风险减去合并模型入口风险，抽中时为 50 次更新前后之差的累计，'
        '两次抽中之间为 49 个间隔的累计，末次后为合并模型终点减去最后一次更新后的风险。逐题验证四项之和等于总变化，再按题取均值。'
        '间隔与两端的读数也可能受同批样本或合并时舍入影响。',
        '## 相邻读数分处 0.01 两侧的次数',
        '高指风险大于 0.01。上箭头为低转高，下箭头为高转低。只比较相邻两次读数，期间多次跨线可能相互抵消。'
        '每道题可重复统计，表中两端合计首次前与末次后。',
        levels,*pressure.influence_text(costs,names,output,400,100,'trajectory-windows.csv'),
        '## 数值核验',note])


if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('--archive',action='store_true')
    cli.add_argument('--workers',type=int,default=4,choices=range(1,9))
    args=cli.parse_args()
    if args.archive:
        archive(Path(os.environ['LGR_ROOT']),args.workers)
    render()
