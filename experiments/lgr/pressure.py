"""Exact subset enumeration for the eight history constraints on frozen LGR steps."""
import argparse
import gzip
import json
from math import comb, fsum

import numpy as np

from .finite_report import RECORD
from .metrics import digest, require
from .report import HERE,save,table,text


def shapley(game):
    from looplora.lgr_solve import solve
    gram,gain,h,q,b = [np.asarray(game[k],dtype=float) for k in ('gram','gain','linear','quad','limits')]
    n=len(b)
    require(1<=n<=8,"Unexpected number of old tasks")
    values=np.empty(1<<n)
    for subset in range(1<<n):
        keep=(subset & (1 << np.arange(n)))>0
        v=0.
        for cols in [np.arange(len(gain)),np.array([0,len(gain)-1])]:
            d=gain[cols]
            try:
                coeff=solve(gram[cols][:,cols],d,h[keep][:,cols],q[keep][:,cols][:,:,cols],b[keep],game['radius'])
            except (ArithmeticError,ValueError) as exc:
                raise ArithmeticError(f"Failed subset {subset:08b} with columns {cols.tolist()}") from exc
            v=max(v,float(d@coeff))
        values[subset]=v
    require(abs(values[-1]-game['chosen'])<1.e-6, "Frozen full solution mismatch")
    shares,alone=[],[]
    minimum=0.
    for i in range(n):
        mask=1<<i
        avg=0.
        for s in range(1<<n):
            if s&mask:
                continue
            loss=values[s]-values[s|mask]
            minimum=min(minimum,loss)
            avg+=loss/(n*comb(n-1,s.bit_count()))
        shares.append(avg)
        alone.append(values[-1-mask]-values[-1])
    require(abs(sum(shares)-(values[0]-values[-1]))<1.e-9 and minimum>=-1.e-6,
            "Unresolved numerical error in the constrained subproblems")
    return dict(shares=shares,alone=alone,all=values[-1],unrestricted=values[0],min_loss=minimum)


def solve_all():
    data=json.loads(gzip.decompress(RECORD.read_bytes()))
    out=[]
    for w in data['windows']:
        for r in w['steps']:
            try:
                analysis=shapley(r['game'])
            except (ArithmeticError,ValueError) as exc:
                raise ArithmeticError(f"Failed frozen step {r['g']}") from exc
            out.append(dict(g=r['g'],digest=digest(r['game']),**analysis))
    (RECORD.parent/'constraints.json').write_text(json.dumps(out,sort_keys=True,allow_nan=False)+'\n')


def influence(records, width, top):
    """Keep whole chronological blocks intact. Also show sensitivity to extreme states."""
    size=len(records)
    require(0<top<size and 0<width<size and size%width==0 and
            all(a['g']<b['g'] for a,b in zip(records,records[1:])), 'Invalid influence windows')
    work=np.asarray([r['unrestricted'] for r in records])
    cost=work-np.asarray([r['all'] for r in records])
    shares=np.asarray([r['shares'] for r in records])
    require(cost.sum()>0 and np.allclose(cost,shares.sum(1),atol=1.e-9,rtol=0.), 'Unbalanced cost')
    ids=np.arange(size)
    extreme=np.argsort(-cost,kind='stable')[:top]
    cases=[('all',ids),('trim',np.delete(ids,extreme))]
    for i in range(size//width):
        cases.append((f'block{i+1}',ids[ids//width==i]))
        cases.append((f'omit{i+1}',ids[ids//width!=i]))
    items=[]
    for name,idx in cases:
        loss=cost[idx].sum()
        local=100*shares[idx].sum(0)/loss if loss>1.e-12 else [None]*shares.shape[1]
        items.append(dict(subset=name,count=len(idx),portion=100*loss/cost.sum(),
                          cost_pct=100*loss/work[idx].sum() if work[idx].sum()>0 else None,
                          **{f'share{j}':v for j,v in enumerate(local)}))
    return items


def influence_text(records,tasks,output,width,top,filename):
    rows=influence(records,width,top)
    save(output/filename,rows)
    def fmt(v):
        return '—' if v is None else f'{v:.2f}'
    def describe(s):
        if s in ('all','trim'):
            return '全部' if s=='all' else f'移除代价最大的 {top} 步'
        return ('只取第 ' if s.startswith('block') else '去掉第 ')+s.removeprefix('block').removeprefix('omit')+' 段'
    grid=[]
    for r in rows:
        shares=[r[f'share{j}'] for j in range(len(tasks))]
        high=int(np.argmax(shares)) if shares[0] is not None else None
        grid.append([describe(r['subset']),r['count'],fmt(r['portion']),fmt(r['cost_pct']),
                     tasks[high] if high is not None else '—',fmt(max(shares)) if high is not None else '—'])
    return ['## 贡献的集中程度',
            f'按记录顺序每 {width} 步一段。代价为相同候选空间内移除所有旧题约束后多得的一阶下降量。'
            '总量占比为所选状态的代价之和占全部代价的比例。相对代价为这些状态的代价之和除以其无约束下降量之和。'
            f'表格仅更换统计子集，所有模型和更新保持不变。[所有任务的比例]({filename})按任务次序从 share0 编至 share7。',
            table(['记录子集','步数','总量占比 %','相对代价 %','贡献最高项','该项占比 %'],grid)]


def render(output=HERE/'report'):
    data=json.loads(gzip.decompress(RECORD.read_bytes()))
    ref=json.loads(gzip.decompress((RECORD.parent/'fork-loop.json.gz').read_bytes()))
    records=json.loads((RECORD.parent/'constraints.json').read_bytes())
    steps=[r for w in data['windows'] for r in w['steps']]
    require(len(steps)==len(records)==64 and all(
        s['g']==r['g'] and digest(s['game'])==r['digest'] and abs(s['game']['chosen']-r['all'])<1.e-6
        and abs(sum(r['shares'])-r['unrestricted']+r['all'])<1.e-9 and r['min_loss']>=-1.e-6
        for s,r in zip(steps,records,strict=True)), "Wrong pressure records")
    total=fsum(r['unrestricted']-r['all'] for r in records)
    require(total>0 and ref['training']['completion']['signature']==data['signature']
            and ref['training']['completion']['records']==data['training'],"Different experiment")
    before,after=[np.array(data['anchors'][k]) for k in ('before','after')]
    require(before.shape==after.shape==(8,32),"Not the fixed history bank")
    items=[]
    cells={(c['k'],c['position']):c['score']*100 for c in ref['cells']}
    for i,t in enumerate(ref['tasks'][:8]):
        a,b=before[i],after[i]
        items.append(dict(task=t,old8=cells[8,i+1],old9=cells[9,i+1],risk_before=a.mean(),risk_after=b.mean(),
                          above_before=int((a>.01).sum()),above_after=int((b>.01).sum()),
                          share=100*fsum(r['shares'][i] for r in records)/total,
                          removed=1000*np.mean([r['alone'][i] for r in records])))
    save(output/'constraints.csv',items)
    summary=table(['任务','入口 pass@1','出口 pass@1','入口风险','出口风险','超额题数','约束贡献 %','单独移除'],
            [[r['task'],f"{r['old8']:.2f}",f"{r['old9']:.2f}",f"{r['risk_before']:.4f}",f"{r['risk_after']:.4f}",
              f"{r['above_before']} → {r['above_after']}",f"{r['share']:.2f}",
              f"{r['removed'] if abs(r['removed']) >= .00005 else 0.:.4f}"] for r in items])
    text(output/'constraints.md',['# 每项旧任务对局部下降量的约束',
        '[结果入口](README.md) · [单步复算](finite.md) · [数值明细](constraints.csv)',
        '第九项训练开始前和结束后分别读取合并模型。pass@1 为各项 256 道开发题的贪心生成分数。'
        '风险为同一批每项 32 道历史训练题相对各自任务结束时教师的平均平方残差。超额题数按风险大于 0.01 统计。',
        summary,
        '在 64 个冻结状态上，固定当前训练梯度、更新半径、含全部历史题信息的修复方向与随机投影。'
        '对每个状态枚举八个旧题约束组成的全部 256 个子集，重新求解。'
        '记加入约束集合 S 后的一阶下降量为 v(S)。一项约束的 Shapley 值为在每个可能的加入顺序中，'
        '加入该项之前的 v 减去加入后的 v，再对顺序等权平均。',
        f"未加约束时的平均一阶下降量为 {np.mean([r['unrestricted'] for r in records]):.6f}，"
        f"加入全部八项后为 {np.mean([r['all'] for r in records]):.6f}。"
        '贡献列为每项 Shapley 值的总和除以两端下降量之差的总和。单独移除列只从全约束集合中拿掉一项，'
        '显示平均恢复的一阶下降量乘 1,000。冗余约束可能在单独移除时几乎没有作用。'
        '该分解针对给定训练状态的局部目标。它不估计移除某任务后的整段训练效果或开发集得分。',
        *influence_text(records,ref['tasks'][:8],output,16,4,'constraints-windows.csv')])


if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('--solve',action='store_true')
    args=cli.parse_args()
    if args.solve:
        solve_all()
    render()
