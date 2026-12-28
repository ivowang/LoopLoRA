"""Offline verification and tabulation of the supplemental, slope-capped forecast."""
import argparse
import math
import os
from pathlib import Path
from statistics import fmean, median

from experiments.long_training_retention.catalog import digest, require, sha
from . import forecast_report as f, ledger as l

CAPS = (.1,.5,2.)
SRC = l.HERE/'locality.py'
OUT = f.REPORT/'locality'


def check_transition(row,ref):
    original = {k:v for k,v in ref.items() if k not in ('results','budget','arm','schedule','sources')}
    require(set(row)==set(original)|{'source','primary','held','observed','results'}
            and all(row[k]==v for k,v in original.items()) and row['source']==sha(SRC)
            and row['primary']==digest(ref), 'Unmatched primary forecast')
    require([(r['cap'],r['mode']) for r in row['results']]==[(c,m) for c in CAPS for m in f.MODES],
            'Changed slope caps or directions')
    baseline = row['baseline']
    panel = [(c['task'],c['rows'],c['tokens']) for c in baseline['per_task']]
    base = f.scores(baseline,panel)
    g = {m:sum(x['gain']*math.sqrt(x['energy']) for x in d.values())
         for m,d in ref['proposals'].items()}
    require(set(row['observed'])==set(row['held'])==set(g) and max(g.values())>0.,'Changed directions')
    require(all(math.isclose(row['observed'][m],g[m],rel_tol=1.e-5,abs_tol=1.e-7)
                and math.isfinite(row['held'][m]) for m in g),'Gradient projection mismatch')
    out = []
    for point in row['results']:
        after = f.scores(point,panel)
        rev,cap,mode = point['reverse_ce'],point['cap'],point['mode']
        ratio = cap/max(g.values())
        require(rev>=0. and math.isfinite(rev) and
                math.isclose(point['fraction'],ratio**2,rel_tol=1.e-10,abs_tol=0.), 'Wrong scale')
        expected = dict(predicted=ratio*g[mode],held_prediction=ratio*row['held'][mode],
                        symmetric=(rev-after['new'])/2.,new_gain=base['new']-after['new'],
                        old_gain=base['old_token']-after['old_token'])
        require(set(point)==set(expected)|set(baseline)|{'reverse_ce','fraction','mode','cap'},
                'Unexpected panel statistic')
        for k,v in expected.items():
            f.close(point[k],v,k)
        out.append(dict(stage=row['stage'],task=row['task'],cap=cap,mode=mode,
                        fraction=point['fraction'],**{k:point[k] for k in expected},
                        old_macro=base['old_task']-after['old_task'],
                        curvature=point['symmetric']-point['new_gain']))
    return out


def aggregate(points):
    rows = []
    for cap in CAPS:
        for mode in f.MODES:
            items = [r for r in points if (r['cap'],r['mode'])==(cap,mode)]
            means = {k:fmean(r[k] for r in items)
                     for k in ('predicted','held_prediction','symmetric','new_gain','curvature','old_gain','old_macro')}
            rows.append(dict(cap=cap,mode=mode,count=len(items),**means,
                             median=median(r['new_gain'] for r in items),
                             positive=sum(r['new_gain']>0. for r in items),
                             old_positive=sum(r['old_gain']>0. for r in items)))
    return rows


def grid(points):
    positions = {(p['stage'],p['mode'],p['cap']) for p in points}
    stages = {p['stage'] for p in points}
    require(stages and len(positions)==len(points) and
            positions=={(k,m,c) for k in stages for m in f.MODES for c in CAPS},
            'Incomplete or repeated transition grid')
    return sorted(stages)


def paired(points):
    stages = grid(points)
    data = {(p['stage'],p['mode'],p['cap']):p for p in points}
    matches = []
    for cap in CAPS:
        for mode in ('tied','pooled'):
            def delta(k,metric):
                return data[k,'ours',cap][metric]-data[k,mode,cap][metric]
            rows = [(delta(k,'new_gain'),delta(k,'old_gain')) for k in stages]
            matches.append(dict(cap=cap,mode=mode,count=len(rows),
                                new=fmean(x for x,y in rows),old=fmean(y for x,y in rows),
                                new_wins=sum(x>0 for x,y in rows),old_wins=sum(y>0 for x,y in rows),
                                both=sum(x>0 and y>0 for x,y in rows)))
    return matches


def decomposition(points):
    """Signed terms of predicted minus observed loss reduction at each step size."""
    grid(points)
    for p in points:
        f.close(p['curvature'],p['symmetric']-p['new_gain'],'even part')
    records = []
    for v in aggregate(points):
        gap = v['predicted']-v['new_gain']
        sample = v['predicted']-v['held_prediction']
        odd = v['held_prediction']-v['symmetric']
        even = v['curvature']
        f.close(gap,sample+odd+even,'sum of signed terms')
        terms = dict(sample=sample,odd=odd,even=even,gap=gap)
        records.append(dict(cap=v['cap'],mode=v['mode'],count=v['count'],**terms,
                            **{f'{k}_normalized':x/v['cap'] for k,x in terms.items()}))
    return records


def verify(tag,rows):
    original = f.load(f.REPORT/f'{tag}.json.gz')
    f.audit(tag,original)
    return [r for row,ref in zip(rows,original['rows'],strict=True) for r in check_transition(row,ref)]


def archive(tag):
    folder = Path(os.environ['DEPTH_REUSE_ROOT'])/tag/'256000'/'locality'
    rows = [l.read(folder/f'stage-{k}.json') for k in range(2,len(f.TASKS[tag])+1)]
    verify(tag,rows)
    l.store(OUT/f'{tag}.json.gz',rows)


def render(check=False):
    from .report import combine,table,to_csv
    docs = {}
    parts = ['# 一阶预测的局部范围',
             '[原两档预算](../README.md) · [追加协议](../../../README.md#局部范围)',
             '在同一静态 InfLoRA 检查点上，先把三种方向中最大的标定预测降幅限定为 c，各方案使用同一能量比例。'
             '三档 c 和方向均在读取独立新题和旧题之前确定。逐项重建的方向、原始 CE、样本索引与原实验完全相同。'
             '每次切换都验证了输出因子归零后的 CE，以及撤掉最后一个干预后的新题 CE。',
             '各值为 nat/监督 token，各次切换等权。标定和新题预测分别来自两个互斥样本集。'
             '对给定扰动 h，实测新为 L(0)−L(h)，中心为 [L(−h)−L(h)]/2，偶次项为中心减实测新。'
             '偶次项包含非线性和 BF16 舍入。新题梯度的微批上限 4 行、2,048 个补齐位置，'
             'CE 测量为 16 或 17 行、8,192 个补齐位置。旧题以监督 token 加权，另列任务等权。',
             '下表将标定预测减去实测新拆为三个有符号的差。样本差等于标定预测减新题预测。'
             '奇次差等于新题预测减中心，包含高阶响应与数值差异。偶次项等于中心减实测新。'
             '各项可以相互抵消。该等式不需要假设有限步长的损失可以用二阶泰勒式精确表示。']
    for tag in f.TASKS:
        path = OUT/f'{tag}.json.gz'
        if not path.is_file():
            continue
        rows = verify(tag,l.load(path))
        summaries = aggregate(rows)
        terms = decomposition(rows)
        contrasts = paired(rows)
        docs[f'{tag}.csv']=to_csv(rows)
        docs[f'{tag}-gap.csv']=to_csv(terms)
        docs[f'{tag}-paired.csv']=to_csv(contrasts)
        parts += [f"## {tag.split('-')[-1].upper()} · {len(f.TASKS[tag])-1} 次切换",
                  f'[逐项与实际预算比例]({tag}.csv) · [原始 CE 与对齐证据]({tag}.json.gz)',
                  table(['c','方案','标定预测','新题预测','中心','实测新','偶次项','旧题','旧题等权','新题下降','旧题下降'],
                        [[v['cap'],v['mode'],*[f"{v[k]:+.4f}" for k in ('predicted','held_prediction','symmetric',
                          'new_gain','curvature','old_gain','old_macro')],f"{v['positive']}/{v['count']}",
                          f"{v['old_positive']}/{v['count']}"] for v in summaries]),
                  f'### [逐轮复用减去各对照]({tag}-paired.csv)',
                  '同一次切换按相同的 c 比较两种实测下降量，逐项相减后再平均。'
                  '新题和旧题分别计严格正差的次数，双优要求两项实测差都为正。旧题按监督 token 加权。',
                  table(['c','对照','新题差','旧题差','新题占优','旧题占优','双优'],
                        [[v['cap'],v['mode'],f"{v['new']:+.5f}",f"{v['old']:+.5f}",
                          *[f"{v[k]}/{v['count']}" for k in ('new_wins','old_wins','both')]]
                         for v in contrasts]),
                  f'### [预测与实测新题的差额分解]({tag}-gap.csv)',
                  '前四个差值使用原 CE 单位，最后四列除以该次切换预设的上限 c。',
                  table(['c','方案','样本差','奇次差','偶次项','合计','样本差/c','奇次差/c','偶次项/c','合计/c'],
                        [[v['cap'],v['mode'],*[f"{v[k]:+.5f}" for k in ('sample','odd','even','gap',
                            'sample_normalized','odd_normalized','even_normalized','gap_normalized')]]
                         for v in terms])]
    require(docs,'No scale probes found')
    docs['README.md']=combine(*parts)
    for name,body in docs.items():
        path = OUT/name
        if check:
            require(path.read_bytes()==body.encode(),'Stale slope diagnostics')
        else:
            path.write_text(body)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--archive',choices=list(f.TASKS))
    p.add_argument('--check',action='store_true')
    args=p.parse_args()
    if args.archive:
        archive(args.archive)
    render(args.check)
