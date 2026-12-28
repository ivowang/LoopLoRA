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
             'CE 测量为 16 或 17 行、8,192 个补齐位置。旧题以监督 token 加权，另列任务等权。']
    for tag in f.TASKS:
        path = OUT/f'{tag}.json.gz'
        if not path.is_file():
            continue
        rows = verify(tag,l.load(path))
        summaries = aggregate(rows)
        docs[f'{tag}.csv']=to_csv(rows)
        parts += [f"## {tag.split('-')[-1].upper()} · {len(f.TASKS[tag])-1} 次切换",
                  f'[逐项与实际预算比例]({tag}.csv) · [原始 CE 与对齐证据]({tag}.json.gz)',
                  table(['c','方案','标定预测','新题预测','中心','实测新','偶次项','旧题','旧题等权','新题下降','旧题下降'],
                        [[v['cap'],v['mode'],*[f"{v[k]:+.4f}" for k in ('predicted','held_prediction','symmetric',
                          'new_gain','curvature','old_gain','old_macro')],f"{v['positive']}/{v['count']}",
                          f"{v['old_positive']}/{v['count']}"] for v in summaries])]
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
