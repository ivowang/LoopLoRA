"""Build independent transition tables. No extrapolation to a chained CL endpoint."""
from statistics import fmean
import argparse
import math

from experiments.long_training_retention.catalog import require
from . import records as a, compare, cells, journal
from .probe_report import table,write_csv

LABEL={'entry':'入口','final':'Final','trajectory':'Trajectory','fisher':'Fisher'}
METRIC={'new':'新任务','old':'旧任务','seen':'全部已见'}
KEYS=('score','new','old','seen','lost','regained','worst','first_new','first_old','cap_new','cap_old')


def turnover(tag,group,arm,j):
    k=group['stage']
    here,entry=(group['cells'][m][j-1] for m in (arm,'entry'))
    v=here['values']
    delta=[x-y for x,y in zip(v,entry['values'],strict=True)]
    result=dict(tag=tag,stage=k,arm=arm,position=j,task=here['task'],new=int(j==k),n=len(v),
                score=fmean(v),entry=fmean(entry['values']),delta=fmean(delta),
                gain=fmean(max(0,d) for d in delta),loss=fmean(max(0,-d) for d in delta),
                improved=sum(d>0 for d in delta),deteriorated=sum(d<0 for d in delta),same=sum(d==0 for d in delta),
                tokens=fmean(here['tokens']),first_stop=100*cells.first_stop(here),at_cap=100*fmean(here['length']),
                valid=100*fmean(here['valid']) if here['valid'][0]!=-1 else None)
    require(math.isclose(result['delta'],result['gain']-result['loss'],abs_tol=1e-9),'Wrong turnover')
    return result


def matrix(groups,arm,tasks):
    lines=[f'### {LABEL[arm]}','']
    grid=[]
    for g in groups:
        k=g['stage']
        scores=[f"{fmean(r['values']):.2f}" for r in g['cells'][arm]]
        require(len(scores)==k,'Wrong triangular panel')
        grid.append([f'{k} {tasks[k-1]}',*scores,*(('—',)*(len(tasks)-k))])
    return lines+table(['切换至',*range(1,len(tasks)+1)],grid)


def summary(details):
    result={key:fmean(r[key] for r in details) for key in KEYS}
    return dict(tag=details[0]['tag'],arm=details[0]['arm'],switches=len(details),**result)


def number(x):
    if abs(x)<.0005:
        x=0.
    return f'{x:+.3f}'


def intervals(rows,limit=False):
    out=[]
    for r in rows:
        if limit and (r['left'],r['right'])!=('trajectory','final'):
            continue
        name=f"{LABEL[r['left']]} − {LABEL[r['right']]}"
        out.append([name,METRIC[r['metric']],number(r['mean']),
                    f"[{number(r['lo'])}, {number(r['hi'])}]",f"[{number(r['min_loo'])}, {number(r['max_loo'])}]",
                    f"{r['positive']}/{r['tie']}/{r['n']-r['positive']-r['tie']}"])
    return table(['差值','对比项','均值','95% 配对区间','留一范围','正/平/负'],out)


def macro(rows):
    return table(['读出或参照','新题得分','新题增益','旧题变化','已见变化','旧题失分','旧题回升','最差旧项变化均值'],
                 [[LABEL[r['arm']],f"{r['score']:.3f}",*[number(r[y]) for y in ('new','old','seen')],
                   f"{r['lost']:.3f}",f"{r['regained']:.3f}",number(r['worst'])] for r in rows])


def cohort(tag,groups):
    details=[]
    overall=[]
    for arm in cells.MODES:
        arm_rows=[dict(tag=tag,**r) for r in compare.detail(groups,arm)]
        details.extend(arm_rows)
        overall.append(summary(arm_rows))
    changes=compare.contrasts(tag,groups)
    each=[turnover(tag,g,m,j) for g in groups for m in cells.MODES for j in range(1,g['stage']+1)]
    return overall,details,changes,each


def paired_view(groups,tag,details,changes):
    tasks=a.ledger.TASKS[tag]
    label=tag.split('-')[-1].upper()
    lookup={(r['arm'],r['stage']):r for r in details}
    full=[r for r in changes if r['sample']=='full']
    output=[f'# {label} · 每次切换的开发集生成结果','',
            '[两基准总览](README.md) · [实验方案](../README.md) · [逐格分数及得失](cells.csv) · '
            '[切换指标](switches.csv) · [配对差值](contrasts.csv)','',
            f'固定 {len(groups)} 个切换，每个读出 {cells.SIZES[tag]:,} 题次。'
            + ('每格为严格 pass@1 的百分数。' if tag=='ouro-crg' else '每格为原 TRACE 任务指标的百分制均值。'),
            '',f'![每次切换的成对差异]({label.lower()}-switches.png)','',
            '## 新旧任务分解','',
            '入口为上一阶段的 Multi-depth Fisher。Final 与 Trajectory 分别从该入口训练，Fisher 为原训练在本阶段的出口。'
            '以下所有变化以同一入口为基准。新题得分直接给出学习后的绝对成绩。','']
    for arm in ('final','trajectory','fisher'):
        data=[r for r in details if r['arm']==arm]
        output+=[f"### {LABEL[arm]} 的新旧变化",'']
        recs=[]
        for r in data:
            k=r['stage']
            recs.append([f"{k} {tasks[k-1]}",f"{lookup['entry',k]['score']:.2f}",f"{r['score']:.2f}",
                         *[number(r[v]) for v in ('new','old','worst','seen')],f"{r['lost']:.3f}",f"{r['regained']:.3f}"])
        output+=table(['新任务','入口新题','新题得分','新题增益','旧题变化','最差旧项','已见变化','旧题失分','旧题回升'],recs)
    output+=['## 两个 FFN 分支直接相减','',
             '正值表示 Trajectory 更高。两种分支的入口相同，新题得分之差等于新题增益之差。','']
    pairs=[]
    for g in groups:
        k=g['stage']
        u,v=lookup['trajectory',k],lookup['final',k]
        pairs.append([f'{k} {tasks[k-1]}',*[number(u[t]-v[t]) for t in ('new','old','seen')],
                      number(u['new']-lookup['fisher',k]['new']),number(u['old']-lookup['fisher',k]['old'])])
    output+=table(['新任务','相对 Final 新','相对 Final 旧','相对 Final 已见','相对 Fisher 新','相对 Fisher 旧'],pairs)
    output+=['## 提示簇配对与留一切换','',
             '同一任务在不同切换重复评测时使用相同的重采样权重。留一范围按删除任一切换重新计算。'
             '正、平、负为各次切换按未舍入数值计算的次数。','']
    output+=intervals(full)
    if tag=='ouro-trace':
        output+=['### 去掉 NumGLUE-cm','',
                 '这一项有 41 道开发题。删去引入它的第 6 次任务训练以及之后各次评测的第 6 列，重新计算旧题和已见任务权重。'
                 '保留的出口权重来自原始训练，仍可能受这项训练影响。','']
        output+=intervals([r for r in changes if r['sample']=='exclude-cm'])
    output+=['## 生成行为','',
             '各项以百分数表示。首步 EOS 表示第一步生成即结束，达到上限表示由长度限制停止。'
             '每列先在任务内平均，再对同次旧任务和不同切换各自等权平均。'
             + ('有效率由 CRG 格式判定得到。' if tag=='ouro-crg' else 'TRACE 没有统一的格式判定，有效率留空。'),'']
    summary_rows=[]
    for m in cells.MODES:
        group=[r for r in details if r['arm']==m]
        summary_rows.append([LABEL[m]]+[f"{fmean(x[field] for x in group):.3f}" if group[0][field] is not None else '—'
                              for field in ('first_new','first_old','cap_new','cap_old','valid_new','valid_old')])
    output+=table(['方法','新首步 EOS','旧首步 EOS','新上限','旧上限','新有效率','旧有效率'],summary_rows)
    output+=['## 切换 × 评测任务','',
             '每一行独立。行号为当次新任务序号。入口行使用原 Fisher 第 k−1 阶段，在本次即将训练的第 k 项也做生成。'
             '其余三张表是对应的末步模型。未评测的未来任务记为横线。第一项没有前序切换。','']
    output+=table(['列号','任务','题数','生成上限'],[[i,r['task'],len(r['cluster']),r['cap']] for i,r in enumerate(cells.spec(tag)[0],1)])
    for m in cells.MODES:
        output+=matrix(groups,m,tasks)
    return '\n'.join(output).rstrip()+'\n'


def reference():
    """Show the archived Fisher transition response before any FFN generations."""
    lines=['# 以相同切换重算 Multi-depth Fisher','',
           '仅使用原 256k Fisher 的开发集生成。每项得分取自原始全矩阵，第 k 项的新题增益为第 k 行减第 k−1 行的同一列，'
           '旧题变化为前 k−1 列得分变化的平均。负值表示下降。旧题失分和回升在逐题求正负部后按同样方式平均。'
           '已见变化等于前 k 列变化的平均。逐次切换等权。各项为百分制分数或百分点。','',
           '[原始 CRG 记录](../../depth_reuse/report/crg/README.md) · [原始 TRACE 记录](../../depth_reuse/report/trace/README.md) · '
           '[复算脚本](../results.py)','']
    for tag in a.TAGS:
        ref=cells.reference(tag)
        groups=[dict(stage=k,cells={m:[ref[k-int(m=='entry'),j] for j in range(1,k+1)]
                                for m in ('entry','fisher')}) for k in a.stages(tag)]
        rows=[dict(tag=tag,**r) for r in compare.detail(groups,'fisher')]
        lines+=[f"## {tag.split('-')[-1].upper()}",'']
        rec=[]
        for r in [*rows,summary(rows)]:
            name=f"{r['stage']} {r['task']}" if 'stage' in r else '切换平均'
            rec.append([name,f"{r['score']-r['new']:.3f}",f"{r['score']:.3f}",*[number(r[t]) for t in ('new','old','seen')],
                        f"{r['lost']:.3f}",f"{r['regained']:.3f}",number(r['worst'])])
        lines+=table(['新任务','入口新题','学后新题','新题增益','旧题变化','已见变化','旧题失分','旧题回升','最差旧项变化'],rec)
    lines+=['这里的平均不含首任务。每次切换都只比较相邻两个出口，末行平均没有使用串行终点的定义。']
    return '\n'.join(lines)+'\n'
