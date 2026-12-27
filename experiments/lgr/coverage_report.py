"""Cached versus non-cached examples from the same old training tasks."""
import csv
import gzip
from hashlib import sha256
import json

import numpy as np

from .metrics import digest, require
from .report import ARMS, HERE, label, save, table, text

PANELS=('cached','other','dev')
TITLE=('训练缓存','同项其余训练题','开发题')
ROOT=HERE/'records'/'256000'


def summary(entry,final):
    a,g,t,e,b=[np.asarray(x,dtype=float) for x in (entry['risk'],entry['sensitivity'],entry['target'],entry['exact'],final)]
    require(a.shape==g.shape==t.shape==e.shape==b.shape==(len(b),) and len(b)>0
            and all(np.isfinite(x).all() and x.min()>=0 for x in (a,b,g,t,e))
            and max(a.max(),b.max())<=8.00001 and g.max()<=1.00001 and t.max()<=1.
            and np.array_equal(e,(t==1.).astype(float)),'Invalid coverage records')
    return dict(n=len(b),mean0=float(a.mean()),mean1=float(b.mean()),delta=float((b-a).mean()),
                sensitivity=float(g.mean()),target=float(t.mean()),exact=float(e.mean()),
                higher=int((b>np.maximum(.01,a)+1.e-6).sum()),absolute=int((b>.01).sum()))


def rows(data,prior,tasks,methods):
    require(set(data['other'])==set(methods) and data['signature']==prior['signature'] and len(tasks)==8
            and data['seal']==digest({k:v for k,v in data.items() if k!='seal'}), 'Inconsistent census')
    result=[]
    for name in methods:
        selected=data['other'][name]
        for i,(task,first,old,more,end) in enumerate(zip(tasks,data['before'],prior['before'],selected,
                                                         prior['after'][name],strict=True)):
            require(all(len(v)==1856 for v in first.values()) and len(more)==1568
                    and np.allclose(first['risk'][:32],old['train'],rtol=1.e-6,atol=1.e-7)
                    and np.allclose(first['risk'][1600:],old['dev'],rtol=1.e-6,atol=1.e-7),
                    'Mismatched old task readouts')
            for group,beg,stop,post in zip(PANELS,[0,32,1600],[32,1600,1856],[end['train'],more,end['dev']],strict=True):
                entry={k:v[beg:stop] for k,v in first.items()}
                result.append(dict(method=name,j=i+1,task=task,panel=group,**summary(entry,post)))
    return result


def check_columns(items):
    require(len(items)==9 and all(np.shape(r[k])==(1856,) for r in items
                                for k in ('alternate_end','alternate_self')),
            'Unexpected alternate layout dimensions')


def paired_layout(before8,end8,before12,end12):
    a,b,c,d=[np.asarray(x,float) for x in (before8,end8,before12,end12)]
    require(all(x.shape==(8,32) and np.isfinite(x).all() and x.min()>=0 and x.max()<8.00001
                for x in (a,b,c,d)), 'Invalid matched cache readout')
    original=b>np.maximum(a,.01)+1.e-6
    matched=d>np.maximum(c,.01)+1.e-6
    return dict(mean8=float(b.mean()),mean12=float(d.mean()),high8=int(original.sum()),
                high12=int(matched.sum()),changed=int((original!=matched).sum()))


def layout_section(records,path,source,names,output):
    from . import stream_memory as sm
    saved=records/'cache-layout.json.gz'
    if not saved.is_file():
        return []
    data=sm.read(saved)
    require(data['panel']==sm.sha(path) and data['reader']==sm.sha(sm.__file__) and
            data['code']==sm.sha(HERE/'cache_layout.py') and set(data['after'])==set(names)
            and data['seal']==digest({k:v for k,v in data.items() if k!='seal'}),'Different cache layout data')
    before=[t['train'] for t in source['before']]
    values,comparisons=[],[]
    for name in names:
        row=paired_layout(before,[t['train'] for t in source['after'][name]],
                          data['before'],data['after'][name])
        comparisons.append(dict(method=name,**row))
        values.append([label(name),f"{row['mean8']:.5f}",f"{row['mean12']:.5f}",
                       row['high8'],row['high12'],row['changed']])
    save(output/'cache-layout.csv',comparisons)
    return ['### 固定前缀的缓存批次复核',
            '[按相同题号复算的两种布局](cache-layout.csv)',
            '上述 256 道缓存题的教师各按原题序每批最多 12 题计算。补测时从原断点逐题核验教师，'
            '用每项原顺序的 12、12、8 题三批复算入口与出口。出口与入口都对齐同一题。'
            '每组使用各自布局下的入口判定超额，末列为两种布局下超额判断不同的题数。'
            f"入口平均风险从每批 8 题的 {np.mean(before):.5f} 变为原布局的 {np.mean(data['before']):.5f}。"
            '其他训练题和开发题已在使用相同的 8 题布局，数值沿用上表。',
            table(['第九项训练','出口 R 8','出口 R 原布局','超额 8','超额原布局','判断改变 / 256'],values)]


def first_eight(rows,method,panel,n):
    group=[r for r in rows if r['method']==method and r['panel']==panel and int(r['j'])<=8]
    require(sorted(int(r['j']) for r in group)==list(range(1,9)) and sum(int(r['n']) for r in group)==n,
            'Different task set or count for the first eight tasks')
    return float(np.mean([float(r['mean1']) for r in group]))


def common_outcomes(x,y,rx,ry):
    """Use the exact prompts answered correctly at both exits, including later recoveries."""
    require(x.shape==y.shape and x.ndim==3 and x.shape[:2]==(10,10)
            and rx.shape==ry.shape==(9,x.shape[2])
            and all(np.isin(z,[0,1]).all() for z in (x,y))
            and all(np.isfinite(v).all() and v.min()>=0 and v.max()<8.00001 for v in (rx,ry)),
            'Unpaired distance or generation record')
    idx=np.arange(9)
    cohort=(x[idx,idx]==1)&(y[idx,idx]==1)
    a,b=x[-1,:9]==1,y[-1,:9]==1
    data=[]
    for group,mask in [('all',cohort),('both_retained',cohort&a&b),('lgr_lost',cohort&~a&b),
                       ('other_lost',cohort&a&~b),('both_lost',cohort&~a&~b)]:
        rec=dict(group=group,n=int(mask.sum()))
        for name,values in [('lgr',rx),('other',ry)]:
            rec[name+'_r']=float(values[mask].mean()) if rec['n'] else None
            rec[name+'_high']=int((values[mask]>.01).sum())
        data.append(rec)
    require(all(sum(r[k] for r in data[1:])==data[0][k] for k in ('n','lgr_high','other_high')),
            'Inconsistent shared exit counts')
    return data


def common_section(records,output):
    from . import stream_memory as sm
    from .metrics import validate
    records_by_name=[sm.read(records/(name+'.json.gz')) for name in sm.METHODS]
    panels=validate(records_by_name)
    dist={}
    for name in sm.METHODS:
        rows=sm.read(records/('memory-'+name+'.json.gz'))['rows']
        # Each saved row has the original 1,600 training prompts, then 256 development prompts.
        dist[name]=np.asarray([row['end'][1600:] for row in rows])
    data,values=[],[]
    target='stream-loop'
    for other in sm.METHODS:
        if other==target:
            continue
        groups=common_outcomes(panels[target],panels[other],dist[target],dist[other])
        data.extend(dict(other=other,**row) for row in groups)
        values.append([label(other),*[r['n'] for r in groups],
                       *['—' if groups[0][k] is None else f"{groups[0][k]:.5f}" for k in ('lgr_r','other_r')]])
    save(output/'common-memory.csv',data)
    with (output/'stream-memory-tasks.csv').open() as handle:
        task_rows=list(csv.DictReader(handle))
    sizes=(228,466,12106,2048)
    subset=[[label(name),*[f'{first_eight(task_rows,name,k,n):.5f}'
                          for k,n in zip(sm.PANELS,sizes,strict=True)]] for name in sm.METHODS]
    return ['### 完整流中统一只取前八项',
            '第九项没有题目移出缓存。为让四列取自相同的任务，均只统计前八项，从各项刚学完时比较到第十阶段。'
            '每列先按任务内的题目平均，再对八个任务等权。题号分组保持不变，InfLoRA 训练不读缓存。',
            table(['方法','保留 228 题','移出 466 题','未入 12,106 题','开发 2,048 题'],subset),
            '### 在相同的已答对开发题上比较',
            '与[共同答对题分解](retention.md#两种方法刚学完时都答对的题)使用相同条件。逐个对照取前九项中，'
            '两个方法刚学完该项时都答对的开发题。按第十阶段的生成结果进一步分为四组。'
            '最后两列在该行的全部共同答对题中按题等权，使用相同题号和参考答案前缀，各自以自己的历史模型为教师。',
            table(['对照','共同答对','终点都对','仅 LGR 失答','仅对照失答','终点都错','LGR 的 R','对照的 R'],values),
            '分组使用训练后的生成结果，仅描述同题上的变化。'
            '[每组的距离和高于 0.01 的题数](common-memory.csv)中 all 为合计，其余四组互斥。']


def entry_matched(data, source, tasks, methods, output):
    """Condition both training panels on the same prefix-only S8 measurements."""
    detail, scores = [], []
    for name in methods:
        selected = []
        for i, (task, entry) in enumerate(zip(tasks, data['before'], strict=True)):
            mask = ((np.asarray(entry['exact'][:1600]) == 1)
                    & (np.asarray(entry['risk'][:1600]) <= .01))
            if not (mask[:32].any() and mask[32:].any()):
                continue
            cached = np.asarray(source['after'][name][i]['train'])[mask[:32]]
            other = np.asarray(data['other'][name][i])[mask[32:]]
            row = dict(method=name, task=task, cached_n=len(cached), other_n=len(other),
                       cached_mean=float(cached.mean()), other_mean=float(other.mean()),
                       cached_high=int((cached > .01).sum()), other_high=int((other > .01).sum()))
            selected.append(row)
            detail.append(row)
        require([r['task'] for r in selected] == [t for t in tasks if t != 'cryptarithm']
                and sum(r['cached_n'] for r in selected) == 172
                and sum(r['other_n'] for r in selected) == 8079, 'Changed S8 selection')
        rotate = next(r for r in selected if r['task'] == 'rotate_matrix')
        require((rotate['cached_n'], rotate['other_n']) == (32, 1568), 'Incomplete rotation panel')
        scores.append([label(name),
                       *[f"{np.mean([r[key] for r in selected]):.5f}" for key in ('cached_mean','other_mean')],
                       f"{rotate['cached_high']} / 32", f"{rotate['other_high']} / 1,568"])
    save(output/'coverage-entry-matched.csv', detail)
    return ['## 入口逐位全对且风险较低的旧训练题',
            '在观察到缓存内外差异后追加。仅用第八项结束时的共同入口筛选训练题。'
            '要求参考答案及 EOS 逐位命中且 $R_8\\leq 0.01$。cryptarithm 的缓存内没有符合条件的题，'
            '两组都排除该项。其余七项合计有 172 道缓存题和 8,079 道其他题。'
            '前两列为各任务内按题平均、再将七项等权的 $R_9$。末两列只计 rotate_matrix，'
            '该项全部 1,600 道训练题均通过入口筛选。',
            table(['第九项训练','缓存风险','其余训练风险','旋转矩阵缓存 $R_9>0.01$','旋转矩阵其余 $R_9>0.01$'], scores),
            '另看 rotate_matrix 的自由生成，入口答对 254 道开发题。LGR、合并方向、输出回放、InfLoRA '
            '分别失答 29、31、6、0 道。训练题风险按参考前缀计算，开发题失答使用 vLLM 贪心生成。'
            '入口筛选不保证两组题目难度相同。[逐任务及分母](coverage-entry-matched.csv) · [逐题得失数](switch-tasks.csv)']


def render(records=ROOT,output=HERE/'report',path=None):
    from .stream_memory import METHODS,section
    def read(p):
        return json.loads(gzip.decompress(p.read_bytes()))
    path=path or records/'coverage.json.gz'
    data=read(path)
    for name in METHODS:
        extra=records/('memory-'+name+'.json.gz')
        if extra.is_file():
            check_columns(read(extra)['rows'])
    prior=records/'protection.json.gz'
    require(data['protection']==sha256(prior.read_bytes()).hexdigest(),'Different previous comparison')
    source=read(prior)
    require(all(sha256((records/(name+'.json.gz')).read_bytes()).hexdigest()==identity
                for name,identity in source['records'].items()), 'Updated scores')
    tasks=read(records/'inflora.json.gz')['tasks'][:8]
    names=['fork-'+n for n in ARMS]+['inflora']
    detail=rows(data,source,tasks,names)
    save(output/'coverage-tasks.csv',detail)
    combined,methods=[],[]
    for name in names:
        modes=[]
        for panel in PANELS:
            items=[r for r in detail if r['method']==name and r['panel']==panel]
            require(len(items)==8 and len({r['n'] for r in items})==1, 'Unequal panel sizes')
            values={k:sum(r[k] for r in items) for k in ('n','absolute','higher')}
            for field in ('mean0','mean1','delta','sensitivity','target','exact'):
                values[field]=float(np.mean([r[field] for r in items]))
            modes.append(values)
            combined.append(dict(method=name,panel=panel,**values))
        methods.append([label(name),*[f"{r['mean1']:.5f}" for r in modes],
                        *[f"{100*r['higher']/r['n']:.1f}" for r in modes]])
    save(output/'coverage.csv',combined)
    entrance=table(['集合','总题数','参考答案逐位命中 %','整题命中 %','平均局部敏感度','入口风险'],
        [[title,r['n'],f"{100*r['target']:.2f}",f"{100*r['exact']:.2f}",f"{r['sensitivity']:.6f}",
          f"{r['mean0']:.5f}"] for title,r in zip(TITLE,combined[:3],strict=True)])
    outcomes=table(['第九项训练','缓存风险','其余训练风险','开发风险','缓存超额 %','其余训练超额 %','开发超额 %'],methods)
    layouts=layout_section(records,path,source,names,output)
    streams=section(records,output)
    if streams:
        streams.extend(common_section(records,output))
    def breakdown(k):
        row=[]
        for t in tasks:
            matched=[r for r in detail if r['method']=='fork-loop' and r['task']==t]
            require(tuple(r['panel'] for r in matched)==PANELS,'Missing populations')
            row.append([t,*[f"{r[k]:.6f}" for r in matched]])
        return table(['任务',*TITLE],row)
    text(output/'coverage.md',['# 其余旧训练题与固定缓存',
         '[实验入口](README.md) · [读出与局部敏感度](../README.md#缓存之外的旧训练题) · [汇总](coverage.csv) · '
         '[逐项](coverage-tasks.csv) · [生成失答](protection.md)',
         '对同一第八阶段模型，按八个旧任务分别取 32 道原缓存题、其余 1,568 道原训练题与全部 256 道开发题。'
         '两组训练题都已参加过原任务的 16 遍训练。各组先对题内位置等权，再对题等权。'
         '三组读出均在训练完成后进行，沿用各旧任务退出时的教师和固定参考答案前缀。',
         '## 开始学习第九项前',entrance,
         '逐位命中是给定参考前缀时 logits 最大对应的 token 等于该位置标签的比例，含 EOS。'
         '整题命中要求所有位置均匹配，可能排除其他有效答案。局部敏感度是分桶残差对当前 logits 的雅可比平方范数，'
         '只描述输出层的局部几何。',breakdown('sensitivity'),
         '## 学完第九项后',outcomes,
         '风险以每道题退出其原任务时的分布为锚，超额指终点风险高于 $\\max(R_8,0.01)+10^{-6}$。'
         '各行都在同一固定题目集合上读取。InfLoRA 和普通逐任务 LoRA 训练第九项时没有使用这个缓存。',
         '### LGR 各旧任务终点风险',breakdown('mean1'),
         '不同集合的题目可能有难度差异。这里没有随机化是否接受原任务训练，无法据此估计训练暴露的因果作用。',
         *entry_matched(data,source,tasks,names,output),*layouts,*streams])


if __name__=='__main__':
    render()
