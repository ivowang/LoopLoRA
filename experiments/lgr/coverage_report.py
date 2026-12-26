"""Cached versus non-cached examples from the same old training tasks."""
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
         *layout_section(records,path,source,names,output),*section(records,output)])


if __name__=='__main__':
    render()
