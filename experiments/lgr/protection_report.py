"""Old training versus development risks and sufficient margins on correct rollouts."""
import gzip
from hashlib import sha256
import json
from math import fsum

import numpy as np

from . import metrics
from .metrics import require
from .report import ARMS, HERE, label, save, table, text

EPS = .01
TOL = .000001


def summarize(data, before, correct, after):
    measures = {}
    n=len(correct)
    require(set(data['answers'])=={str(i) for i,v in enumerate(correct) if v} and len(after)==n,
            'Mismatch with previously correct examples')
    for group in ('train','dev'):
        x,y=(np.array(r[group],float) for r in (before,data))
        require(x.shape==y.shape and x.ndim==1 and len(x)>0 and (group!='dev' or len(x)==n)
                and 0<=min(x.min(),y.min()) and np.isfinite(x+y).all(), 'Invalid risk panels')
        limit=np.maximum(x,EPS)+TOL
        measures.update({group+'_n':len(x),group+'_before':float(x.sum()),group+'_after':float(y.sum()),
                         group+'_over0':int((x>EPS).sum()),group+'_over1':int((y>EPS).sum()),
                         group+'_excess':int((y>limit).sum()),group+'_rise':int((y>x+TOL).sum())})
    answers = data['answers']
    lost = {str(i) for i in range(n) if correct[i] and not after[i]}
    require(all(answers[k]['first']>0 for k in lost), 'A lost answer needs a changed token')
    require(all(0<=r['risk']<=8.0001 and 0<=r['threshold']<=2.0001 and
                (r['first']>0 and 0<=r['at_first']<=8.0001 or r['first']==0 and r['at_first'] is None)
                and (r['path_match'] or r['threshold']==0.)
                and (not r['agree'] or (not r['torch_unchanged'] if r['first'] else
                     r['torch_unchanged'] and r['path_match']))
                and (r['torch_unchanged'] or r['risk']+1.e-7>=r['threshold']) for r in answers.values()),
            'Invalid margin or response')
    def count(predicate,indices=answers):
        return int(sum(bool(predicate(answers[i])) for i in indices))
    def certified(r):
        return r['risk']+1.e-7<r['threshold']
    selected=np.asarray(correct,dtype=bool)
    measures.update(start=len(answers),lost=len(lost),
                    start_risk=float(y[selected].sum()),start_excess=int((y[selected]>limit[selected]).sum()),
                    lost_excess=int(sum(y[int(i)]>limit[int(i)] for i in lost)),
                    changed=count(lambda r:r['first']>0),all_agree=count(lambda r:r['agree']),
                    torch_changed=count(lambda r:r['path_match'] and not r['torch_unchanged']),
                    lost_below_limit=int(sum(y[int(i)]<=limit[int(i)] for i in lost)),
                    lost_below_abs=int(sum(y[int(i)]<=EPS for i in lost)),
                    path_match=count(lambda r:r['path_match']),safe_at_eps=count(lambda r:EPS<r['threshold']),
                    low=count(lambda r:r['risk']<=EPS),certified=count(certified),
                    lost_certified=count(certified,lost),
                    lost_output_low=count(lambda r:r['risk']<=EPS,lost),
                    lost_peak_only=count(lambda r:r['risk']<=EPS<r['at_first'],lost),
                    lost_agree=count(lambda r:r['agree'],lost),
                    lost_low_agree=count(lambda r:r['agree'] and r['risk']<=EPS,lost),
                    lost_peak_agree=count(lambda r:r['agree'] and r['risk']<=EPS<r['at_first'],lost))
    return measures


def render(records=HERE/'records'/'256000',output=HERE/'report',path=None):
    def read(p):
        return json.loads(gzip.decompress(p.read_bytes()))
    def key(p):
        return sha256(p.read_bytes()).hexdigest()
    payload = read(path or records/'protection.json.gz')
    ref = records/'single-step.json.gz'
    frozen = read(ref)
    require(payload['frozen']==key(ref) and frozen['signature']==payload['signature'], 'Different replay')
    methods=['fork-'+a for a in ARMS]+['inflora']
    require(set(payload['records'])==set(payload['after'])==set(methods) and len(payload['before'])==8,
            'Incomplete protection experiment')
    files={name:records/(name+'.json.gz') for name in methods}
    require(payload['records']=={k:key(p) for k,p in files.items()},'Unpaired score records')
    sources=[read(p) for p in files.values()]
    panels=metrics.validate(sources)
    tasks=sources[0]['tasks'][:8]
    for side,x in [('before',payload['before']),('after',payload['after']['fork-loop'])]:
        require(np.allclose([r['train'] for r in x],frozen['anchors'][side],rtol=1.e-6,atol=1.e-8),
                'Nonmatching teacher or old training records')
    totals,per_task,entry=[],[],{}
    for name in methods:
        x=panels[name]
        group = []
        for j,(a,b) in enumerate(zip(payload['before'],payload['after'][name],strict=True)):
            require(len(a['train'])==32, 'Expected 32 cached examples per old task')
            r=summarize(b,a,x[7,j],x[8,j])
            common={k:(d['path_match'],d['threshold']) for k,d in b['answers'].items()}
            require(entry.setdefault(j,common)==common, 'Changed entry trajectory or margin')
            per_task.append(dict(method=name,j=j+1,task=tasks[j],**r))
            group.append(r)
        # Python 3.11 and 3.12+ use different float accumulation for sum().
        totals.append(dict(method=name,**{k:(fsum if isinstance(v,float) else sum)(r[k] for r in group)
                                         for k,v in group[0].items()}))
    save(output/'protection.csv',totals)
    save(output/'protection-tasks.csv',per_task)
    def score(k,r):
        return f"{r[k+'_after']/r[k+'_n']:.4f}"
    def main_table(rows,heading):
        return table([heading,'缓存风险','超额题数','开发风险','超额题数','失答','其中未超额','其中 ≤ 0.01'],[
            [r.get('task',label(r['method'])),score('train',r),r['train_excess'],score('dev',r),
             r['dev_excess'],r['lost'],r['lost_below_limit'],r['lost_below_abs']] for r in rows])
    def outputs_table(rows,heading):
        return table([heading,'起点答对','失答','均值小','首处大','后端一致','一致且均值小','一致且首处大'],[
            [r.get('task',label(r['method'])),r['start'],r['lost'],r['lost_output_low'],r['lost_peak_only'],
             r['lost_agree'],r['lost_low_agree'],r['lost_peak_agree']] for r in rows])
    def initial_table(rows,heading):
        def rate(a,b):
            return f"{a} / {b} ({100*a/b:.1f}%)" if b else '—'
        return table([heading,'起点答对','终点风险','超额组失答','未超额组失答'],[
            [r.get('task',label(r['method'])),r['start'],
             f"{r['start_risk']/r['start']:.4f}" if r['start'] else '—',
             rate(r['lost_excess'],r['start_excess']),rate(r['lost_below_limit'],r['start']-r['start_excess'])]
            for r in rows])
    initial=totals[0]
    old=[r for r in per_task if r['method']=='fork-loop']
    doc=['# 旧题风险与生成答案的变化',
         '[结果入口](README.md) · [离线读出与推导](../README.md#旧题保护与生成决策) · '
         '[各方法](protection.csv) · [逐任务](protection-tasks.csv) · [输出格式](retention.md)',
         '在观察第九项切换结果后追加。所有分数使用已归档的 vLLM 贪心生成。'
         '概率由训练后端在相同的合并权重上读出，记录只用于分析。',
         '## 以各旧任务刚训练完的预测为参照',
         '固定参考答案前缀，每项训练缓存 32 题、开发集 256 题。表内风险为第九项结束时的均值。'
         f"第八项的共同入口在缓存和开发集上的均值分别为 {initial['train_before']/256:.4f}、"
         f"{initial['dev_before']/2048:.4f}。"
         '超额指该题终点风险超过 $\\max(0.01,R_8)+10^{-6}$，按缓存与开发集分别计数。'
         '这是两端的诊断阈值，训练的单步约束只作用于当步采样的训练题。',
         '失答指开发集从对变错。末两列均只统计失答，其中未超额允许起点已偏离教师，最后一列直接比较终点风险与 0.01。',
         main_table(totals,'方法'),'### LGR 各旧任务',main_table(old,'任务'),
         '## 限定为入口答对的题',
         '仍按各项退出时的教师和参考答案前缀计算，表内为终点风险的题平均。每格按失答数、该组题数和失答比例列出。'
         '超额分组使用第九阶段结束后的模型。不同方法的分组成员可能不同，这些比例描述同一模型内的关联。',
         initial_table(totals,'方法'),initial_table(old,'LGR 各任务'),
         '## 以第八阶段答对时实际生成的 token 为前缀',
         '改以第八阶段在该生成路径上的预测为参照。均值小表示从对变错且整道题的平均风险不超过 0.01。'
         '首处大为其中首个发生分歧的 token 位置风险大于 0.01 的题。'
         '后端一致要求在该位置及之前的相同前缀上，两个模型的训练后端 argmax 都和各自的 vLLM 输出一致。'
         '该列及最后两列限定在失答中。',
         outputs_table(totals,'方法'),'### LGR 生成路径',outputs_table(old,'任务'),
         '## 同一读出下的充分条件',
         '只对第八阶段答对的题计算。完整复现为第八阶段训练后端的逐位 argmax 与 vLLM 整段生成相符。'
         '门限足够指在此基础上 0.01 严格小于该题的保守稳定界。实测足够指实际风险加 $10^{-7}$ 仍小于稳定界。'
         '此界只适用于给定前缀和该后端的概率。超出充分界时，答案仍然可能相同。',
         table(['方法','起点答对','完整复现','门限足够','实测足够','实测足够但 vLLM 失答'],[
             [label(r['method']),r['start'],r['path_match'],r['safe_at_eps'],r['certified'],r['lost_certified']]
             for r in totals]),
         '### 生成序列和读出的一致性',
         'vLLM 序列改变包括改变答案后仍正确的题。训练后端列只统计第八阶段能完整复现的题，'
         '检查第九阶段的 argmax 在原路线任一位置是否发生变化。它没有重新生成后续答案。'
         '首处分歧一致列统计两种后端在首个 vLLM 分歧位置及其之前都相符的题，若无分歧则要求整段相符。',
         table(['方法','起点答对','vLLM 序列改变','训练后端复现入口','训练后端选择改变','首处分歧一致'],[
             [label(r['method']),r['start'],r['changed'],r['path_match'],r['torch_changed'],r['all_agree']]
             for r in totals]),
         'CSV 中风险 before 和 after 是各自面板的题级总和，均值用对应的 n 归一化。start_risk 用 start 归一化。']
    text(output/'protection.md',doc)


if __name__=='__main__':
    render()
