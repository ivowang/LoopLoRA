"""Rebuild all score tables using only the versioned records, Python and NumPy."""
import argparse
from collections import Counter
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np

from experiments.lgr.metrics import digest, flips, interval, parts, require, stream, weights
from experiments.lgr.report import fmt, save, table, text
from experiments.lgr.retention import decompose, joint_exit

HERE=Path(__file__).resolve().parent
HOSTS={'lora':'顺序 LoRA','inflora':'InfLoRA'}
MODES={'adam':'Adam','loop':'跨轮重组','penalty':'历史正则','global':'全空间转向','sample':'按样本分组'}
ORDER=tuple(f'{host}-{mode}' for host in HOSTS for mode in MODES)
TASKS=np.arange(10)
CONTROLS=('global','penalty','sample')


def select_arms(primary=False,controls=None):
    """Keep both hosts and both native controls even in an interim report."""
    if controls is None:
        if not primary:
            return ORDER
        controls=()
    else:
        require(not primary and len(set(controls))==len(controls)>0 and set(controls)<=set(CONTROLS),
                'Specify complete control pairs only')
    modes={'adam','loop',*controls}
    return tuple(a for a in ORDER if a.split('-')[1] in modes)


def selection_options(cli):
    group=cli.add_mutually_exclusive_group()
    group.add_argument('--primary',action='store_true')
    group.add_argument('--controls',nargs='+',choices=CONTROLS,
                       help='Include both hosts for the main experiment and these control pairs')


def read(path):
    return json.loads(gzip.decompress(path.read_bytes()))


def label(arm):
    h,m=arm.split('-')
    return f'{HOSTS[h]} · {MODES[m]}'


def cube(data,size=256):
    ks=[0] if data.get('arm')=='base' else list(range(1,11))
    cells=data['cells']
    require(len(cells)==10*len(ks) and {(c['k'],c['position']) for c in cells}==
            {(k,j) for k in ks for j in range(1,11)},'Missing or repeated cell')
    x=np.empty((len(ks),10,size),dtype=float)
    for c in cells:
        values=c['pass']
        require(len(values)==size and set(values)<={0,1} and sum(values)==c['score']*size,
                'Nonbinary or inconsistent pass counts')
        x[ks.index(c['k']),c['position']-1]=values
    return x


def check_panels(archives,size=256):
    inputs,first,stages,hosts={},{},{},{}
    seen=set()
    for item in archives:
        arm=item['arm']
        require(arm in (*ORDER,'base') and arm not in seen and item['tag']=='ouro-crg' and
                len(set(item['tasks']))==len(item['tasks'])==10 and item['budget']==256000 and
                all(item[key]==archives[0][key] for key in ('tasks','decoder','schedule','driver')),
                'Mismatched generation protocol, arm or training budget')
        seen.add(arm)
        cube(item,size)
        for c in item['cells']:
            k,j=c['k'],c['position']
            fields=tuple(c[key] for key in ('ids','prompts','task','cap','hardware'))
            model=c['model'],c['projection_sha256']
            require(inputs.setdefault(j,fields)==fields and c['task']==item['tasks'][j-1]
                    and stages.setdefault((arm,k),model)==model and c['decoder']==digest(item['decoder']),
                    'Mismatched panels or weights')
            require(all(len(c[f])==size and set(c[f])<={0,1} for f in ('length','valid'))
                    and len(c['tokens'])==size and all(
                    0<n<=c['cap'] and (not capped or n==c['cap']) and ok<=v
                    for n,capped,ok,v in zip(c['tokens'],c['length'],c['pass'],c['valid'],strict=True)),
                    'Invalid answer metadata')
            if k:
                stage=item['training']['stages'][k-1]
                require(c['model']==stage['weights'],'Modified checkpoint')
                if k==1:
                    host=arm.split('-')[0]
                    key=c['projection_sha256'],c['rows_sha256'],digest(c['pass'])
                    require(first.setdefault((host,j),key)==key and hosts.setdefault(host,stage['factors'])==stage['factors'],
                            'Same-host first weights or decoded answers differ')


def summary(x):
    result=stream(x)
    require(abs(result['P']-result['A']+.9*result['F'])<1e-9,'Inconsistent decomposition')
    return result


def before(x,base):
    return np.concatenate((base[0,:1],x[TASKS[:-1],TASKS[1:]]))


def paired(x,y):
    left,right=parts(x,'stream'),parts(y,'stream')
    return {k:interval(left[k]-right[k],int(k=='gain')) for k in ('A','F','P','gain')}


def ci(values):
    v,lo,hi=values
    return f'{v:+.2f} [{lo:+.2f}, {hi:+.2f}]'


def endpoint_radius(effects,draws):
    """A common band for the full family's endpoint differences, in percentage points."""
    require(effects.ndim==draws.ndim==3 and len(effects)>0 and draws.shape[1]>0 and
            effects.shape[1:]==draws.shape[::2] and np.isin(effects,[-1,0,1]).all() and
            np.all(draws>=0) and np.all(draws.sum(2)==draws.shape[-1]),'Invalid paired draws')
    change=[]
    for delta in effects:
        totals=np.einsum('kbi,ki->b',draws,delta.astype(np.float32),optimize=False)
        change.append(np.abs(totals.astype(float)-float(delta.sum()))*100./delta.size)
    return float(np.quantile(np.max(change,axis=0),.95))


def native_comparisons(panels,names,out):
    pairs=[(arm,arm.split('-')[0]+'-adam') for arm in panels if not arm.endswith('-adam')]
    require(all(ref in panels for _,ref in pairs),'Missing same-host reference')
    band=None
    if set(panels)==set(ORDER):
        difference=np.stack([panels[a][-1]-panels[b][-1] for a,b in pairs])
        band=endpoint_radius(difference,weights(difference.shape[-1]))
    rows,tasks,estimates,sensitivity=[],[],[],[]
    for arm,ref in pairs:
        left,right=panels[arm],panels[ref]
        effects=paired(left,right)
        v=effects['P'][0]
        task,_=gap_path(left,right,names)
        low=min(r['without'] for r in task)
        high=max(r['without'] for r in task)
        counts=[sum(r[k] for r in task) for k in ('immediate','retention','final')]
        tasks.extend(dict(candidate=arm,reference=ref,**r) for r in task)
        result=dict(candidate=arm,reference=ref)
        for key,(point,l,h) in effects.items():
            result.update({key:point,key+'_lo':l,key+'_hi':h})
        rows.append(dict(result,simultaneous_lo=v-band if band is not None else None,
                         simultaneous_hi=v+band if band is not None else None,
                         min_without=low,max_without=high))
        estimates.append([label(arm),*(ci(effects[k]) for k in ('A','F','P')),
                          *([f'[{v-band:+.2f}, {v+band:+.2f}]'] if band is not None else [])])
        sensitivity.append([label(arm),*counts,fmt(low,True),fmt(high,True)])
    save(out/'adam.csv',rows)
    save(out/'adam-tasks.csv',tasks)
    text(out/'adam.md',['# 各种更新相对同一宿主原生 Adam 的变化',
        '[主结果](README.md) · [跨轮方案对各参照](paired.md) · [汇总 CSV](adam.csv) · [逐项分差与共同答对题](adam-tasks.csv)',
        '跨轮与 Adam 的两对比较为预设主比较。读到 InfLoRA 历史正则的分数后增加本页，统一报告各组相对 Adam 的差值。其余比较均为探索性分析。单位为百分点。正的 ΔF 表示旧项净下降更大。',
        '每项固定 256 道开发题，按任务内有放回抽样 10,000 次，种子 101。相同任务在不同宿主、更新方式和阶段共用相同题目权重。各单项区间取 2.5% 和 97.5% 分位数。全部区间都只衡量固定模型的题目抽样误差。',
        (f'最后一列是八个终点分差的近似同时 95% 区间。每次重抽样先计算各分差与其点估计的绝对偏差，再取八者中最大值。最大值分布的 95% 分位数为 {band:.3f} 个百分点，用作共同半宽。范围仅包括这八个终点比较。' if band is not None else
         '阶段性报告仅列单个分差的 95% 区间。全部十组归档后再对八个终点分差同时计算区间。'),
        table(['更新','ΔA','ΔF','ΔP']+(['ΔP 同时区间'] if band is not None else []),estimates),
        '## 终点差从哪些题目产生',
        '前三列为十项刚学完时的答对数之差、之后旧题净变化之差、终点答对数之差。前两列相加等于第三列。最后两列逐次从计分中去掉一项，给出其余九项终点均分差的范围。训练课程完整保留。',
        table(['更新','即时差','保留变化差','终点差','九项 ΔP 最小','九项 ΔP 最大'],sensitivity)])


def contrast_pairs(arms):
    for h in HOSTS:
        for ref in ('adam','global','sample','penalty'):
            l,r=f'{h}-loop',f'{h}-{ref}'
            if l in arms and r in arms:
                yield l,r


def per_task(x,base,names):
    pre=before(x,base)
    for i,name in enumerate(names):
        a,p=x[i,i],x[-1,i]
        yield dict(task=name,entry=100*pre[i].mean(),immediate=100*a.mean(),gain=100*(a-pre[i]).mean(),
                   final=100*p.mean(),forgetting=100*(a-p).mean() if i<9 else None,**flips(a,p))


def transitions(x,names,arm):
    require(x.shape[:2]==(10,10) and len(names)==10 and np.isin(x,[0,1]).all(),'Incomplete transition history')
    rows=[]
    for k in range(1,10):
        for j in range(k):
            f=flips(x[k-1,j],x[k,j])
            rows.append(dict(arm=arm,stage=k+1,incoming=names[k],position=j+1,old_task=names[j],
                             net=f['won']-f['lost'],**f))
    require(sum(r['net'] for r in rows)==x[-1].sum()-x[TASKS,TASKS].sum(),'Broken loss accounting')
    return rows


def joint(x,y,names,arm,ref):
    """Restrict retention to items both methods learned, plus the complementary strata."""
    rows=[]
    for q in joint_exit(x,y,names,ref):
        rows.append(dict(candidate=arm,reference=ref,task=q['task'],group=q['group'].replace('lgr','candidate'),
                         n=q['n'],candidate_correct=q['lgr_correct'],reference_correct=q['other_correct'],gap=q['gap']))
    shared=[r for r in rows if r['group']=='both']
    summary={k:sum(r[k] for r in shared) for k in ('n','candidate_correct','reference_correct')}
    for k in ('both','candidate_only','other_only','neither','last'):
        summary[k]=sum(r['gap'] for r in rows if r['group']==k)
    return rows,dict(summary,end_gap=sum(r['gap'] for r in rows))


def retention(panels,archives,names,out):
    stage,flow,joints,alive,paths,shared=[],[],[],[],[],[]
    cols=('start','always','back','lost','won','capped','invalid_uncapped','valid_uncapped')
    for arm,x in panels.items():
        cells=transitions(x,names,arm)
        flow.extend(cells)
        stage.append([label(arm),*(sum(c['net'] for c in cells if c['stage']==j) for j in range(2,11)),
                      sum(c['net'] for c in cells)])
        parts=decompose(dict(archives[arm],method=arm),x,'stream')
        paths.extend(parts)
        alive.append([label(arm),*(sum(q[key] for q in parts) for key in cols)])
    for arm,ref in contrast_pairs(panels):
        rows,group=joint(panels[arm],panels[ref],names,arm,ref)
        joints.extend(rows)
        shared.append([label(arm),label(ref),*group.values()])
    save(out/'transitions.csv',flow)
    save(out/'shared.csv',joints)
    save(out/'retention.csv',paths)
    text(out/'retention.md',['# 从刚学完到终点，哪些题发生了变化',
        '[汇总](README.md) · [逐项切换](transitions.csv) · [共同答对题](shared.csv) · [旧题去向](retention.csv)',
        '## 各训练阶段对旧题的净影响',
        '第 k 列统计学完第 k 项之后，前 k−1 项相对上一阶段新答对减失答的题数。逐项相邻差求和等于终点答对数减各项刚学完的答对数。总和乘以 100 / 2,560 得到 P−A，乘以 −100 / 2,304 得到 F。',
        table(['更新方式',*range(2,11),'合计'],stage),
        '## 从即时答对的旧题出发',
        '前九项即时答对数等于始终答对、曾失答后恢复和终点失答之和。恢复和始终答对按每项刚学完至终点的阶段评测判定。新答对从即时答错的题中统计。最后三列将终点失答依次分为触及长度上限、未触及上限且格式无效、未触及上限且格式有效。逐项 CSV 的 `same_tokens` 仅统计最后一类中终点生成 token 数与刚学完时相同的题。',
        table(['更新方式','即时答对','始终答对','恢复','失答','新答对','长度上限','格式无效','格式有效'],alive),
        '## 在相同题目上比较保留',
        '前三个数字分别为两组在前九项刚学完时都答对的题数，以及其中前者和后者在终点仍答对的题数。随后五列为各组题目对终点答对数差值的贡献，前者减后者。第十项不再经历后续训练，单列计入总差。分组依赖于两条训练轨迹的即时结果，属于事后描述。',
        table(['跨轮','对照','共同答对','前者保留','后者保留','共同答对组','仅前者组','仅后者组','都错组','末项','总差'],shared,2)])


def gap_path(x,y,names):
    """Two partitions of the endpoint gap, by evaluation task and by arrival time."""
    require(len(names)==10 and x.shape==y.shape and x.ndim==3 and x.shape[:2]==(10,10)
            and x.shape[-1]>0 and np.isin(x,[0,1]).all() and np.isin(y,[0,1]).all(),
            'Incomplete paired path')
    gap=x.astype(np.int8)-y.astype(np.int8)
    common=(x[TASKS,TASKS]==1)&(y[TASKS,TASKS]==1)
    total=int(gap[-1].sum())
    task,stage=[],[]
    prev=both_prev=0
    for i,name in enumerate(names):
        arrival=int(gap[i,i].sum())
        ending=int(gap[-1,i].sum())
        keep={key:int(np.count_nonzero(common[i] & (x[-1,i]==u) & (y[-1,i]==v))) if i<9 else None
              for key,u,v in [('keep_both',1,1),('keep_candidate',1,0),('keep_reference',0,1),('keep_neither',0,0)]}
        if i<9:
            require(sum(keep.values())==common[i].sum()
                    and keep['keep_candidate']-keep['keep_reference']==gap[-1,i,common[i]].sum(),
                    'Common exit-correct subset mismatch')
        task.append(dict(task=name,immediate=arrival,retention=ending-arrival,final=ending,
             common=int(common[i].sum()) if i<9 else None,
             common_gap=int(gap[-1,i,common[i]].sum()) if i<9 else None,
             without=100*(total-ending)/(9*gap.shape[2]),**keep))
        current=int(gap[i,:i+1].sum())
        old=int((gap[i,:i]-gap[i-1,:i]).sum()) if i else 0
        both=int(gap[i,:i][common[:i]].sum())
        require(current==prev+arrival+old,'Seen-task difference mismatch')
        stage.append(dict(stage=i+1,incoming=name,immediate=arrival,old_change=old,
                          both_change=both-both_prev,difference=current))
        prev,both_prev=current,both
    require(sum(q['final'] for q in task)==prev==total
            and sum(q['common_gap'] for q in task[:-1])==both_prev
            and sum(q['retention'] for q in task)==sum(s['old_change'] for s in stage),
            'Endpoint partitions do not agree')
    return task,stage


def path_report(panels,names,out):
    summary_rows,partitions,by_task,by_stage,shared=[],[],[],[],[]
    for a,b in contrast_pairs(panels):
        task,stage=gap_path(panels[a],panels[b],names)
        by_task.extend(dict(candidate=a,reference=b,**r) for r in task)
        by_stage.extend(dict(candidate=a,reference=b,**s) for s in stage)
        gaps=[r['final'] for r in task]
        omitted=[r['without'] for r in task]
        signs='/'.join(str(sum(np.sign(v)==d for v in gaps)) for d in (1,0,-1))
        summary_rows.append([label(a),label(b),signs,*(sum(r[k] for r in task) for k in
                            ('immediate','retention','final')),fmt(min(omitted),True),fmt(max(omitted),True)])
        shared.append([label(a),label(b),*(sum(r[k] for r in task[:-1]) for k in
                       ('common','keep_both','keep_candidate','keep_reference','keep_neither'))])
        partitions.extend([f'## {label(a)} 相对 {label(b)}',
            '按评测任务拆分。前三个数字列相加关系为即时差 + 保留变化差 = 终点差。共同答对和其中终点差仅对前九项计算。末列逐次去掉本行的评测任务，重算其余九项的终点平均分差。',
            table(['任务','即时差','保留变化差','终点差','共同答对','其中终点差','去掉该项后 ΔP'],
                  [[r['task'],r['immediate'],r['retention'],r['final'],r['common'] if i<9 else '—',
                    r['common_gap'] if i<9 else '—',fmt(r['without'],True)] for i,r in enumerate(task)]),
            '按训练阶段拆分。每行的已见题累计差 = 上一行累计差 + 本项即时差 + 此阶段旧题净变化差。共同题一列已计入旧题列。',
            table(['阶段','刚学完的任务','本项即时差','旧题净变化差','其中共同题变化差','已见题累计差'],
                  [list(s.values()) for s in stage],2)])
    save(out/'gap-tasks.csv',by_task)
    save(out/'gap-stages.csv',by_stage)
    text(out/'path.md',['# 终点分差集中在哪些任务，在哪个阶段出现',
        '[结果汇总](README.md) · [配对区间](paired.md) · [每个任务](gap-tasks.csv) · [每个阶段](gap-stages.csv)',
        '事后描述。均为跨轮组减同一宿主的对照。除 ΔP 的单位为百分点，其余差值都是答对题数之差。全十项每多答对一题，平均分增加 100/2,560 个百分点。共同题指两组在该项刚学完时都答对的题，后续可以失答或恢复。',
        '正、零、负统计十项终点分差的符号。末两列给出每次去掉一项计分后九项均分差的最小值和最大值。所有模型都按原顺序学过十项，未删去任何训练任务。这两个值只衡量汇总结果对计分任务的敏感程度。',
        table(['候选','对照','正/零/负','即时差','保留变化差','终点差','九项 ΔP 最小','九项 ΔP 最大'],
              summary_rows,2),
        '## 在刚学完时共同答对的旧题中，最终还答对哪些',
        '前九项的共同题按终点逐题分为四组。双方都保留与仅一方保留相加，分别给出该方法保留的共同题总数。',
        table(['候选','对照','共同题','终点都对','仅候选对','仅对照对','终点都错'],shared,2),*partitions])


def comparisons(panels,names,out):
    full,bytask,rows,task_rows=[],[],[],[]
    for a,b in contrast_pairs(panels):
        left,right=panels[a],panels[b]
        effects=paired(left,right)
        full.append([label(a),label(b),*(ci(values) for values in effects.values())])
        rows.extend(dict(candidate=a,reference=b,metric=k,mean=x,low=lo,high=hi)
                    for k,(x,lo,hi) in effects.items())
        sub=[]
        for i,name in enumerate(names):
            ai=left[i,i]-right[i,i]
            pi=left[-1,i]-right[-1,i]
            fi=ai-pi
            ret=interval(pi[None],i)
            sub.append([name,fmt(100*ai.mean(),True),fmt(100*fi.mean() if i<9 else None,True),
                        ci(ret),int((pi==1).sum()),int((pi==-1).sum())])
            task_rows.append(dict(candidate=a,reference=b,task=name,delta_A=100*ai.mean(),
                                  delta_F=100*fi.mean() if i<9 else None,delta_P=ret[0],
                                  low=ret[1],high=ret[2],only_candidate=int((pi==1).sum()),
                                  only_reference=int((pi==-1).sum())))
        bytask.extend([f'## {label(a)} 相对 {label(b)}',
                       table(['任务','ΔA','ΔF','ΔP 与区间','仅前者终点答对','仅后者终点答对'],sub)])
    body=table(['候选','参照','ΔA','ΔF','ΔP','Δ学习增益'],full,2)
    text(out/'paired.md',['# 跨轮重组与同一宿主的逐题配对差','[汇总](README.md) · [整体 CSV](paired.csv) · [逐任务 CSV](paired-tasks.csv)',
        '前者减后者，单位为百分点。ΔF 为负表示净遗忘减少。固定各项的 256 道开发题，按任务独立有放回重抽 10,000 次，种子 101。同一道题跨更新方式与阶段共用抽样权重。区间为第 2.5 和 97.5 百分位，未校正多重比较，不包含重复训练的不确定性。学习增益按第 2 至 10 项取平均。',
        body,*bytask])
    save(out/'paired.csv',rows)
    save(out/'paired-tasks.csv',task_rows)
    return body


def stage_scores(x):
    """Aggregate only the tasks seen so far, retaining the original exit score of each."""
    require(x.ndim==3 and x.shape[:2]==(10,10) and x.shape[2]>0 and np.isin(x,[0,1]).all(),
            'Expected complete binary pass masks')
    n=x.shape[2]
    counts=x.sum(axis=2,dtype=np.int64)
    result=[]
    for k in range(1,11):
        learned=int(np.trace(counts[:k,:k]))
        seen=int(counts[k-1,:k].sum())
        result.append(dict(stage=k,step=k*1600,examples=k*25600,
                           immediate=100*learned/(k*n),seen=100*seen/(k*n),
                           forgetting=100*(learned-seen)/((k-1)*n) if k>1 else None))
    endpoint=summary(x)
    for key,score in [('immediate','A'),('seen','P'),('forgetting','F')]:
        require(abs(result[-1][key]-endpoint[score])<1e-9,'Stage aggregation mismatch')
    return result


def matrices(arms,panels,base,names,archives,out):
    cells,tasks=[],[]
    matrix=['# 训练阶段 × 评测任务','[汇总](README.md) · [逐格 CSV](cells.csv) · [逐任务拆分](tasks.md) · [阶段均分](stage-scores.csv) · [阶段曲线](figures/stages.pdf)',
            '行是已完成的训练阶段，列是评测任务的序号。每格为 256 道开发题的贪心 pass@1 百分数。对角线加粗，右上三角是尚未学习的任务。',
            '第 k 阶段的即时均分取前 k 个对角值，已见均分取第 k 行前 k 列。旧项净遗忘为前 k−1 个对角值减去第 k 行前 k−1 列后取平均。第一阶段没有旧项。第十阶段的三个数依次为 A、P、F。',
            table(['序号','任务','底座分数'],[[f'{i:02d}',name,fmt(100*base[0,i-1].mean())]
                                       for i,name in enumerate(names,1)],2)]
    items=['# 刚学完与最终保留','[汇总](README.md) · [阶段矩阵](matrices.md) · [逐项 CSV](tasks.csv)',
           'U 为学前分数，第一项使用冻结底座。A 为刚学完，P 为所有任务结束。F 为 A 减 P。失答指即时答对、终点答错，新答对为相反方向。最后一项没有后续任务。']
    for arm in ['base',*arms]:
        for c in archives[arm]['cells']:
            cells.append(dict(arm=arm,stage=c['k'],position=c['position'],task=c['task'],score=100*c['score'],
                              correct=sum(c['pass']),valid=sum(c['valid']),length_stops=sum(c['length']),
                              tokens=sum(c['tokens']),seconds=c['elapsed'],weights=c['model'],
                              projection=c['projection_sha256'],outputs=c['rows_sha256']))
        if arm=='base':
            continue
        x=panels[arm]
        mat=x.mean(-1)*100
        rows=[[name,*[f'**{v:.2f}**' if i==j else fmt(v) for j,v in enumerate(row)]]
              for i,(name,row) in enumerate(zip(names,mat,strict=True))]
        matrix.extend([f'## {label(arm)}',table(['阶段',*[f'{j:02d}' for j in range(1,11)]],rows)])
        sub=[]
        for rec in per_task(x,base,names):
            tasks.append(dict(arm=arm,**rec))
            sub.append([rec['task'],fmt(rec['entry']),fmt(rec['immediate']),fmt(rec['gain'],True),
                        fmt(rec['final']),fmt(rec['forgetting'],True),rec['lost'],rec['won']])
        items.extend([f'## {label(arm)}',table(['任务','U','A','A−U','P','F','失答','新答对'],sub)])
    save(out/'cells.csv',cells)
    save(out/'stage-scores.csv',[dict(arm=arm,**r) for arm in arms for r in stage_scores(panels[arm])])
    save(out/'tasks.csv',tasks)
    text(out/'matrices.md',matrix)
    text(out/'tasks.md',items)


def precision(rows):
    rejected=[r for r in rows if r.get('reason')=='constraint']
    if not rejected:
        return None
    n=sum(r['proposed_norm_error']>1.e-5 for r in rejected)
    g=sum(r['proposed_gain_error']>1.e-5 for r in rejected)
    both=sum(min(r['proposed_norm_error'],r['proposed_gain_error'])>1.e-5 for r in rejected)
    return dict(reverted=len(rejected),count_pct=100*len(rejected)/len(rows),
                length_violations=n,gain_violations=g,joint_violations=both,
                sign_only=len(rejected)-n-g+both,
                proposal_path_pct=100*sum(r['radius'] for r in rejected)/sum(r['radius'] for r in rows),
                median_ce=float(np.median([r['ce'] for r in rejected])),
                median_radius=float(np.median([r['radius'] for r in rejected])))


def movement(events):
    """Summarize only steps with a historical target and matched constraints."""
    rows=[r for r in events if 'accepted' in r and r['stage']>1]
    if not rows:
        return None
    yes=[r for r in rows if r['accepted']]
    active=[r for r in rows if r['dim']>0]
    why=Counter(r['reason'] for r in rows)
    def median(xs,k):
        return float(np.median([r[k] for r in xs])) if xs else None
    decrease=-sum(r['change'] for r in rows)
    return dict(steps=len(rows),accepted=len(yes),accept_pct=100*len(yes)/len(rows),
                improvement_all=decrease/len(rows),improvement_accepted=decrease/len(yes) if yes else None,
                movable=median(active,'movable'),shift=median(yes,'shift'),
                tangent=median(active,'tangent'),signed_change=sum(r['change'] for r in rows),
                max_gain_error=max(r['gain_error'] for r in rows),
                max_norm_error=max(r['norm_error'] for r in rows),
                **{f'dim_{i}':sum(r['dim']==i for r in rows) for i in range(5)},
                **{k:why[k] for k in ('no_space','non_descent','proxy','numerics','constraint')})


def turning_limits(events):
    """Separate the maximum rotation of the whole step from the turn actually used."""
    rows=[r for r in events if r['stage']>1 and r.get('accepted')]
    if not rows:
        return None
    dims,frac,chord,motion,radius=np.asarray([
        [r['dim'],r['movable'],r['shift'],r['motion'],r['radius']] for r in rows
    ],dtype=float).T
    require(np.isfinite([dims,frac,chord,motion,radius]).all()
            and np.isin(dims,(1,2,3,4)).all() and (frac>0).all() and (frac<=1+1e-6).all()
            and (chord>=0).all() and (radius>0).all() and (motion>0).all(),
            'Invalid realized rotation')
    ratio=motion/radius
    cosine=(1+ratio**2-chord**2)/(2*ratio)
    require((np.abs(cosine)<=1+1e-6).all(),'Impossible update angle')
    # The antipode of the projected Adam vector maximizes the chord.
    limit=np.degrees(2*np.arcsin(np.minimum(frac,1.)))
    actual=np.degrees(np.arccos(np.clip(cosine,-1.,1.)))
    return dict(accepted=len(rows),dim_min=int(dims.min()),dim_max=int(dims.max()),
                limit_deg=float(np.median(limit)),actual_deg=float(np.median(actual)),
                chord_fraction=float(np.median(chord/(2*frac))),
                max_chord_excess=float(max(0.,(chord-2*frac).max())),
                possible_obtuse=int((frac>np.sqrt(.5)).sum()),actual_obtuse=int((cosine<0).sum()))


def verified_events(records,arm,train):
    cfg=train['manifest']
    done=train['complete']
    s=train['swanlab']
    history=read(records/'logs'/(arm+'.json.gz'))
    require(cfg['arm']==arm and cfg['host']+'-'+cfg['mode']==arm and cfg['rank']==8
            and cfg['seed']==101 and cfg['depth']==4 and cfg['budget']==256000
            and cfg['schedule']=='959aa7c8a5c7da7ffb8fc3b8c7d5f519c4778748d0f60ad6f92f44a57c7cc7ee'
            and cfg['lr']==(.0003 if cfg['host']=='lora' else .0005)
            and done['signature']==digest(cfg)==train['tip']['signature']
            and done['records']==digest(history) and len(history)==done['g']==train['tip']['g']==16000
            and sum(t['rows'] for t in history)==done['examples']==256000
            and sum(t['tokens'] for t in history)==done['tokens']==4616784
            and all(t['g']==g and t['stage']==(g-1)//1600+1 for g,t in enumerate(history,1))
            and len(train['stages'])==10 and s['state']=='FINISHED' and s['records']==train['sampled_points']
            and s['scalars']==train['scalars']>0,'Training record mismatch')
    for k,stage in enumerate(train['stages'],1):
        require(stage['signature']==stage['boundary']['signature']==done['signature']
                and stage['g']==1600*k and stage['stage']==k==stage['boundary']['stage']
                and stage['tokens']==sum(row['tokens'] for row in history[:1600*k])
                and stage['examples']==25600*k,'Wrong stage alignment')
    return history


def reconstruction(rows):
    """Keep VJP roundoff separate from the accepted step and Adam state."""
    if not any('split_error' in r or 'sum_error' in r for r in rows):
        return []
    for row in rows:
        require(all(k in row and np.isfinite(row[k]) and row[k]>=0 for k in ('split_error','sum_error')),
                'Missing split diagnostics')
    def shift(r):
        return r['shift'] if r['accepted'] else 0.
    result=[]
    for name,group in [('all',rows),('start',[r for r in rows if r['g']%1600==1]),
                       ('other',[r for r in rows if r['g']%1600!=1])]:
        if not group:
            continue
        largest=max(group,key=lambda r:r['sum_error'])
        flagged=[r for r in group if r['sum_error']>.01]
        obs=dict(which=name,count=len(group),max_sum_g=largest['g'],max_sum_shift=shift(largest),
                 large_sum=len(flagged),large_sum_max_shift=max(map(shift,flagged),default=None))
        for key in ('split_error','sum_error'):
            q=np.quantile([r[key] for r in group],[.5,.99,1])
            obs.update({key+'_'+s:float(v) for s,v in zip(('p50','p99','max'),q,strict=True)})
        result.append(obs)
    return result


def penalty_scale(rows):
    p=np.array([q['penalty_norm'] for q in rows])
    n=np.array([q['norm'] for q in rows])
    require(len(rows) and np.isfinite(p).all() and np.isfinite(n).all() and (p>=0).all() and
            (n>0).all(),'Undefined history gradient scale')
    q=np.quantile(100*p/n,[.1,.5,.9])
    return dict(count=len(rows),regularizer=float(np.median(p)),combined=float(np.median(n)),
                pct_p10=q[0],pct_p50=q[1],pct_p90=q[2],over_100=int(np.sum(p>n)))


def costs(arms,archives,records,out):
    main,details,mech,durations,recon=[],[],[],[],[]
    checks,relative,turns=[],[],[]
    native,first=None,{}
    for arm in arms:
        a=archives[arm]
        tr=a['training']
        hist=verified_events(records,arm,tr)
        if arm.endswith('-penalty'):
            require(all(('penalty_norm' in r)==(r['stage']>1) for r in hist),'Incorrect penalty coverage')
            for k in (0,*range(2,11)):
                steps=[r for r in hist if r['stage']>1 and (k==0 or r['stage']==k)]
                relative.append(dict(arm=arm,stage=k or 'all',**penalty_scale(steps)))
        checks_split=reconstruction(hist)
        require(bool(checks_split)==arm.endswith(('-loop','-sample')),'Unexpected decomposition diagnostics')
        recon.extend(dict(arm=arm,**q) for q in checks_split)
        config=tr['manifest']
        batches=digest([[r['batch'],r['rows'],r['tokens']] for r in hist])
        if native is None:
            native=batches
        prefix=digest([[r['ce'],r['norm'],r['motion']] for r in hist[:1600]])
        require(batches==native and first.setdefault(config['host'],prefix)==prefix
                and a['schedule']==config['schedule'],'Unpaired steps or host-native prefix')
        t=tr['complete']
        time=sum(c['elapsed'] for c in a['cells'])
        boundaries=[s['boundary'] for s in tr['stages']]
        cal=sum(b.get('history_questions',0) for b in boundaries)
        extra=sum(b.get('history_seconds',0.) for b in boundaries)
        require(cal==9*config['history_rows'],'Different calibration budgets')
        main.append([label(arm),f"{t['elapsed']/3600:.2f}",cal,f"{extra/60:.2f}",f"{time/60:.2f}",
                     f"{t['peak']/2**30:.2f}",tr['scalars']])
        durations.append(dict(arm=arm,training_seconds=t['elapsed'],history_questions=cal,
                              history_seconds=extra,decoding_seconds=time,peak_bytes=t['peak'],
                              scalar_count=tr['scalars'],batch_sequence=batches,first_task=prefix,
                              run=tr['swanlab']['name']))
        for k in range(11):
            group=hist[(k-1)*1600:k*1600] if k else hist
            stats=movement(group)
            if stats:
                row=dict(arm=arm,stage=k if k else 'all',**stats)
                rotation=turning_limits(group)
                if rotation:
                    turns.append(dict(arm=arm,stage=k or 'all',**rotation))
                if k:
                    row.update({field:v for field,v in boundaries[k-1].items() if field.startswith('gram_')})
                    error=precision(group)
                    if error:
                        row.update(error)
                        checks.append([label(arm),k,error['reverted'],f"{error['count_pct']:.2f}%",
                                       f"{error['proposal_path_pct']:.3f}%",error['length_violations'],
                                       error['gain_violations'],error['joint_violations'],error['sign_only'],
                                       f"{error['median_ce']:.3g}",f"{error['median_radius']:.3g}"])
                mech.append(row)
                if not k:
                    details.append([label(arm),stats['accepted'],fmt(stats['accept_pct']),
                                    fmt(stats['movable']),fmt(stats['shift']),
                                    *(stats[key] for key in ('no_space','non_descent','proxy','numerics','constraint')),
                                    f"{stats['max_norm_error']:.2e}",f"{stats['max_gain_error']:.2e}"])
    save(out/'costs.csv',durations)
    save(out/'steps.csv',mech)
    save(out/'turns.csv',turns)
    turn_rows=[[label(r['arm']),r['accepted'],
                r['dim_min'] if r['dim_min']==r['dim_max'] else f"{r['dim_min']}–{r['dim_max']}",
                fmt(r['limit_deg']),fmt(r['actual_deg']),fmt(100*r['chord_fraction']),
                r['possible_obtuse'],r['actual_obtuse']] for r in turns if r['stage']=='all']
    save(out/'reconstruction.csv',recon)
    recon_rows=[[label(r['arm']), '各项首步' if r['which']=='start' else '其余步',r['count'],
                 *(f"{r[k]:.3g}" for k in ('split_error_max','sum_error_p50','sum_error_p99','sum_error_max')),
                 r['max_sum_g'],f"{r['max_sum_shift']:.3g}",r['large_sum']] for r in recon if r['which']!='all']
    save(out/'penalty.csv',relative)
    text(out/'training.md',['# 训练与选向核验','[汇总](README.md) · [成本 CSV](costs.csv) · [逐阶段诊断 CSV](steps.csv)',
        '各组监督量都是 256,000 题次、4,616,784 个答案 token、16,000 次更新。InfLoRA 在各阶段开始与结束另用 128 题标定，合计 2,560 题次。表中历史标定列单独统计优化器增加的开销。训练时间为训练器累计计时，含历史标定和中途保存。生成时间为各格生成用时之和。峰值为训练进程分配的显存。SwanLab 项目为 loora，列出已通过云端读回核验的标量数。',
        table(['方法','训练 h','历史题次','历史处理 min','生成 min','峰值 GiB','已核标量'],main),
        '历史处理时间包括离开任务时的响应计分和标定，末项只计分。逐阶段诊断 CSV 的 improvement_all 与 improvement_accepted 分别以全部有历史的更新、其中接受的更新为分母，计算相对同状态 Adam 的平均代理误差下降。不同宿主和不同轨迹的代理绝对量纲受其历史响应影响。',
        '## 有历史时的 14,400 次更新',
        '逐阶段 CSV 中 dim_0 至 dim_4 记录去掉当前梯度方向后的空间维数。非下降步在构造空间前回退，一并计入 dim_0。按样本与跨轮对照各自沿完整训练流更新，不能视为同一状态的比较。',
        'InfLoRA 的 gram_median 对训练时保存的 FP32 投影矩阵求双精度特征值，再按 PyTorch 的定义取下中位数。[独立谱统计](../records/spectra.csv)从输入矩开始用双精度投影，对两个中间值取平均。',
        '可动比例是正维空间内的可动半径除以原生步长的中位数。相对位移是已接受的候选与原生步的距离除以原生步长的中位数。回退次数分原因列出。两个误差上界统计实际写入，回退步的误差为零。全空间对照使用历史梯度确定的平面。具体数值、候选试步和训练批摘要在各自压缩日志中。',
        table(['方法','接受','接受 %','可动比例','相对位移','无空间','非下降','代理未降','数值','约束','最大范数误差','最大内积误差'],details),
        '## 整步转角的上限与实测值' if turns else '',
        r'事后按实际接受的更新统计。维数指去掉当前梯度方向后可动子空间的维数。记原生步长为 $r$，它在此子空间内的投影长度为 $\rho$。固定子空间外的分量时，将投影反向得到最长弦 $2\rho$，故整步与同状态 Adam 的夹角上限是 $2\arcsin(\rho/r)$。实测角用两步的实际长度和它们之间的距离按余弦定理计算。夹角的参照是同一步的 Adam 提议。' if turns else '',
        '角度单位为度。上限、实测角与弦长占比均为逐步计算后的中位数。弦长占比为实际位移差除以最长弦。末两列是理论上可超过 90 度及实际超过 90 度的步数。不同轨迹使用各自的状态。浮点写入后超过理论最长弦的最大正偏差除以原生步长，见[逐阶段 CSV](turns.csv) 的 max_chord_excess 列。' if turns else '',
        table(['方法','接受步数','维数','上限','实测角','弦长占比 %','可达钝角','实际钝角'],turn_rows) if turns else '',
        '## 历史正则在联合裁剪前的梯度量级' if relative else '',
        '历史列和合计列分别为历史正则梯度、任务与正则相加后的总梯度的范数中位数。比值列先逐步相除再取分位数，分母含历史梯度。当两个向量部分抵消时，比值可超过 100%。这些量在裁剪和 AdamW 预处理之前测量，无法直接换算成参数更新中的比例。[各阶段 CSV](penalty.csv)' if relative else '',
        table(['方法','步数','历史','合计','比值 P10 %','比值 P50 %','比值 P90 %','超过 100% 的步数'],
              [[label(r['arm']),r['count'],*(f"{r[key]:.5g}" for key in
                ('regularizer','combined','pct_p10','pct_p50','pct_p90')),r['over_100']]
               for r in relative if r['stage']=='all']) if relative else '',
        '## 四份贡献相加的数值误差',
        '梯度误差是四份数据梯度相加并乘以原裁剪系数后，距实际总梯度的相对范数。方向误差是四份预条件方向之和距原生 Adam 参数增量的相对范数。原生提议来自实际 AdamW 更新，四份方向只用来确定候选空间。方向误差与最终写入的范数、内积误差是不同的量。',
        '表中三列方向误差依次为中位数、第 99 百分位和最大值。峰值步号为方向误差最大的步骤。该步相对位移指实际调整与原生步的距离除以原生步长，未调整记零。最后一列是方向误差超过 0.01 的步数，只用于事后统计。各项首步均单列，顺序 LoRA 的动量跨项延续，InfLoRA 每项重置。[分组明细](reconstruction.csv)',
        table(['方法','步骤','计数','梯度最大','方向中位','方向 P99','方向最大','峰值步号','该步相对位移','超过 0.01'],recon_rows,2),
        '## 写入复核未通过的阶段' if checks else '',
        '只列有约束回退的阶段，分母为该阶段全部 1,600 步。步长占比将这些步骤的原生步长相加，除以所有步的原生步长之和。长度超限与内积超限可以重叠，阈值均为 10⁻⁵。仅变号指两项误差都在阈值内但提议失去一阶下降的步骤。最后两列是约束回退步的中位数。回退步实际采用原生 Adam，步长占比不能换算成任务分数。' if checks else '',
        table(['方法','阶段','约束回退','步数占比','步长占比','长度超限','内积超限','同时超限','仅变号','CE','原生步长'],checks) if checks else ''])


def run(records=HERE/'records',out=HERE/'report',primary=False,controls=None):
    arms=select_arms(primary,controls)
    archives={arm:read(records/(arm+'.json.gz')) for arm in ('base',*arms)}
    require(all(data['arm']==arm for arm,data in archives.items()),'Mislabeled run')
    check_panels(list(archives.values()))
    panels={a:cube(archives[a]) for a in arms}
    base=cube(archives['base'])
    names=archives['base']['tasks']
    out.mkdir(exist_ok=True,parents=True)
    costs(arms,archives,records,out)
    matrices(arms,panels,base,names,archives,out)
    retention(panels,archives,names,out)
    path_report(panels,names,out)
    paired_table=comparisons(panels,names,out)
    if len(arms)>4:
        native_comparisons(panels,names,out)
    rows=[dict(arm=a,**summary(panels[a])) for a in arms]
    save(out/'scores.csv',rows)
    scores=table(['更新方式','即时 A','终点 P','旧项 F','学习增益','失答','新答对'],
        [[label(t['arm']),fmt(t['A']),fmt(t['P']),fmt(t['F'],True),fmt(t['gain'],True),
          t['lost'],t['won']] for t in rows])
    text(out/'README.md',['# Ouro × CRG 256k　顺序 LoRA 与 InfLoRA 的优化器比较',
        '[实验协议与复现](../README.md) · [阶段矩阵](matrices.md) · [逐任务分数](tasks.md) · [各组与 Adam 的差值](adam.md) · [实验图](figures/README.md) · [总表 CSV](scores.csv)' if len(arms)>4 else
        '[实验协议与复现](../README.md) · [阶段矩阵](matrices.md) · [逐任务分数](tasks.md) · [实验图](figures/README.md) · [总表 CSV](scores.csv)',
        'Ouro-1.4B，原生四轮，种子 101，十任务，每阶段每项 256 道开发题，统一 vLLM 贪心解码。每条训练流均为本轮从初始状态训练。所有同一宿主配置在第一项的梯度范数、逐步交叉熵、更新范数、结束因子和生成结果完全一致。',
        '本页列出已完成的两对主比较，附加对照另行训练。' if primary else
        ('本页包括两对主比较和已核验的机制对照。其余对照尚未纳入。' if len(arms)<len(ORDER) else ''),
        '## 逐组结果',scores,
        'A 和 P 分别为刚学完各任务时及训练结束时的十项均分。F 对前九项计算刚学完到最终的净下降，故 P = A − 0.9 F。学习增益按第 2 至 10 项计算即时与学前之差，沿用此前的口径。逐项表另给出第一项的冻结底座分数。失答与新答对均在前九项的 2,304 道题上计数。',
        '## 按问题查阅',
        table(['问题','数据与核对'],[
            ['从哪一阶段开始损失旧题得分','[即时与已见均分图](figures/stages.pdf) · [逐阶段均分](stage-scores.csv) · [各任务得分](matrices.md)'],
            ['哪些任务贡献了分差','[配对差](paired.md) · [各次切换](path.md) · [共同答对与旧题去向](retention.md)'],
            ['失答和恢复涉及哪类输出','[四项错误分析](errors.md) · [倒水题给定首个符号](jug-prefix.md)'],
            ['固定训练状态只换一步，分数怎么变','[损失与方向导数](transfer.md) · [单步生成](transfer-generation.md) · [新旧题损失图](figures/transfer.pdf)'],
            ['历史响应偏移和净保留是否一致','[相同历史输入](cumulative.md) · [逐项图](figures/cumulative.pdf) · [改变输入来源](input-sources.md)'],
            ['每步与原生 Adam 方向相差多少','[转角上限与实测值](training.md#整步转角的上限与实测值) · [逐阶段位移和学习增益](motion.md)'],
            ['连续两次更新是否互相抵消','[第十项最后 400 步](adjacent.md) · [相邻更新余弦图](figures/adjacent.pdf)'],
            ['训练开销和原生对照是否对齐','[训练核验](training.md) · [同机复跑与历史记录](../README.md#本机原生复跑与历史记录) · [InfLoRA 输入谱](../records/spectra-direct.csv)']
        ],2),
        '## 跨轮方案相对各对照的配对差',paired_table,
        '差值为前者减后者，单位为百分点。区间使用种子 101 按任务分层配对重抽 10,000 次。所有结论只覆盖当前训练预算、顺序、种子与开发题。',
        '## 核验数据',
        table(['更新方式','已核验逐题计分','训练步骤'],[[label(a),f'[计分](../records/{a}.json.gz)',
                f'[逐步日志](../records/logs/{a}.json.gz)'] for a in arms],3),
        '[冻结底座](../records/base.json.gz) · [复算脚本](../report.py) · [原始权重和生成核验](../audit.py)'])
    hashes=[]
    for arm in ('base',*arms):
        for p in [records/(arm+'.json.gz')]+([] if arm=='base' else [records/'logs'/(arm+'.json.gz')]):
            hashes.append(dict(path=str(p.relative_to(records)),sha256=hashlib.sha256(p.read_bytes()).hexdigest()))
    save(out/'checksums.csv',hashes)
    return rows


if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('--records',type=Path,default=HERE/'records')
    cli.add_argument('--out',type=Path,default=HERE/'report')
    selection_options(cli)
    for row in run(**vars(cli.parse_args())):
        print(row)
