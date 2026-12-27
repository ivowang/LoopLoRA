"""Rebuild the CRG tables from compact evidence without model or dataset access."""
import argparse
import csv
import gzip
import hashlib
import json
from math import fsum
from pathlib import Path

import numpy as np

from . import metrics as m
from . import retention

HERE = Path(__file__).resolve().parent
ARMS = ('loop','tied','loop-sep','tied-sep','sample','replay','plain')
METHODS = [f'{s}-{a}' for s in ('stream','fork') for a in ARMS]+['inflora','fisher','serial','mixed']
LABEL = dict(loop="LGR",tied="合并方向",sample="按样本分组",plain="逐任务 LoRA",
             replay="输出回放",serial="顺序 LoRA",mixed="Mixed LoRA",inflora="InfLoRA",
             fisher="Multi-depth Fisher",**{'loop-sep':"按轮方向、逐轮平方",
             'tied-sep':"合并方向、逐轮平方"})
SWITCH = ('新任务','前八项','旧项变化','失答','新答对','已见九项')
STREAM = ('即时 A','终点 P','旧项 F','学习增益','失答','新答对')


def label(method):
    return LABEL[method.removeprefix('fork-').removeprefix('stream-')]


def fmt(v, signed=False):
    if v is None:
        return '—'
    return f"{v:+.2f}" if signed else f"{v:.2f}"


def table(headers, rows, left=1):
    def line(row):
        if len(row)!=len(headers):
            raise ValueError("Table width mismatch")
        return '| ' + ' | '.join(map(str,row))+' |'
    return '\n'.join([line(headers),line(['---']*left+['---:']*(len(headers)-left)),
                      *(line(row) for row in rows)])


def save(path, rows):
    if not rows:
        return
    fields = list(dict.fromkeys(k for r in rows for k in r))
    with path.open('w',newline='') as f:
        w = csv.DictWriter(f,fieldnames=fields,lineterminator='\n')
        w.writeheader()
        w.writerows(rows)


def text(path, paras):
    path.write_text('\n\n'.join(x for x in paras if x).strip()+'\n')


def replace(s, content):
    a,b = '<!-- lgr-results -->','<!-- /lgr-results -->'
    m.require(s.count(a)==s.count(b)==1 and s.index(a)<s.index(b), "Missing paper markers")
    return s.split(a)[0]+a+'\n'+content.strip()+'\n'+b+s.split(b)[1]


def training_cost(method,work):
    done,stages = work['completion'],work['stages'][1:]
    sums = {key:np.array([r[key] for r in stages]).sum(0) for key in ('task','probes','teachers','checks')}
    m.require(done['tokens']==sums['task'][2] and done['examples']==sums['task'][0]
              and done['old_tokens']==sums['probes'][2] and done['old_examples']==sums['probes'][0],
              "Different auxiliary workload")
    sums['extra'] = sums['probes']+sums['checks']+sums['teachers']
    data = dict(method=method,steps=done['steps'],hours=done['elapsed']/3600,peak_GB=done['peak']/1e9,
                cloud_rows=work['swanlab']['records'],cloud_values=work['swanlab']['scalars'])
    for key,vals in sums.items():
        for suffix,v in zip(('rows','input','targets'),vals,strict=True):
            data[f'{key}_{suffix}'] = int(v)
    return data


def diagnostic(method,blocks):
    def avg(key):
        return np.average([r[key] for r in blocks],weights=[r['steps'] for r in blocks],axis=0)
    def total(key):
        return (fsum if isinstance(blocks[0][key],float) else sum)(r[key] for r in blocks)
    def ratio(x,y):
        return x/y if y else None
    grams = avg('cos')
    data = dict(method=method,steps=total('steps'),zero=total('zero'),rank=avg('effective_rank'),
                cos14=grams[0,3],cos12=grams[0,1],cos23=grams[1,2],cos34=grams[2,3],
                motion=avg('motion'),ce=fsum(r["ce"]*r["tokens"] for r in blocks)/total("tokens"))
    if 'risk' in blocks[0]:
        exposures = sum((r['k']-1)*r['steps'] for r in blocks)
        data.update(mean_risk=fsum(fsum(r['risk'])*r['steps'] for r in blocks)/exposures,
                    over=100*sum(sum(r['over_by_task']) for r in blocks)/exposures)
    if 'gain' not in blocks[0]:
        return data
    for metric in ('gain','tied_gain','scaled_gain','improved','solver_fallback','checks','trials',
                   'reduced','cancelled','negative','conflict','raw_gain'):
        data[metric] = total(metric)
    data.update(extra_gain=ratio(100*(data['gain']-data['tied_gain']),data['tied_gain']),
                joint_ratio=ratio(total('joint'),total('separate')),
                raw_ratio=ratio(total('raw_joint'),total('raw_separate')),
                min_slack=min(b['slack_min'] for b in blocks))
    return data


def training_tables(output,archive):
    costs,series,diag,stages,histories = [],[],[],[],[]
    for name,z in archive.items():
        if z['scope']=='control':
            continue
        t = z['training']
        costs.append(training_cost(name,t))
        blocks = t['diagnostics']
        diag.append(diagnostic(name,blocks))
        for key in sorted({b['k'] for b in blocks}):
            stages.append(dict(stage=key,**diagnostic(name,[b for b in blocks if b['k']==key])))
        for r in blocks:
            series.append(dict(method=name,**{k:v for k,v in r.items() if not isinstance(v,list)}))
            for j,risk in enumerate(r.get('risk',[]),1):
                histories.append(dict(method=name,stage=r['k'],g=r['g'],task=j,risk=risk,
                                      above_pct=100*r['over_by_task'][j-1]/r['steps']))
    if not costs:
        return ''
    save(output/'costs.csv',costs)
    save(output/'diagnostics.csv',diag)
    save(output/'stages.csv',stages)
    save(output/'blocks.csv',series)
    save(output/'history.csv',histories)
    work = table(['运行','更新','当前训练题次','教师题次','约束或回放题次','核验题次','额外输入 token',
                  '小时','峰值 GB','已核 SwanLab 标量'],
                 [[r['method'],r['steps'],r['task_rows'],r['teachers_rows'],r['probes_rows'],
                   r['checks_rows'],r['extra_input'],fmt(r['hours']),fmt(r['peak_GB']),r['cloud_values']] for r in costs])
    rates = table(['运行','有效维数','首末轮余弦','零步数','抽中时超额 %','提议冲突 %','局部增量 %','缩步 / 检查',
                   '求解回退','更新前 J/S','求解后 J/S'],
                  [[r['method'],fmt(r['rank']),fmt(r['cos14']),r['zero'],fmt(r.get('over')),
                    fmt(100*r['conflict']/r['steps']) if 'conflict' in r else '—',fmt(r.get('extra_gain')),
                    f"{r['reduced']} / {r['checks']}" if 'checks' in r else '—',r.get('solver_fallback','—'),
                    fmt(r.get('raw_ratio')),fmt(r.get('joint_ratio'))] for r in diag])
    text(output/'training.md',['# 训练成本与约束诊断','[结果入口](README.md) · [训练规则](../README.md)',
        '## 逐次读数和时间',
        'fork 从第八阶段结束处开始，stream 从已完成的第一阶段开始。这里只列新增工作。'
        '题次包含重复读取，额外输入 token 指不含 padding 的整段长度，含提示、答案和 EOS。'
        '核验按实际正步长前向次数计算，零步复用原测量。小时为训练器累计计时，含阶段内保存开销，'
        '不含初始模型和教师准备、共用前缀、推理及上传。峰值按训练器重置峰值统计后的显存分配计。',
        work,'[按读数列出的题次、完整 token 与目标 token](costs.csv)',
        '## 局部搜索和历史误差',
        '有效维数是四轮当前梯度相关矩阵的参与率。抽中时超额按更新前的旧训练题次计，提议冲突按至少有一道题不满足局部约束的更新次数计。'
        '局部增量为同参数、同约束下，最优一阶下降量相对合并方向的增幅，分别加总后相除，计算于有限步回溯之前。'
        '按样本分组也相对于其合并方向。零步按实际权重是否变化判断，可能来自求解结果或检查后的拒绝。',
        rates,
        'J/S 为联合响应二次项之和除以逐轮二次项之和。更新前使用普通 AdamW 提议，求解后使用缩步前的解。'
        '小于 1 对应所测方向上负的交叉项总和。该统计取自优化时的同一批随机投影，不能作为独立的旧题保持率。'
        '训练风险以各旧任务退出时的预测为锚。fork 中有些题在进入第九任务前已经超过额度。',
        '[按运行](diagnostics.csv) · [按阶段](stages.csv) · [每百步的汇总与日志摘要](blocks.csv) · [逐个历史任务的缓存风险](history.csv)'])
    return '[训练量、缓存和求解诊断](training.md)'


def matrices(output,archive,panels,names):
    headers = [f'{i+1:02d}' for i in range(10)]
    legend = table(['编号','评测任务'],zip(headers,names),2)
    full = ['# 每个训练阶段的十任务开发集分数',
            '[结果入口](README.md) · [逐格记录](cells.csv) · [逐任务学习与保留](tasks.md)',
            '行是刚学完的任务，列为同一批评测任务。对角线加粗，未学任务也做生成。所有分数为百分制。'
            'Mixed 仅测终点，切换实验只测第八及第九项结束时的模型。',legend]
    cells = []
    for name,x in panels.items():
        rows = []
        for i,stage in enumerate(x):
            if not np.isfinite(stage).all():
                continue
            line = [names[i] if name!='mixed' else '256k']
            for j,p in enumerate(stage):
                v = fmt(100*p.mean())
                line.append(f'**{v}**' if i==j and name!='mixed' else v)
            rows.append(line)
        full += [f"## {label(name)}　`{name}`",table(['阶段',*headers],rows)]
        for c in archive[name]['cells']:
            cells.append(dict(method=name,k=c['k'],j=c['position'],task=c['task'],pass1=c['score']*100,
                         passed=sum(c['pass']),valid=sum(c['valid']),length=sum(c['length']),
                         generated=sum(c['tokens']),cap=c['cap'],elapsed=c['elapsed'],model=c['model'],
                         projection=c['projection_sha256'],decoder=c['decoder'],prompts=c['prompts'],
                         responses=c['rows_sha256']))
    save(output/'cells.csv',cells)
    text(output/'matrices.md',full)


def switch_tables(output,panels,names):
    methods = ['inflora']+[f'fork-{a}' for a in ARMS]
    detailed = ['# 固定前八项后学习第九项','[结果入口](README.md) · [完整评测行](matrices.md) · [逐题变化汇总](switch-tasks.csv)',
                '1–8 为已学任务，9 为当前任务，10 为未学任务。每题占该项 0.390625 分。'
                '失答从正确转错误，新答对从错误转正确。每项的变化为新答对减失答，再除以 256 乘 100。']
    scores,changes = [],[]
    for name in methods:
        if name not in panels:
            continue
        x = panels[name]
        scores.append(dict(method=name,**m.switch(x)))
        rows = []
        for j,task in enumerate(names):
            a,b = x[7,j],x[8,j]
            rec = dict(method=name,j=j+1,task=task,before=100*a.mean(),after=100*b.mean(),
                       delta=100*(b-a).mean(),**m.flips(a,b))
            changes.append(rec)
            rows.append([task,fmt(rec['before']),fmt(rec['after']),fmt(rec['delta'],True),rec['lost'],rec['won']])
        detailed += [f'## {label(name)}',
                     table(['评测任务','入口','出口','变化','失答','新答对'],rows)]
    save(output/'switch.csv',scores)
    save(output/'switch-tasks.csv',changes)
    text(output/'switch.md',detailed)
    return table(['第九项训练',*SWITCH],[[label(r['method']),fmt(r['new']),fmt(r['old']),
                  fmt(r['old_delta'],True),r['lost'],r['won'],fmt(r['seen'])] for r in scores])


def stage_effects(name,x,names,blocks):
    """Attribute P-A to old-task score changes at each adjacent transition."""
    summary = m.stream(x)
    m.require(not name.startswith('stream-') or {b['k'] for b in blocks}==set(range(2,11)),
              'Missing training stages')
    rows = []
    for i in range(1,10):
        before,after = x[i-1,:i],x[i,:i]
        flips = m.flips(before,after)
        net = flips['won']-flips['lost']
        row = dict(method=name,stage=i+1,task=names[i],U=100*x[i-1,i].mean(),A=100*x[i,i].mean(),
                   gain=100*(x[i,i]-x[i-1,i]).mean(),old_at_entry=int(before.sum()),
                   **flips,old_delta=100*net/before.size,to_P=100*net/x[-1].size)
        stage = [b for b in blocks if b['k']==i+1]
        for field in ('checks','reduced','cancelled','zero'):
            row[field] = sum(b[field] for b in stage) if stage and field in stage[0] else None
        rows.append(row)
    difference = fsum(r['to_P'] for r in rows)
    m.require(abs(difference-(summary['P']-summary['A']))<1.e-10
              and abs(difference+.9*summary['F'])<1.e-10,'Inconsistent old-task changes')
    return rows


def full_tables(output,panels,names,archive):
    score,details,per_pair,changes = [],[],[],[]
    effects,by_stage = [],[]
    for name,x in panels.items():
        if name.startswith('fork-'):
            continue
        if name=='mixed':
            score.append(dict(method=name,P=100*float(x[-1].mean())))
            for j,task in enumerate(names):
                details.append(dict(method=name,j=j+1,task=task,P=100*x[9,j].mean()))
            continue
        score.append(dict(method=name,**m.stream(x)))
        shifts = stage_effects(name,x,names,archive[name]['training'].get('diagnostics',[]))
        effects.extend(shifts)
        by_stage += [f'### {label(name)}', table(
            ['新任务','即时 A','A − U','旧题原对','失答','新答对','旧项均分变化','对 P − A 的贡献','取消 / 核验'],
            [[r['task'],fmt(r['A']),fmt(r['gain'],True),r['old_at_entry'],r['lost'],r['won'],
              fmt(r['old_delta'],True),fmt(r['to_P'],True),
              f"{r['cancelled']} / {r['checks']}" if r['checks'] else '—'] for r in shifts])]
        rows = []
        for j,task in enumerate(names):
            a,p = x[j,j],x[9,j]
            rec = dict(method=name,j=j+1,task=task,A=100*a.mean(),P=100*p.mean())
            if j>0:
                rec.update(U=100*x[j-1,j].mean(),gain=100*(a-x[j-1,j]).mean())
            if j<9:
                rec.update(F=100*(a-p).mean(),**m.flips(a,p))
            for k in range(j+1,10):
                before,after=x[k-1,j],x[k,j]
                changes.append(dict(method=name,stage=k+1,current=names[k],task=task,j=j+1,
                                    delta=100*(after-before).mean(),**m.flips(before,after)))
            details.append(rec)
            rows.append([task,fmt(rec.get('U')),fmt(rec['A']),fmt(rec.get('gain'),True),fmt(rec['P']),
                         fmt(rec.get('F'),True),rec.get('lost','—'),rec.get('won','—')])
        per_pair += [f'## {label(name)}',table(['任务','进入 U','即时 A','A − U','终点 P','A − P','失答','新答对'],rows)]
    save(output/'stream.csv',score)
    save(output/'tasks.csv',details)
    save(output/'transitions.csv',changes)
    save(output/'stage-effects.csv',effects)
    text(output/'tasks.md',['# 逐任务即时学习与遗忘','[结果入口](README.md) · [每项明细](tasks.csv) · [每次切换的逐项变化](transitions.csv) · [按新任务分解](#学习各项任务时的旧题变化)',
        '在同一道开发题上比较刚学完和终点的对错。首任务未测进入前分数，末任务没有后续更新。'
        '失答和新答对均按题计，分数和差值为百分制。',*per_pair,
        '## 学习各项任务时的旧题变化',
        '[按阶段合计](stage-effects.csv) · [核验与实际更新](training.md)',
        '每行比较学习该任务前后在此前所有任务上的生成结果。旧题原对是该步切换前在旧任务上答对的题数。'
        '在第 $k$ 项，旧项均分变化为新答对减失答，再除以 $(k-1)×256$，乘 100。'
        '将分母固定为十项共 2,560 题，得到该次变化对终点与即时分差的贡献。'
        '同题失答后又恢复会在不同阶段抵消。九行贡献之和等于 $P-A=-0.9F$，表内数字经四舍五入。',
        '取消指核验后步长缩为零。分母仅为实测核验次数，每项训练共 1,600 步。'
        '未启用核验的组用横线表示。任务难度、旧项数和训练状态会随阶段变化，表内为同一轨迹的观测。',*by_stage])
    table_rows = []
    for r in score:
        table_rows.append([label(r['method']),fmt(r.get('A')),fmt(r['P']),fmt(r.get('F'),True),
                           fmt(r.get('gain'),True),r.get('lost','—'),r.get('won','—')])
    return table(['完整训练流',*STREAM],table_rows)


def pair_tables(output,panels,names):
    paired,taskwise = [],[]
    content = ['# 固定任务与模型的逐题配对差','[结果入口](README.md) · [区间明细](contrasts.csv) · [逐任务分解](paired-tasks.csv)',
        '各项内将 256 道题有放回地抽取 256 次，方法间及训练阶段间对齐同一题，任务等权。'
        '重复 10,000 轮，取分差的第 2.5 与 97.5 百分位。抽样种子 101。区间只描述当前开发集题目抽样的变动，'
        '任务、训练种子、顺序和训练后的模型均固定。未对多项比较作校正。',
        '差值均为前者减后者。interaction 为 (loop − tied) − (loop-sep − tied-sep)。F 越大表示旧项净遗忘越多。'
        '逐任务文件中 lost / won 为同一批题从参照组到 LGR 的变化，A 和 P 分别计数。']
    for scope in ('fork','stream'):
        scores = m.effects(panels,scope)
        if not scores:
            continue
        keys = ['new','old','seen'] if scope=='fork' else ['A','P','F','gain']
        labels = ['新项','前八项','已见九项'] if scope=='fork' else ['即时','终点','遗忘','增益']
        rows = []
        for pair,eff in scores.items():
            line = [pair]
            for k,v in eff.items():
                paired.append(dict(scope=scope,pair=pair,metric=k,delta=v[0],lo=v[1],hi=v[2]))
            for k in keys:
                if k in eff:
                    delta,lo,hi=eff[k]
                    line.append(f'{delta:+.2f} [{lo:+.2f}, {hi:+.2f}]')
                else:
                    line.append('—')
            rows.append(line)
            if not pair.startswith('loop - '):
                continue
            alt=pair.split(' - ')[1]
            base=panels[alt] if alt in panels else panels[scope+'-'+alt]
            x=panels[scope+'-loop']
            for j,task in enumerate(names):
                entries=[('switch',8)] if scope=='fork' else ([('P',9)] if alt=='mixed' else [('A',j),('P',9)])
                for kind,k in entries:
                    p,q=x[k,j],base[k,j]
                    taskwise.append(dict(scope=scope,versus=alt,j=j+1,task=task,metric=kind,
                                         delta=100*(p-q).mean(),**m.flips(q,p)))
        content += ['## 第八至九项' if scope=='fork' else '## 完整十任务',
                    table(['分差',*labels],rows)]
    if not paired:
        return ''
    save(output/'contrasts.csv',paired)
    save(output/'paired-tasks.csv',taskwise)
    text(output/'paired.md',content)
    return '[配对差和区间](paired.md)'


def run(records=HERE/'records',n=256000,output=HERE/'report',paper=None):
    archive = {}
    evidence = []
    for name in METHODS:
        path = records/str(n)/(name+'.json.gz')
        if not path.exists():
            continue
        data = json.loads(gzip.decompress(path.read_bytes()))
        m.require(data['n']==n and data['method']==name,"Record name mismatch")
        archive[name] = data
        evidence.append(dict(method=name,sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                             schedule=data['schedule'],paired_order=data['paired_order'],
                             cells=len(data['cells']),source=data['training'].get('source') or
                             data['training']['configuration']['source']))
    panels = m.validate(list(archive.values()))
    m.require('inflora' in panels and 'mixed' in panels, "Require both local reference evaluations")
    output.mkdir(parents=True,exist_ok=True)
    names = archive['inflora']['tasks']
    save(output/'records.csv',evidence)
    matrices(output,archive,panels,names)
    switches = switch_tables(output,panels,names)
    streams = full_tables(output,panels,names,archive)
    links = ['[全部阶段矩阵](matrices.md)','[逐次切换](switch.md)','[逐项习得与遗忘](tasks.md)',
             retention.render(output,archive,panels,records/str(n)),pair_tables(output,panels,names),
             training_tables(output,archive)]
    for name,path in (('Adam 等步长几何','geometry.md'),
                      ('旧题再抽样','revisit.md'),('同一状态的单步复算','finite.md'),
                      ('各项历史约束的作用','constraints.md'),
                      ('完整重放第九项','trajectory.md'),
                      ('旧题保护与生成决策','protection.md'),
                      ('缓存之外的旧题','coverage.md'),
                      ('实验图','figures/README.md')):
        if (output/path).is_file():
            links.append(f'[{name}]({path})')
    direct = ' · '.join(v for v in links if v)
    x=panels['inflora']
    start = (f"共同起点为 InfLoRA 学完第八项的权重，前八项平均 {100*x[7,:8].mean():.2f}，"
             f"第九项 {100*x[7,8].mean():.2f}。失答和新答对均在原八项的 2,048 道题上从入口计至出口。"
             "已见九项按前九项等权计算，包含第九项。")
    second = ("即时和终点均分含十项，学习增益为第 2 至 10 项的平均 $A_i-U_i$，"
              "旧项 F 为第 1 至 9 项的平均 $A_i-P_i$。失答和新答对比较前九项各自刚学完和全部学完时的同一道题。")
    notes = ["LGR 等组每项添加一对秩 8 因子。部署时合并所有阶段的增量。"
             "InfLoRA 各项冻结输入因子，学习率 0.0005。LGR 等组学习率 0.0003。"]
    if 'serial' in panels:
        same = archive['serial']['training']['same_first_factors']
        notes.append("顺序 LoRA 只更新一对秩 8 因子，沿用另一台机器上的连续优化器轨迹。两机的训练批次一致，"
                     f"首任务结束后的因子摘要{'相同' if same else '不同'}。")
    if 'fisher' in panels:
        notes.append("Multi-depth Fisher 按第 2、3、4 轮读出标定。")
    text(output/'README.md',[f"# Ouro × CRG　{n//1000}k 跨轮梯度重组",
        direct,'[训练规则和复现](../README.md) · [评测记录摘要](records.csv) · [每一格的答对题数与权重摘要](cells.csv)',
        '同机 vLLM 贪心生成。训练和配对重抽样使用种子 101。各项使用固定的 256 道开发题，'
        '[数据生成种子为 20261212](../../crg-algorithmic-seed11/data-manifest.json)。只列已复核的完整结果，'
        '历史权重重新生成，同起点干预和独立顺序训练分表列出。'
        'Mixed 每批包含十项。它与顺序流在每项内的样本顺序、样本出现次数、监督 token 总量和批宽分布相同。'
        '记录摘要的 schedule 是各自的完整预算批次顺序，paired_order 是对应的顺序流。', '## 同一第八任务前缀',start,switches,
        '## 从首任务开始的完整轨迹',second,streams,' '.join(notes)])
    if paper:
        relative = direct.replace('](','](experiments/lgr/report/')
        body = ['**第八至第九项的配对生成。** '+start,switches,'**十项任务的完整训练。** '+second,
                streams,' '.join(notes),relative]
        paper.write_text(replace(paper.read_text(),'\n\n'.join(body)))


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument('--records',type=Path,default=HERE/'records')
    cli.add_argument('--n',type=int,default=256000)
    cli.add_argument('--output',type=Path,default=HERE/'report')
    cli.add_argument('--paper',type=Path)
    run(**vars(cli.parse_args()))
