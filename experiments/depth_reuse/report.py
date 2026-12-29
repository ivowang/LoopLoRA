"""Build the paper-facing score tables exclusively from verified, complete records."""
import argparse
import csv
from io import StringIO
from math import fsum
from statistics import fmean

from . import alignment_report, analysis as a, audit, depth_report, ledger as l, lengths, overlap, scores as s, stop_report, throughput
from .forecast_report import REPORT as FORECAST
from experiments.long_training_retention.catalog import require

OUT = FORECAST.parent
TITLE = {'crg':'CRG · 原生训练','trace':'TRACE · 去补齐训练','trace-native':'TRACE · 原生补齐复核'}
METRIC = dict(A='即时 A',P='终点 P',gap='净降 A−P',F='旧项净降 F',learn='学习增量',loss='下降量',gain='回升量')
SAME_HOST = l.ARMS|{'penalty'}


def num(v,sign=False):
    if v is None:
        return '—'
    v = 0. if abs(v)<.005 else v
    return f'{v:+.2f}' if sign else f'{v:.2f}'


def table(head,rows):
    def render(row):
        require(len(row)==len(head),'Wrong table width')
        return '| '+' | '.join(str(h) for h in row)+' |'
    return '\n'.join([render(head),render(['---']+['---:']*(len(head)-1)),*[render(r) for r in rows]])


def to_csv(rows):
    buf = StringIO()
    writer = csv.DictWriter(buf,fieldnames=list(rows[0]),lineterminator='\n')
    writer.writeheader()
    writer.writerows(rows)
    return buf.getvalue()


def combine(*sections):
    return '\n\n'.join(v for v in sections if v)+'\n'


def collect(root=l.ROOT,strict=False):
    data = {}
    for key in l.GROUPS:
        arms = {}
        if key!='trace-native':
            for probe in ('forecast','locality'):
                if strict or (root/key/'tracking'/f'{probe}.json').is_file():
                    audit.forecast_tracking(key,probe,root=root)
        for arm in s.allowed(key):
            receipt = root/key/'tracking'/f'{arm}.json'
            if not receipt.exists():
                require(not strict or arm in s.EXTRA,f'Missing {key}/{arm}')
                continue
            d = audit.verify(key,arm,root=root)
            if (root/key/'tracking'/f'alignment-{arm}.json').is_file():
                d.update(alignment=alignment_report.tracked(key,arm,root=root))
            if arm=='current-off' and (root/key/'tracking/depth-effects.json').is_file():
                d.update(depth_effects=depth_report.tracked(key,root))
                if key=='crg':
                    d.update(patterns=depth_report.crg_patterns(l.load(root/key/'depth-effects.json.gz')['subsets']))
            if arm not in s.intervention.MODES:
                d.update(metrics=a.analyze(d['cells']))
            arms[arm] = d
        if key=='trace':
            for method,probe in stop_report.PAIRS.items():
                if method!='ours' and (root/key/'tracking'/f'{probe}.json').exists():
                    require(method in arms,'Missing unswitched parent')
                    arms[method]['current_off'] = stop_report.tracked(probe,root)
            if 'current-off' in arms and all('current_off' in arms.get(m,{}) for m in ('last-call','orthogonal')):
                arms['current-off']['switches'] = stop_report.combine(arms)
        if arms:
            audit.cohorts(key,arms)
            data[key]=arms
    return data


def check_additions(checked):
    """Check the extra trajectory and all angle measurements separately from the fixed panel."""
    for key,m in (('crg','ours'),('trace','ours'),('crg','projected')):
        require('alignment' in checked.get(key,{}).get(m,{}),f'Missing measurement {key}/{m}')


def check_masks(checked):
    for key in depth_report.CASES:
        require('depth_effects' in checked.get(key,{}).get('current-off',{}),
                f'Missing depth effects on {key}')


def check_orthogonal(checked):
    for key in ('crg','trace'):
        require('orthogonal' in checked.get(key,{}),f'Missing unused-complement experiment on {key}')


def check_last_call(checked):
    for key in ('crg','trace'):
        require('last-call' in checked.get(key,{}),f'Missing last call experiment on {key}')


def check_restarts(checked):
    for arm in ('orthogonal','last-call'):
        rows = checked.get('trace',{}).get(arm,{}).get('repeat',[])
        require([(r['arm'],r['stage'],r['cells']) for r in rows]==[(arm,k,8) for k in (7,8)],
                f'Missing TRACE split verification for {arm}')


def check_switches(checked):
    data = checked.get('trace',{}).get('current-off',{}).get('switches',{})
    require(set(data)==set(stop_report.PAIRS) and all(len(x['cells'])==64 for x in data.values()),
            'Incomplete TRACE switch panels')


def totals(arms,order):
    rows = []
    for arm in order:
        if arm in arms and arm not in s.intervention.MODES:
            x = arms[arm]['metrics']
            rows.append([s.NAMES[arm],*[num(x[k]) for k in METRIC]])
    return table(['方法',*METRIC.values()],rows) if rows else ''


def contrasts(key,arms,draws=a.DRAWS):
    if 'ours' not in arms:
        return {}
    return {ref:a.compare(arms['ours']['cells'],item['cells'],
                          draws if ref in SAME_HOST and key!='trace-native' else 0)
            for ref,item in arms.items() if ref not in ('ours','mixed',*s.intervention.MODES)}


def name(key):
    return TITLE[key].split(' · ')[0]


def main_page(checked,out):
    rows = []
    sections = []
    for key,(tag,_) in l.GROUPS.items():
        arms = checked.get(key,{})
        expected = s.MAIN if key!='trace-native' else s.EXPECTED[key]
        count = sum(arm in arms for arm in expected)
        route = f'[{TITLE[key]}]({key}/README.md)' if arms else TITLE[key]
        n = sum(arms[x]['count'] for x in expected if x in arms)
        rows.append([route,f'{count}/{len(expected)}',f'{n:,}',len(l.TASKS[tag]),f'{l.STEPS[tag]:,}',
                     f'{l.TARGETS[tag]:,}'])
        if not arms:
            continue
        sections += [f'## {TITLE[key]}',
                     f'[全部阶段矩阵]({key}/matrices.md) · [各任务分数与得失]({key}/tasks.md) · '
                     f'[逐项变化]({key}/path.md) · [比较与区间]({key}/paired.md) · [成本与校验]({key}/training.md)',
                     totals(arms,expected)]
        if key=='crg' and set(arms)&set(s.SUPPLEMENT):
            sections += ['**CRG 补充参照**　历史 InfLoRA 来自另一台训练机器。历史响应正则为既有同机实验，'
                         '在每次任务切换时额外读取当期 1,600 条训练记录。二者在同一台机器上复评。',
                         totals(arms,s.SUPPLEMENT)]
            if context(arms):
                sections += ['[逐任务核对两条 InfLoRA 的终点差距](crg/reference.md)']
            if (out/key/'errors.md').exists():
                sections += ['[两个二值输入任务的逐阶段错误类型](crg/errors.md)']
        if 'projected' in arms:
            sections += ['**CRG 补充训练**　[逐步约束各投影各轮的历史响应](crg/projected.md)。'
                         '方案在看到两个基准的逐轮复用开发结果后制定。', totals(arms,('projected',))]
        if 'orthogonal' in arms:
            sections += [f'**{name(key)} 补充训练**　[额外方向只使用未占用的补空间]({key}/orthogonal.md)。'
                         '方案在看到原方法开发结果后制定。', totals(arms,('orthogonal',))]
        if 'last-call' in arms:
            sections += [f'**{name(key)} 补充训练**　[只在最后一轮加入新增两维]({key}/last-call.md)。'
                         '方案在看到 CRG 逐轮开关结果后制定。', totals(arms,('last-call',))]
        if key!='trace-native' and {'ours','inflora'}<=arms.keys():
            sections += [f'[共同得分、各自领先部分与后续新增得分]({key}/overlap.md)']
        if key=='trace' and {'ours','inflora'}<=arms.keys():
            sections += ['[MeetingBank 逐阶段与八任务长度分组](trace/lengths.md)']
            if 'switches' in arms.get('current-off',{}):
                sections += ['[同一检查点上关闭当期新增两维的影响](trace/switches.md)']
        if 'mixed' in arms and any(m in arms for m in s.EXPECTED[key] if m!='mixed'):
            sections += [f'[相对混合训练的分差及各任务净下降占比]({key}/mixed-gaps.md)']
        if key!='trace-native' and {'ours','pooled','tied'}<=arms.keys():
            sections += [f'[从同一初始模型跟踪 forecast、训练 CE 和后续生成]({key}/first-switch.md)']
        if any('alignment' in d for d in arms.values()):
            sections += [f'[对比任务入口方向和实际提交增量]({key}/alignment.md)']
        if 'depth_effects' in arms.get('current-off',{}):
            sections += [f'[旧项最大单次降幅发生时的 16 种轮次开关]({key}/depth-effects.md)']
        if set(arms)&set(s.intervention.MODES):
            sections += [f'[关闭当期额外分支与历史响应缩放]({key}/interventions.md)']
        if (out/key/'figures/README.md').exists():
            sections += [f'[论文图与原始数据]({key}/figures/README.md)']
    comparison = ''
    if all((out/f'comparison.{ext}').is_file() for ext in ('png','pdf','csv')):
        comparison = combine(
            '## 两个基准的终点差来自哪一项',
            '每行给出即时 A 和终点 P。颜色标出与本组同机 InfLoRA 8 的分差。'
            '保留贡献取 InfLoRA 8 的净降减当前方法的净降，两项相加为终点差。'
            '混合训练仅比较终点。星号为事后补充训练，† 为异机训练。'
            '[矢量图](comparison.pdf) · [未舍入数值](comparison.csv) · [各组指标](summary.csv)',
            '![CRG 和 TRACE 的即时学习、保留贡献与终点分差](comparison.png)').rstrip()
    return combine('# 逐轮复用历史子空间 · Ouro 256k',
                   '[论文 §4.21](../../../paper.md#421-逐轮复用历史子空间) · '
                   '[方法](../../../docs/studies/depth-reuse/method.md) · [实验与复算](../README.md) · '
                   '[一阶预测与实测 CE](forecast/README.md) · '+
                   ('[小步长与预测误差分解](forecast/locality/README.md) · '
                    if (out/'forecast/locality/README.md').is_file() else '')+
                   '[训练与评测吞吐](throughput.md) · [脱敏记录](../records/)',
                   '每个方法只在全部阶段完成、逐题重算通过、远程指标核对后列入。分母为各组预先指定的配置数。'
                   '补充参照和解码干预另列。混合训练只计终点。每个配置均为 256,000 题次，种子 101，'
                   '四轮计算，末轮监督，同一原生 vLLM 贪心解码和开发集。',
                   comparison,
                   table(['基准及训练方式','完整配置','已核对题次','任务','每条轨迹更新数','每条轨迹监督 token'],rows),
                   '分数均为百分制，各任务等权。A 为对角线均值，P 为末行均值。净降 A−P 包含最后一项的零变化，'
                   '旧项净降 F 仅取前 T−1 项。学习增量取第 2 到第 T 项刚学完减去学习前的均值。'
                   '下降量和回升量分别对逐题下降和增加取正部，再按任务等权平均，两者之差等于 A−P。',
                   'CRG 的 LoRA、InfLoRA 使用此前同机重跑的完整记录。CRG 的 Multi-depth Fisher 与 mixed '
                   '使用异机训练、本机同协议解码的既有记录。TRACE 的这两项从对应计算路径的历史权重在本机重评。'
                   '各表注明来源，训练计算路径之间没有替换分数。',*sections)


def matrices(key,arms):
    tag,_ = l.GROUPS[key]
    names = l.TASKS[tag]
    head = ['阶段与训练项',*[f'{j:02}' for j in range(1,len(names)+1)],'已见均分']
    captions = [' · '.join(f'{i:02} {task}' for i,task in enumerate(names,1))]
    notes = ('每项 256 道开发题。得分为严格 pass@1 乘 100。' if key=='crg' else
             'C-STANCE、FOMC、NumGLUE 按精确匹配，ScienceQA 按准确率，MeetingBank 按 ROUGE-L，'
             'Py150 按编辑相似度，20Minuten 按 SARI。原始评分不额外去首尾空白。')
    sections = [f'# {TITLE[key]} · 阶段 × 评测任务','[本组汇总](README.md) · [逐单元格 CSV](cells.csv)',
                '列按任务顺序编号。粗体为刚学完该项。右上三角记录尚未训练的任务，已见均分只计当前和过去任务。'
                '同一行的各任务使用同一份权重。'+notes,*captions]
    n = len(names)
    for arm,row in arms.items():
        cells = row['cells']
        rows = []
        for i in range(0,len(cells),n):
            group = cells[i:i+n]
            k = group[0]['k']
            label = '混合终点' if arm=='mixed' else f'{k:02} · {names[k-1]}'
            values = [num(r['score']*100) for r in group]
            if arm not in ('mixed','current-off'):
                values[k-1]='**'+values[k-1]+'**'
            rows.append([label,*values,num(fmean(r['score']*100 for r in group[:k]))])
        extra = '（冻结检查点干预）' if arm in s.intervention.MODES else ''
        if arm in s.SUPPLEMENT and key=='crg':
            extra='（补充参照）'
        if arm in s.EXTRA:
            extra='（事后补充训练）'
        sections += [f'## {s.NAMES[arm]}{extra}',table(head,rows)]
    return combine(*sections)


def task_page(key,arms):
    parts = [f'# {TITLE[key]} · 每项任务的即时学习与保留',
             '[本组汇总](README.md) · [分项 CSV](tasks.csv) · [完整矩阵](matrices.md)',
             '进入前为前一阶段在该任务上的分数。学习增量为 A 减进入前。下降与回升按题计算正部，'
             '取该任务全体题目的均值。分数相同的题贡献零。首任务没有进入前观测。']
    cols = ['任务','题数','进入前','学习增量','即时 A','终点 P','A−P','下降','回升','终点截断率']
    keys = ('before','learn','A','P','gap','loss','gain','cap')
    for arm,item in arms.items():
        if arm in s.intervention.MODES:
            continue
        t = item['metrics']['tasks']
        rows = [[r['task'],r['rows'],*[num(r[k]) for k in keys]] for r in t]
        parts += [f'## {s.NAMES[arm]}',table(cols,rows)]
        if key=='crg' and arm!='mixed':
            parts += [table(['任务','对变错','错变对','不变','终点格式有效率'],
                            [[v['task'],v['down'],v['up'],v['same'],num(v['valid'])] for v in t])]
        if key!='crg':
            parts += [table(['任务','终点原始','去空白诊断','分数下降题','分数上升题','不变题'],
                            [[v['task'],num(v['P']),num(v['trimmed']),v.get('down','—'),
                              v.get('up','—'),v.get('same','—')] for v in t])]
    return combine(*parts)


def path_page(key,arms):
    parts = [f'# {TITLE[key]} · 学习每个新任务后发生的变化',
             '[本组汇总](README.md) · [每次切换对旧任务的变化](transitions.csv)',
             '旧项变化为本阶段减上阶段，只计此前已学任务，正值为净提升。最小变化列保留符号。'
             '该阶段的新任务学习增量和旧项变化分别描述不同的任务集合。']
    for arm,item in arms.items():
        if arm in ('mixed',*s.intervention.MODES):
            continue
        rows = []
        for x in item['metrics']['paths']:
            losses = x['old_shifts']
            low = min(losses) if losses else None
            worst = item['metrics']['tasks'][losses.index(low)]['task'] if losses else '—'
            rows.append([x['stage'],x['task'],num(x['new']),num(x['learn'],True),num(x['old_change'],True),
                         worst,num(low,True),num(x['seen'])])
        parts += [f'## {s.NAMES[arm]}',table(['阶段','训练项','刚学完','学习增量','旧项变化','变化最小的旧项',
                                            '最小变化','已见均分'],rows)]
    return combine(*parts)


def point(d,k):
    text = num(d[k],True)
    if k in d['ci']:
        lo,hi = d['ci'][k]
        text += f' [{num(lo,True)}, {num(hi,True)}]'
    return text


def without_binary(arms):
    """Remove the largest source of spread between the two static reference runs."""
    result = {}
    for arm in s.EXPECTED['crg']+s.EXTRA:
        if arm not in arms:
            continue
        tasks = arms[arm]['metrics']['tasks']
        target = [v for v in tasks if v['task']=='binary_alternation']
        rest = [v for v in tasks if v['task']!='binary_alternation']
        require(len(target)==1 and len(rest)==9 and all(v['rows']==256 for v in tasks),
                'Unexpected CRG task set')
        count = round(fsum(v['P']*2.56 for v in rest))
        binary = round(target[0]['P']*2.56)
        result[arm] = dict(all_correct=count+binary,binary=binary,remaining=count,
                           A=None if arm=='mixed' else fmean(v['A'] for v in rest),P=fmean(v['P'] for v in rest))
    return result


def context(arms):
    if not {'historical','inflora'}<=arms.keys():
        return ''
    methods = ('inflora','historical')
    results = {k:arms[k]['metrics']['tasks'] for k in methods}
    vals = []
    total = [0]*6
    for local,remote in zip(results['inflora'],results['historical'],strict=True):
        require(local['rows']==remote['rows']==256 and local['task']==remote['task'], 'Wrong CRG panel')
        v = [round(t[m]*2.56) for m in ('A','P') for t in (local,remote)]
        delta = [v[0],v[1],v[1]-v[0],v[2],v[3],v[3]-v[2]]
        total = [x+y for x,y in zip(total,delta,strict=True)]
        vals.append([local['task'],*delta])
    best = max(vals,key=lambda x:x[-1])
    reduced = (total[-1]-best[-1])*100/((len(vals)-1)*256)
    local = total[-3]
    required = max(total[-2],local)+52
    reduced_scores = without_binary(arms)
    require(best[0]=='binary_alternation', 'Unexpected static reference contrast')
    return combine('# CRG · 两条静态 InfLoRA 8 轨迹的差距',
                   '[本组汇总](README.md) · [分项得失](tasks.md) · [阶段矩阵](matrices.md)',
                   '两个版本均使用种子 101、相同的 256k 样本顺序、同一开发集和本机四轮贪心解码。'
                   '本机重跑与历史权重的训练环境不同。这里计算两份既有答卷的描述性差值，不归因给某一种硬件或方法。',
                   '每项 256 题。下表单位为严格答对题数，差值均为历史轨迹减本机重跑。',
                   table(['任务','本机即时','历史即时','即时差','本机终点','历史终点','终点差'],
                         [*vals,['合计',*total]]),
                   f"终点相差 {total[-1]} 题，最大单项为 `{best[0]}` 的 {best[-1]} 题。"
                   f"在不改变任何训练轨迹的条件下，从两份答卷中都去掉这一项，剩余九项等权的终点分差为 {reduced:.2f} 个百分点。",
                   f"按 2,560 题计，提高 2 个百分点至少需要净多答对 52 题。"
                   f"比这两条记录中较高的一条提高至少 2 个百分点需答对 {required} 题，"
                   f"比本机静态 InfLoRA 的 {local} 题多 {required-local} 题。该换算只针对这里的两条参照。",
                   '## 对全部方法去掉相同的一项',
                   '依据两条静态 InfLoRA 参照的差距，统一去掉 binary_alternation 的评测列。保留全部训练阶段。'
                   '前三列为终点答对题数，后两列只对剩余九项计算百分数。该表为敏感性分析，主指标仍包含十项。',
                   table(['方法','全部 / 2,560','单项 / 256','余下 / 2,304','九项即时 A','九项终点 P'],
                         [[s.NAMES[m],x['all_correct'],x['binary'],x['remaining'],num(x['A']),num(x['P'])]
                          for m,x in reduced_scores.items()]))


def paired_page(key,arms):
    pairs = contrasts(key,arms)
    intro = [f'# {TITLE[key]} · 逐轮复用减对照方法',
             '[本组汇总](README.md) · [各任务数值](tasks.md)',
             '保留贡献等于对照的 A−P 减逐轮复用的 A−P。终点差 = 即时差 + 保留贡献。'
             '区间按任务分层，在任务内重抽同一组提示簇，簇中题目一起抽取，以重抽后的题数加权。'
             '任务等权，重复 10,000 次，列 2.5% 和 97.5% 分位点。同机训练的配对区间只反映开发题抽样，'
             '未纳入训练种子、顺序和多重比较修正。不同训练机器仅列观测差值。']
    if not pairs:
        return combine(*intro,'两条完整的同题轨迹通过核验后再计算差值。')
    cols = ('A','retention','P','learn')
    intro += [table(['对照','即时差','保留贡献','终点差','学习增量差'],
                   [[s.NAMES[arm],*[point(v,k) for k in cols]] for arm,v in pairs.items()]),
              '下表每次从已训练好的评测结果中删除一项，按剩余任务等权重新计算终点差。所有训练过程固定。'
              '胜、平、负按单项终点分差计数。',
              table(['对照','胜 / 平 / 负','最大分差任务','去掉该项后','最大留一差值'],
                    [[s.NAMES[arm],f"{v['wins']} / {len(v['tasks'])-v['wins']-v['losses']} / {v['losses']}",
                      v['largest'],num(v['without_best'],True),num(v['without_worst'],True)]
                     for arm,v in pairs.items()])]
    for arm,v in pairs.items():
        intro += [f'## 相对 {s.NAMES[arm]}',
                  table(['评测任务','即时差','保留贡献','终点差','学习增量差'],
                        [[d['task'],*[num(d[k],True) for k in cols]] for d in v['tasks']])]
    return combine(*intro)


def factor_mib(arm,stages):
    """FP32 adapter payload only, prior tasks of plain LoRA are overwritten."""
    if arm=='lora':
        count = stages[-1]['opened']['parameters']
    else:
        count = sum(t['opened']['parameters']*(5 if 'branch' in t['opened'] else 2) for t in stages)
    return count*4/2**20


def native_cost(arm):
    require(arm in ('lora','inflora','penalty'),'No matching native CRG training log')
    name,signature = s.FROZEN[arm]
    file = l.REPO/'experiments'/f'{name}.json.gz'
    require(l.sha(file)==signature,'Changed native baseline')
    tr = s.blob(file)['training']
    c,stages,manifest = tr['complete'],tr['stages'],tr['manifest']
    require(c['signature']==l.digest(manifest) and len(stages)==10 and c['tokens']==l.TARGETS['ouro-crg']
            and c['examples']==256000 and c['g']==16000 and tr['swanlab']['state']=='FINISHED'
            and tr['swanlab']['scalars']==tr['scalars'],'Invalid matching native log')
    return dict(dt=c['elapsed'],peak=c['peak'],mib=factor_mib(arm,stages),steps=c['g'],
                parameters=max(t['opened']['parameters'] for t in stages),logs=tr['scalars'],
                extra=manifest['history_rows']*(len(stages)-1))


def calibration_cost(key,tape):
    tag=l.GROUPS[key][0]
    lengths=l.read(l.REPO/'experiments/mixed-lora-seed11/logs/lengths'/f'{tag}.json')
    tokens=0
    for k,(pool,stage) in enumerate(zip(lengths,tape['stages'],strict=True),1):
        if k==1:
            continue
        idx=list(range(len(pool)))
        l.Random(101*1009+k).shuffle(idx)
        idx=idx[:128]
        require(l.digest(idx)==stage['calibration'] and stage['opened']['gradient_rows']==len(idx)==128,
                'Changed extra calibration sample')
        tokens += sum(pool[j][1] for j in idx)
    return dict(history=fsum(t['history_seconds'] for t in tape['boundaries']),
                gradient=fsum(t['opened']['gradient_seconds'] for t in tape['stages'][1:]),
                rows=128*(len(lengths)-1),tokens=tokens)


def training_page(key,arms):
    checked = audit.cohorts(key,arms)
    parts = [f'# {TITLE[key]} · 训练、生成与审计',
             '[本组汇总](README.md) · [记录目录](../../records/) · [训练分段](training.csv)',
             '训练时间取检查点记录的累计墙钟，含开启与提交阶段的标定、不含排队和独立的评测进程。'
             '峰值为 PyTorch 最大已分配显存。生成时间为逐单元格解码耗时之和。'
             '日志列为核验过的 SwanLab 标量数。同机旧记录取原训练归档中的计时，各次运行的调度与系统负载可能不同。'
             '因子大小为末阶段实际保存的 FP32 适配器元素数乘以四字节，不含优化器、历史统计和基础模型。']
    cost = []
    for arm,d in arms.items():
        if 'tape' in d:
            stages = d['tape']['stages']
            m = max(t['opened']['parameters'] for t in stages)
            extra = 128*(len(stages)-1) if arm in l.BRANCH else 0
            dt = f"{d['elapsed']/3600:.3f}"
            mem = f"{d['peak']/2**30:.2f}"
            fields = [f'{m:,}',d['steps'],d['micro'],extra,extra,dt,mem,num(factor_mib(arm,stages)),d['synced']]
        elif key=='crg' and arm in ('lora','inflora','penalty'):
            x = native_cost(arm)
            fields = [f"{x['parameters']:,}",x['steps'],'—',x['extra'],0,f"{x['dt']/3600:.3f}",
                      num(x['peak']/2**30),num(x['mib']),x['logs']]
        else:
            fields = ['—']*9
        cost.append([s.NAMES[arm],*fields,d['count'],num(sum(v['elapsed'] for v in d['cells'])/60),d['scores_synced']])
    parts += [table(['方法','最多可训参数','步数','微批','额外前向题次','额外反传题次','训练 h','峰值 GiB','因子 MiB','训练日志',
                    '解码题次','生成 min','评测日志'],cost),
              '额外前向指离开各项时更新历史二阶矩的样本数，含历史响应正则的额外统计。额外反传包括当前项对末轮 CE 的前向和反向。'
              'InfLoRA 自身进入与离开每项各有 128 题的标定，另计。LoRA 连续使用同一优化器。']
    extra_costs = [(m,calibration_cost(key,d['tape'])) for m,d in arms.items() if m in l.BRANCH]
    if extra_costs:
        parts += ['## 逐轮方向的标定开销',
                  '两段标定的计时已包含在训练时间内。梯度标定不更新 AdamW，其监督 token 单列。'
                  '额外因子的求解和归一化时间只计入训练总时长。',
                  table(['方法','每种标定题次','更新二阶矩 s','估计梯度 s','额外监督 token'],
                        [[s.NAMES[m],x['rows'],num(x['history']),num(x['gradient']),x['tokens']] for m,x in extra_costs])]
    if checked:
        parts += ['## 首任务核对',
                  '训练组与同机静态 InfLoRA 比较。冻结权重干预与父模型比较。统计训练事件和结束因子均匹配的步数，'
                  '以及生成文本、长度、截断、格式和分数一致的题数。',
                  table(['方法','训练步','逐题生成'],[[s.NAMES[arm],v.get('steps','—'),v['answers']]
                                                   for arm,v in checked.items()])]
    for arm,d in arms.items():
        if 'tape' not in d:
            continue
        tape = d['tape']
        sig = tape['complete']['signature']
        parts += [f'## {s.NAMES[arm]}',
                  f'[完整训练事件、模型因子摘要与远端校验](../../records/{key}/{arm}-training.json.gz) · '
                  f'[逐题数值与生成摘要](../../records/{key}/{arm}-scores.json.gz)',
                  f'协议摘要 `{sig}`。激活保留调度与原生梯度完全相同的抽查次数为 {d["checks"]}。']
        rows = []
        for x in training_rows(d):
            rows.append([x['stage'],x['task'],x['end'],x['tokens'],x['parameters'],num(x['shared_rank']),
                         num(x['extra_rank']),num(x['ce']),num(x['last_ce']),num(x['seconds'])])
        parts += [table(['阶段','任务','累计步','本项目标数','可训参数','平均共享秩','平均额外秩','训练 CE',
                         '末 100 步 CE','秒'],rows)]
    return combine(*parts)


def training_rows(d):
    tape = d['tape']
    prev = elapsed = 0
    for row,bound in zip(tape['stages'],tape['boundaries'],strict=True):
        k = row['stage']
        section = tape['events'][prev:row['g']]
        def ce(events):
            return sum(x['ce']*x['tokens'] for x in events)/sum(x['tokens'] for x in events)
        opened = row['opened']
        r = fmean(x['rank'] for x in opened['projections'].values()) if 'projections' in opened else 8.
        q = fmean(x['effective_rank'] for x in opened['branch'].values()) if 'branch' in opened else 0.
        yield dict(arm=d['arm'],stage=k,task=l.TASKS[d['tag']][k-1],start=prev+1,end=row['g'],
                   tokens=sum(x['tokens'] for x in section),rows=sum(x['rows'] for x in section),
                   parameters=opened['parameters'],shared_rank=r,extra_rank=q,ce=ce(section),
                   last_ce=ce(section[-100:]),seconds=bound['elapsed']-elapsed,history_seconds=bound['history_seconds'],
                   gradient_seconds=opened.get('gradient_seconds',0.),optimizer_step=row['optimizer_step'],
                   factors=row['factors'])
        prev,elapsed = row['g'],bound['elapsed']


def energies(d):
    out = []
    for k in range(2,len(l.TASKS[d['tag']])+1):
        group = [r for r in d['response'] if r['stage']==k]
        item = {q:fsum(x[q] for x in group) for q in ('shared','extra','cross','joint')}
        out.append(dict(arm=d['arm'],stage=k,task=l.TASKS[d['tag']][k-1],rho=s.intervention.limit(item),**item))
    return out


def by_depth(d):
    result=[]
    for item in energies(d):
        k=item['stage']
        group=[x for x in d['response'] if x['stage']==k]
        require(len(group)==len({(x['layer'],x['d']) for x in group})==4*48
                and all(sum(x['d']==j for x in group)==48 for j in range(1,5)),
                'Incomplete depth response grid')
        stats={f'{field}_{j}':fsum(x[field] for x in group if x['d']==j)
               for field in ('shared','extra','cross','joint') for j in range(1,5)}
        share=(stats['extra_3']+stats['extra_4'])/item['extra'] if item['extra'] else None
        result.append(dict(arm=d['arm'],stage=k,task=item['task'],late_share=share,**stats))
    return result


def response_page(key,arms):
    parts = [f'# {TITLE[key]} · 实际提交的权重在历史输入上的响应能量',
             '[本组汇总](README.md) · [各阶段合计](response.csv) · [分轮合计](response-by-depth.csv) · '
             '[逐层、逐轮能量](response-by-layer.csv)',
             '每行将本项真实 FP32 增量作用于进入任务时保存的旧输入二阶矩。按 48 个 Q/V 投影、四轮加总。'
             '联合能量等于共享、额外和交叉三项之和。这里没有岭项、BF16 合并舍入、后续隐状态传播或旧题重放。'
             '各方法从第二次切换开始进入的模型和历史统计可能不同。',
             '分轮表给出额外分支自身的能量。后三列分别为第 3 与 4 轮的合计占比、该次切换的旧任务平均分差、'
             '单个旧任务的最低分差。分差为学习当前任务后减学习前，单位为百分点。各轮均在前向中共同生效，'
             '这些观测量不区分哪一轮造成分差。']
    for arm,d in arms.items():
        if 'response' not in d:
            continue
        values = energies(d)
        paths = d['metrics']['paths'][1:]
        depth_rows = []
        for item,change in zip(by_depth(d),paths,strict=True):
            require(item['stage']==change['stage'],'Mismatched response and score transition')
            movement=change['old_shifts']
            worst=min(range(len(movement)),key=movement.__getitem__)
            depth_rows.append([item['stage'],item['task'],*[f"{item[f'extra_{j}']:.4f}" for j in range(1,5)],
                               f"{item['late_share']:.1%}" if item['late_share'] is not None else '—',
                               num(fmean(movement),True),f"{l.TASKS[d['tag']][worst]} {num(movement[worst],True)}"])
        parts += [f'## {s.NAMES[arm]}',
                  table(['阶段','任务','共享','额外','交叉','联合','额外 / 共享'],
                        [[r['stage'],r['task'],num(r['shared']),num(r['extra']),num(r['cross'],True),num(r['joint']),
                          f"{r['extra']/r['shared']:.1%}" if r['shared'] else '—'] for r in values]),
                  table(['阶段','任务','第 1 轮','第 2 轮','第 3 轮','第 4 轮','后两轮','旧项均差','最低分差'],depth_rows)]
    return combine(*parts)


def intervention_page(key,arms):
    parts = [f'# {TITLE[key]} · 同一检查点的生成干预',
             '[预先指定的干预方法](../../README.md#补充的生成干预) · [完整矩阵](matrices.md)',
             '所有分差按同一阶段的同一批题计算，单位为百分点。旧项为前面各个任务等权，新项为当前任务。'
             '首项不存在额外分支，逐条核对该项检查点上的全部答案。两种干预均不更新训练状态或重新训练。']
    for mode in s.intervention.MODES:
        if mode not in arms:
            continue
        rows = a.intervention(arms['ours']['cells'],arms[mode]['cells'],mode)
        names = ['学习阶段','当前任务','新项差','旧项差','已见差']
        result = [[x['stage'],x['task'],num(x['new'],True),num(x['old'],True),num(x['seen'],True)] for x in rows]
        if mode=='current-off':
            parts += ['## 打开当期额外分支的边际作用',
                      '原模型减关闭当期分支。旧分支始终保留。被关闭的分支会在下一阶段恢复，不对该矩阵计算跨阶段遗忘。']
        else:
            parts += ['## 按历史响应缩放',
                      '解码前缩放各次提交的额外输出。分差为缩放后减原模型。ρ 只对应当期提交，之前提交保留各自的系数。']
            names.append('当期 ρ')
            for row,energy in zip(result,energies(arms['ours']),strict=True):
                row.append(f"{energy['rho']:.5f}")
        parts += [table(names,result),
                  f"切换等权均值为新项 {num(fmean(x['new'] for x in rows),True)}，"
                  f"旧项 {num(fmean(x['old'] for x in rows),True)}。"]
        if mode=='current-off':
            moves,totals=a.partition(arms['ours']['cells'],arms[mode]['cells'])
            if key=='crg':
                parts += ['### 同一批题的正确数',
                          '从关闭当期额外分支到开启，逐题对比严格 pass@1。新项、旧项与已见净增以题为单位。'
                          '旧项对变错、错变对取所有已学旧项总和。末两列取本次开启贡献最小的旧任务。'
                          '[明细](opening-counts.csv)',
                          table(['阶段','当前任务','新项关→开','新项净增','旧项对变错','旧项错变对','旧项净增',
                                 '已见净增','开启贡献最小旧项','该项关→开'],
                                [[x['stage'],x['task'],f"{x['new_off']}→{x['new_on']}",f"{x['new']:+d}",
                                  x['lost'],x['recovered'],f"{x['old']:+d}",f"{x['net']:+d}",
                                  x['largest'],f"{x['old_off']}→{x['old_on']}"] for x in a.binary_counts(moves)])]
            cols=('on_delta','remaining','change')
            table_rows=[[x['task'],*[num(x[z],True) for z in cols]] for x in totals]
            table_rows.append(['均值',*[num(fmean(x[z] for x in totals),True) for z in cols]])
            parts += ['### 逐次分解原模型的旧项分数变化',
                      '在同一次切换中，对同一个旧任务，完整增量后的分数减去关掉本次额外分支的分数，'
                      '记为开启贡献。关闭后的分数减上个任务结束时的分数，记为其余变化，包含与额外分支共同训练的共享权重。'
                      '这两项相加等于本次旧任务的真实分差。仅在该任务学完后的切换上求和，得到原模型的终点减即时。'
                      '这项分解使用同一条训练轨迹，无法估计从训练开始就取消额外分支的结果。[逐切换与逐任务明细](transition-parts.csv)',
                      table(['旧任务','开启贡献之和','其余变化之和','终点减即时'],table_rows),
                      '以下列出每次切换中分差最低的旧任务，平局取较早训练的一项。三列分数均针对同一个任务。',
                      table(['阶段','当前任务','旧任务','上一步','当期关闭','当期开启','开启贡献','其余变化','实际分差'],
                            [[x['stage'],x['current'],x['task'],*[num(x[z]) for z in ('before','disabled','after')],
                              *[num(x[z],True) for z in cols]] for x in
                             (min((v for v in moves if v['stage']==k and v['old']),key=lambda z:z['change'])
                              for k in range(2,len(totals)+1))])]
    return combine(*parts)


def data_files(arms):
    cells,tasks,changes,training,totals_by_layer,detailed,depths = [],[],[],[],[],[],[]
    for arm,d in arms.items():
        for c in d['cells']:
            cells.append(dict(arm=arm,k=c['k'],j=c['position'],task=c['task'],n=len(c['values']),score=c['score']*100,
                              trimmed=fmean(c['trim']),valid=sum(c['valid']) if c['valid'][0]!=-1 else None,
                              capped=sum(c['length']),generated=sum(c['tokens']),model=c['model'],prompts=c['prompts'],
                              decoder=c['decoder'],answers=c['texts'],response=c['sha256']))
        if 'metrics' in d:
            for x in d['metrics']['tasks']:
                tasks.append(dict(arm=arm,**{k:x.get(k) for k in ('position','task','rows','before','learn','A','P',
                    'gap','loss','gain','down','up','same','valid','cap','avg_tokens','trimmed')}))
            for item in d['metrics']['paths']:
                for j,v in enumerate(item['old_shifts'],1):
                    changes.append(dict(arm=arm,k=item['stage'],current=item['task'],j=j,
                                        old=d['metrics']['tasks'][j-1]['task'],change=v))
        if 'tape' in d:
            training.extend(training_rows(d))
        if 'response' in d:
            totals_by_layer.extend(energies(d))
            detailed.extend(dict(arm=arm,**x) for x in d['response'])
            depths.extend(by_depth(d))
    data = dict(cells=cells,tasks=tasks,transitions=changes,training=training,response=totals_by_layer,
                **{'response-by-layer':detailed,'response-by-depth':depths})
    if 'current-off' in arms:
        data['transition-parts'],data['retention-parts']=a.partition(arms['ours']['cells'],arms['current-off']['cells'])
        if arms['ours']['tag']=='ouro-crg':
            data['opening-counts']=a.binary_counts(data['transition-parts'])
    return {key+'.csv':to_csv(rows) for key,rows in data.items() if rows}


def constrained_rows(run):
    events = run['tape']['events']
    rows = []
    for k in range(2,11):
        batch = [x for x in events if x['stage']==k]
        n = len(batch)*48
        scaled = sum(x['scaled'] for x in batch)
        rows.append(dict(stage=k,task=l.TASKS['ouro-crg'][k-1],calls=n,scaled=scaled,share=scaled/n,
                         rho_mean=fmean(x['rho_mean'] for x in batch),
                         rho_min=min(x['rho_min'] for x in batch),excess=max(x['excess'] for x in batch)))
    return rows


def supplement_contrasts(pairs):
    rows = [[s.NAMES[ref],*[point(d,k) for k in ('A','retention','P','learn')],d['wins'],d['losses'],
             d['largest'],num(d['without_best'],True)] for ref,d in pairs]
    return table(['对照','即时差','保留贡献','终点差','学习增量差','胜','负','最大分差任务','去掉该项后'],rows)


def constrained_page(arms,rows):
    run = arms['projected']
    points = []
    for ref in ('ours','inflora','r10','tied','pooled','penalty','fisher','historical','lora'):
        if ref in arms:
            delta = a.compare(run['cells'],arms[ref]['cells'],a.DRAWS if ref in SAME_HOST else 0)
            points.append((ref,delta))
    checked = len(run['response'])
    require(checked==48*4*9,'Missing committed responses')
    return combine('# CRG · 在每一步限制各轮的旧输入响应',
        '[补测方案](../../../../docs/studies/depth-reuse/projected.md) · [阶段矩阵](matrices.md) · '
        '[逐层逐轮响应](response-by-layer.csv) · [触发统计](projected.csv) · [训练成本](training.md)',
        '本项在原模型两组开发成绩已知后增加。每一步更新后，按每个单独 Q/V 投影的四个上限中最小者缩放新增输出列。'
        '首项不缩放。原主表不变。开发题既已用于提出补测，结果仅供探索。',
        totals(arms,('projected','ours','inflora','r10','tied','pooled','penalty','fisher','historical','lora','mixed')),
        '## 逐步约束复用减对照',
        '终点差等于即时差加保留贡献。任务胜负按未舍入的终点分数计算。同机训练使用[按任务分层的配对区间](paired.md)，'
        '不涵盖训练随机性、看过开发集后提出方案或多重比较的影响。',
        supplement_contrasts(points),
        '## 缩放与核查',
        '一次表示一个物理投影的一次优化器更新，四轮使用同一系数。均值包括未缩放的 1。'
        '最大超额为保存 FP32 因子后两项能量中高于上限的部分除以共享能量，分母下限为 1e−30。'
        f'对 {checked:,} 个已提交的投影与轮次组合另从 CPU 归档重新计算两项约束。',
        table(['阶段','任务','累计次数','缩放次数','占比 %','平均系数','最低系数','最大超额'],
              [[x['stage'],x['task'],x['calls'],x['scaled'],num(100*x['share']),
                f"{x['rho_mean']:.6f}", f"{x['rho_min']:.5f}", f"{x['excess']:.2e}"] for x in rows]))


def orthogonal_rows(run):
    tasks=l.TASKS[run['tag']]
    rows=[]
    for stage in run['tape']['stages'][1:]:
        k=stage['stage']
        data=stage['opened']['branch']
        require(data.keys()==l.PROJECTIONS,'Missing complement directions')
        stats=list(data.values())
        row=dict(stage=k,task=tasks[k-1],projections=len(stats))
        for field in ('protected_dim','residual_dim','blocked_fraction','residual_fraction','effective_rank'):
            row[field]=fmean(v[field] for v in stats)
        for field in ('history_error','shared_error'):
            row[field]=max(v[field] for v in stats)
        rows.append(row)
    return rows


def extra_comparisons(arm,arms):
    run=arms[arm]
    points=[]
    detail=[]
    order=[m for m in ('ours','inflora','r10','tied','pooled',*s.EXTRA,'penalty','fisher','historical','lora')
           if m!=arm and m in arms]
    for ref in order:
        delta=a.compare(run['cells'],arms[ref]['cells'],a.DRAWS if ref in SAME_HOST else 0)
        points.append((ref,delta))
        if ref in ('ours','inflora','r10'):
            detail.extend([f"### 相对 {s.NAMES[ref]}",
                table(['任务','即时差','保留贡献','终点差','学习增量差'],
                      [[x['task'],*[num(x[field],True) for field in ('A','retention','P','learn')]]
                       for x in delta['tasks']])])
    return order,points,detail


def orthogonal_page(key,arms,rows):
    order,points,detail=extra_comparisons('orthogonal',arms)
    return combine(f'# {TITLE[key]} · 额外方向只使用未占用的补空间',
        '[补测方案](../../../../docs/studies/depth-reuse/orthogonal.md) · [完整矩阵](matrices.md) · '
        '[逐轮响应](response.md) · [几何统计](orthogonal.csv) · [成本](training.md)',
        '看到原开发集结果后增加一次 256k 训练。首项与同机静态 InfLoRA 8 逐批核对。'
        '之后沿用原逐轮复用的标定、联合秩 2 求解和训练方式。搜索空间取历史保护方向与共享输入行的共同正交补。',
        '[第 2 阶段的响应精度核验](../../README.md#补空间对照的响应精度)' if key=='crg' else '',
        totals(arms,('orthogonal',*order,'mixed')),
        '## 补空间逐轮增量减对照',
        '终点差等于即时差加保留贡献。同机训练按任务分层计算配对区间，具体口径见[统计说明](paired.md)。'
        '静态 10 的首任务也是十维，额外方向按输入方差选择，和本补测有多处差异。',
        supplement_contrasts(points),
        '## 逐项进入时的几何统计',
        '保护、剩余两列分别给出历史保护空间和排除共享方向后的剩余空间维数。两列梯度占比以入口梯度的平方范数为分母，'
        '先合计四轮再对 48 个投影等权平均。二者未涵盖的部分为共享方向的占比。'
        '最后两列取当项所有投影、调用和新增输入行上最大的投影范数。'
        '训练时核对历史基和实际输入行，归档时复核前一项历史摘要、保存的输入行哈希及与共享方向的重合量。',
        table(['阶段','任务','保护','剩余','保护梯度 %','剩余梯度 %','新增秩','历史重合','共享重合'],
              [[x['stage'],x['task'],num(x['protected_dim']),num(x['residual_dim']),
                num(100*x['blocked_fraction']),num(100*x['residual_fraction']),num(x['effective_rank']),
                f"{x['history_error']:.2e}",f"{x['shared_error']:.2e}"] for x in rows]),
        '## 逐任务分差',*detail)


def last_call_rows(run):
    tasks=l.TASKS[run['tag']]
    rows=[]
    for stage in run['tape']['stages'][1:]:
        k=stage['stage']
        stats=stage['opened']['branch']
        require(stats.keys()==l.PROJECTIONS,'Missing last call directions')
        fractions=[v['final_gradient_fraction'] for v in stats.values()]
        require(all(0<=x<=1.00001 for x in fractions),'Invalid last call squared gradient share')
        rows.append(dict(stage=k,task=tasks[k-1],fraction=fmean(fractions),lo=min(fractions),hi=max(fractions),
                         rank=fmean(v['effective_rank'] for v in stats.values())))
    return rows


def paired_matrix_case(cells):
    grid,n,serial=a.indexed(cells)
    require(n==10 and serial and grid[7,3]['task']=='binary_matrix' and grid[8,8]['task']=='rotate_matrix',
            'Expected a complete sequential CRG model')
    return {name:sum(grid[pos]['pass']) for name,pos in
            [('binary_pre',(7,3)),('binary_post',(8,3)),('binary_end',(10,3)),
             ('rotate_post',(8,8)),('rotate_end',(10,8))]}


def last_call_page(key,arms,rows):
    order,points,detail=extra_comparisons('last-call',arms)
    case=[]
    if key=='crg':
        case=['## 第 8 项前后的严格正确题数','各任务分母为 256。选择此阶段时已知逐轮复用的成绩。'
              '每行独立训练至终点，跨行比较不能固定进入任务前的状态。',
              table(['方法','旧项阶段 7','旧项阶段 8','旧项终点','新项阶段 8','新项终点'],
                    [[s.NAMES[m],*paired_matrix_case(arms[m]['cells']).values()] for m in ('last-call',*order)]),
              '旧项是 binary_matrix，新项是 rotate_matrix。']
    return combine(f'# {TITLE[key]} · 只在最后一次调用增加额外两维',
        '[补测方案](../../../../docs/studies/depth-reuse/last-call.md) · [完整矩阵](matrices.md) · '
        '[逐轮响应](response.md) · [入口梯度占比](last-call.csv) · [成本](training.md)',
        '看到 CRG 第 8 项的开关结果后提出此补测。首项使用静态 InfLoRA 8，之后每项在四轮中都训练共享八维。'
        '仅在第 4 轮允许额外分支生效。其非零输入行范数为 2。全部模型在四轮上训练和解码。',
        totals(arms,('last-call',*order,'mixed')),
        '## 仅末轮额外分支减对照',
        '同机配对区间只涵盖开发题的抽样波动。[统计说明](paired.md)',
        supplement_contrasts(points),*case,
        '## 进入当前任务时的末轮梯度占比',
        '每个 Q/V 投影的末轮权重梯度平方范数除以四轮平方范数之和。在限制新增方向前计算。'
        '各投影等权。归档另逐层检查前 3 轮额外输入行为零，且对应的额外响应能量及交叉项均为零。',
        table(['阶段','任务','均值 %','最小 %','最大 %','平均额外秩'],
              [[x['stage'],x['task'],*[num(100*x[h]) for h in ('fraction','lo','hi')],num(x['rank'])]
               for x in rows]), '## 逐任务分差',*detail)


def mixed_comparisons(key,arms):
    if 'mixed' not in arms:
        return {}
    return {m:a.mixed_gap(arms[m]['cells'],arms['mixed']['cells'])
            for m in (*s.EXPECTED[key],*s.EXTRA) if m!='mixed' and m in arms}


def mixed_page(key,gaps):
    m = next(iter(gaps.values()))['M']
    rows = [[s.NAMES[arm],*[num(z[k],True) for k in ('initial','net','total')],
             '、'.join(z['down']) or '—','—' if z['fraction'] is None else f"{z['fraction']:.1%}"]
            for arm,z in gaps.items()]
    return combine(f'# {TITLE[key]} · 与混合训练的差距',
        '[任务原始分数](tasks.md) · [阶段矩阵](matrices.md) · [逐任务分差](mixed-gaps.csv)',
        f'本组 Mixed LoRA 终点 M 为 {m:.2f}。按任务等权计算 M−P = (M−A) + (A−P)。'
        'M−A 为混合终点减刚学完，A−P 为刚学完减顺序训练终点。'
        'M−A 同时受训练顺序、进入任务时的状态和适配方法影响。混合训练在另一台机器完成，本机统一解码。'
        '表中差值为描述统计，单位为百分点。',
        '按每种方法各任务的净下降量事后取前两项。占比的分母是各任务正净降之和，'
        '先在任务内平均再取正部。其他任务若有回升，其幅度会减少全表净降，但不进入这个分母。'
        '下降任务不足两项时只列实际下降的任务。',
        table(['方法','M−A','A−P','M−P','净下降最多的任务','占比'],rows),
        '[主比较与追加训练的来源](README.md)')


def first_switch(key,arms):
    """Join actual training to the one forecast whose starting model is common to all arms."""
    from . import forecast_report as f, locality_report as loc
    require(key in ('crg','trace') and set(f.MODES)<=arms.keys(),'Missing matched forecast runs')
    tag = l.GROUPS[key][0]
    original = f.load(FORECAST/f'{tag}.json.gz')
    raw = f.audit(tag,original)
    ref = original['rows'][0]
    small = loc.check_transition(l.load(loc.OUT/f'{tag}.json.gz')[0],ref)
    rows,curves = [],[]
    identity = None
    for m in f.MODES:
        tape = arms[m]['tape']
        first,second = tape['stages'][:2]
        require(first['weights']==ref['weights'] and second['calibration']==ref['calibration'] and
                second['stage']==ref['stage']==2 and tape['manifest']['schedule']==ref['schedule'],
                'Forecast and training do not start the second task at the same checkpoint')
        fields = ('blocked_fraction','coherence','depth_dispersion','effective_rank',
                  'protected_dim','response','ridge')
        expected = {name:dict({k:obj[k] for k in fields},predicted_gain=obj['gain'])
                    for name,obj in ref['proposals'][m].items()}
        require(second['opened']['branch']==expected and set(expected)==f.PROJECTIONS,
                'Forecast and training direction summaries differ')
        events = tape['events'][first['g']:second['g']]
        stream = [(e['g'],e['batch'],e['rows'],e['tokens'],e['micro']) for e in events]
        if identity is None:
            identity = (stream,events[0]['ce'])
        require(identity==(stream,events[0]['ce']) and len(events)==second['g']-first['g']
                and all(e['stage']==2 for e in events),'Different training batches or initial CE')
        bins = a.loss_curve(events)
        curves.extend(dict(arm=m,**b) for b in bins)
        tasks = arms[m]['metrics']
        task = tasks['tasks'][1]
        require(task['task']==ref['task'] and task['position']==2,'Wrong evaluation task')
        values = {p['fraction']:p['new'] for p in raw if p['stage']==2 and p['mode']==m}
        capped = {p['cap']:p['new_gain'] for p in small if p['mode']==m}
        total = sum(b['tokens'] for b in bins)
        rows.append(dict(arm=m,task=task['task'],weights=first['weights'],updates=len(events),tokens=total,
                         new_1e_minus5=values[1e-5],new_1e_minus4=values[1e-4],new_c01=capped[.1],
                         new_c05=capped[.5],new_c2=capped[2.],initial=events[0]['ce'],
                         first=bins[0]['ce'],last=bins[-1]['ce'],
                         full=fsum(b['ce']*b['tokens'] for b in bins)/total,
                         old=tasks['paths'][1]['old_change'],A=task['A'],P=task['P']))
    return rows,curves


def first_switch_page(key,rows):
    x = rows[0]
    return combine(f"# {TITLE[key]} · 第一次切换到 {x['task']}",
        '[训练和评测](README.md) · [原始扰动](../forecast/README.md) · '
        '[小步长扰动](../forecast/locality/README.md) · [数据](first-switch.csv) · '
        '[训练分段](first-switch-curve.csv) · [图](figures/first-switch.pdf)',
        '事后核对。三组在第 1 项使用相同的静态 InfLoRA 8。从第 2 项开始，各组训练会改变下一次切换时的模型。'
        '这里仅对比第 2 项，核对起点权重、方向标定题、48 个 Q/V 投影的方向统计、训练批次、微批数、'
        '监督 token 数与首次更新前的 CE。第一项检查点的 SHA-256 为 '
        f"`{x['weights']}`。",
        '## 临时扰动后新题 CE 的下降量',
        '单位为 nat/监督 token。前两列为原始响应预算比例，后三列为标定预测上限。'
        '固定新题与标定题分离。正值表示扰动后 CE 降低。测量后移除扰动。',
        table(['方案','10⁻⁵','10⁻⁴','c = 0.1','c = 0.5','c = 2'],
              [[s.NAMES[p['arm']],*[f'{p[k]:+.5f}' for k in ('new_1e_minus5','new_1e_minus4','new_c01','new_c05','new_c2')]]
               for p in rows]),
        '## 真实训练与开发集生成',
        f"从输出因子为零开始，按原学习率共同训练共享与额外两部分。共 {x['updates']:,} 次更新，"
        f"{x['tokens']:,} 个监督 token。第一次更新前训练 CE 为 {x['initial']:.6f}。"
        '每一步记录更新前当前批次的 CE，窗口内按监督 token 加权。'
        '第 i 段终点是总步数乘 i/10 后向下取整，所有步骤恰好使用一次。'
        '这些批次来自训练流，和固定题复测的含义不同。'+
        ('TRACE 的临时扰动复测采用原生补齐前向，训练日志记录去补齐路径的损失。' if key=='trace' else ''),
        '生成均为百分制。旧项变化取第 1 项在本次训练前后的分差。新项两列依次为第 2 项刚学完时和整条轨迹结束时的成绩。'
        '后一个分数还包含后续任务的作用。单次切换仅用于跟踪同一起点的演化。',
        table(['方案','首段 CE','全程 CE','末段 CE','旧项变化','新项即时','新项终点'],
              [[s.NAMES[p['arm']],*[f'{p[k]:.6f}' for k in ('first','full','last')],
                num(p['old'],True),num(p['A']),num(p['P'])] for p in rows]))


def targets(key,arms,method):
    if key=='trace-native' or method not in arms:
        return []
    candidates = [m for m in s.EXPECTED[key] if m not in ('ours','mixed') and m in arms]
    pools = [('同机训练',[m for m in candidates if m in SAME_HOST]),
             ('主表',[m for m in candidates if m in s.MAIN])]
    if key=='crg':
        pools += [('含补充参照',candidates)]
    d = arms[method]['metrics']
    result = []
    for label,methods in pools:
        if not methods:
            continue
        best=max(arms[m]['metrics']['P'] for m in methods)
        names=[m for m in methods if arms[m]['metrics']['P']==best]
        result.append(dict(label=label,best=names,top=best,target=best+2.,needed=best+2.-d['P'],
                           if_flat=best+2.-d['A'],oracle=d['P']+d['loss']))
    return result


def index(key,arms,out,files):
    links = [('matrices.md','阶段 × 任务矩阵'),('tasks.md','即时学习与旧题得失'),('path.md','逐阶段变化'),
             ('mixed-gaps.md','与混合训练的差距'),('overlap.md','共同得分与各自领先部分'),('first-switch.md','相同起点的训练曲线'),
             ('lengths.md','长度分组'),('alignment.md','初始方向与提交增量'),('depth-effects.md','四轮开关'),
             ('paired.md','分差与置信区间'),('reference.md','复跑差异'),('training.md','成本与校验'),('response.md','真实权重响应'),
             ('interventions.md','冻结权重干预'),('switches.md','当期开关'),('errors.md','错误类型'),('figures/README.md','图表')]
    routes = ' · '.join(f'[{label}]({path})' for path,label in links if path in files or (out/key/path).is_file())
    order = s.MAIN if key!='trace-native' else s.EXPECTED[key]
    parts = [f'# {TITLE[key]} · 256k 开发集','[全部实验](../README.md) · '+routes,
             '表中只含通过完整性校验的配置。未完成的配置不填零。分数为任务等权的百分制均值。'
             '原始分数用于全部比较，方向干预、去空白重算和未学习任务分数单列。',
             totals(arms,order)]
    if key=='crg' and set(arms)&set(s.SUPPLEMENT):
        parts += ['## 补充参照',totals(arms,s.SUPPLEMENT)]
    if 'projected' in arms:
        parts += ['## [看到原结果后增加的逐步约束训练](projected.md)',totals(arms,('projected',))]
    if 'orthogonal' in arms:
        parts += ['## [看到原结果后增加的补空间训练](orthogonal.md)',totals(arms,('orthogonal',))]
    if 'last-call' in arms:
        parts += ['## [看到开关结果后增加的仅末轮训练](last-call.md)',totals(arms,('last-call',))]
    if key=='crg':
        parts += ['LoRA 与 InfLoRA 8 取此前同机 256k 重跑，训练和评测均在 A800 上。InfLoRA 8 + 历史响应正则'
                  '同样来自此前同机实验，另有 14,400 题次的前向标定。Fisher、Mixed LoRA 和历史 InfLoRA 8 '
                  '为另一台机器训练、在本机 A800 上复评。']
    elif key=='trace':
        parts += ['主表六个本地训练方法使用同一套去补齐计算和 A800。Fisher 与 mixed 取另一台机器上同一计算路径的'
                  '存档。八项均使用本机原生 vLLM 评测。']
    else:
        parts += ['本表为补齐 SDPA 复核。三个对照均为另一台机器训练后在本机评测。与去补齐组分别列出。']
    gap_rows = []
    for method in ('ours',*s.EXTRA):
        for row in targets(key,arms,method):
            gap_rows.append([s.NAMES[method],row['label'],'、'.join(s.NAMES[m] for m in row['best']),
                             num(row['top']),num(row['target']),num(row['needed'],True),
                             num(row['if_flat'],True),num(row['oracle'])])
    if gap_rows:
        parts += ['## 距离预定提升幅度还有多少',
                  '每行取该范围内已完成的顺序对照最高终点加 2 分。顺序对照包含共享方向和合并二阶矩，'
                  '不含混合训练、解码干预及事后新增的逐步约束复用、补空间逐轮增量和仅末轮额外分支。同机训练限于同一台 A800 服务器。'
                  '主表另纳入异机训练的 Fisher。实际差额为目标减终点，零净降差额为目标减即时 A。'
                  '正值表示仍需的分数。末列依赖开发标签，对每道题取刚学完与终点两个分数中的较高值再按任务平均，'
                  '等于 P 加逐题下降量。它只描述这两次已有输出的覆盖情况，不能用来排名或限定重新训练后的得分。',
                  table(['候选','范围','对照','最高 P','目标','实际差额','零净降差额','逐题取高'],gap_rows)]
    items = []
    for arm in arms:
        if key=='crg' and arm in s.FROZEN:
            path = '../../../'+s.FROZEN[arm][0]+'.json.gz'
        else:
            path = f'../../records/{key}/{arm}-scores.json.gz'
        items.append([s.NAMES[arm],f'[逐题数值]({path})',f'[核验记录](../../records/{key}/tracking/{arm}.json)'])
    parts += ['## 文件', table(['配置','数值与来源','SwanLab'],items)]
    return combine(*parts)


def render(checked,out=OUT,check=False):
    files = {'README.md':main_page(checked,out)}
    files.update(throughput.generate(checked))
    summary = []
    for key,arms in checked.items():
        block = data_files(arms)
        block.update({'matrices.md':matrices(key,arms),'tasks.md':task_page(key,arms),'path.md':path_page(key,arms),
                      'paired.md':paired_page(key,arms),'training.md':training_page(key,arms)})
        if key=='crg' and context(arms):
            block['reference.md']=context(arms)
        gaps = mixed_comparisons(key,arms)
        if gaps:
            block['mixed-gaps.md'] = mixed_page(key,gaps)
            block['mixed-gaps.csv'] = to_csv([dict(arm=m,**x) for m,z in gaps.items() for x in z['tasks']])
        if key!='trace-native' and {'ours','inflora'}<=arms.keys():
            block.update(overlap.files(arms))
        if key=='trace' and {'ours','inflora'}<=arms.keys():
            strata = lengths.account(arms['ours']['cells'],arms['inflora']['cells'])
            block['lengths.csv'] = to_csv(strata)
            block['lengths.md'] = lengths.page(strata)
            if {'orthogonal','last-call'}<=arms.keys():
                block['meetingbank.csv'], extra = lengths.meeting_table(arms)
                block['lengths.md'] += '\n'+extra
            if 'switches' in arms.get('current-off',{}):
                block.update(stop_report.files(arms['current-off']['switches']))
        if key!='trace-native' and {'ours','pooled','tied'}<=arms.keys():
            rows,curve = first_switch(key,arms)
            block['first-switch.csv'] = to_csv(rows)
            block['first-switch-curve.csv'] = to_csv(curve)
            block['first-switch.md'] = first_switch_page(key,rows)
        if 'projected' in arms:
            rows = constrained_rows(arms['projected'])
            block['projected.md'] = constrained_page(arms,rows)
            block['projected.csv'] = to_csv(rows)
        if 'orthogonal' in arms:
            rows=orthogonal_rows(arms['orthogonal'])
            block['orthogonal.md']=orthogonal_page(key,arms,rows)
            block['orthogonal.csv']=to_csv(rows)
        if 'last-call' in arms:
            rows=last_call_rows(arms['last-call'])
            block['last-call.md']=last_call_page(key,arms,rows)
            block['last-call.csv']=to_csv(rows)
        if any('alignment' in d for d in arms.values()):
            block['alignment.md']=alignment_report.page(arms)
            for i,t in enumerate(('alignment.csv','alignment-layers.csv')):
                block[t]=to_csv([dict(arm=m,**row) for m,d in arms.items() if 'alignment' in d
                                 for row in d['alignment'][i]])
        if 'response.csv' in block:
            block['response.md']=response_page(key,arms)
        if set(arms)&set(s.intervention.MODES):
            block['interventions.md']=intervention_page(key,arms)
        if 'depth_effects' in arms.get('current-off',{}):
            effects=arms['current-off']['depth_effects']
            patterns=arms['current-off'].get('patterns')
            if patterns is not None:
                block['depth-patterns.csv']=to_csv(patterns)
            block['depth-effects.md']=depth_report.page(key,effects,patterns)
            block['depth-subsets.csv']=to_csv(effects[0])
            block['depth-effects.csv']=to_csv(effects[1])
            block['depth-pairs.csv']=to_csv(depth_report.pairs(key,effects[0]))
        if 'training.csv' not in block:
            block['training.md']=block['training.md'].replace(' · [训练分段](training.csv)','')
        if 'transitions.csv' not in block:
            block['path.md']=block['path.md'].replace(' · [每次切换对旧任务的变化](transitions.csv)','')
        block['README.md']=index(key,arms,out,block)
        for filename,body in block.items():
            files[key+'/'+filename]=body
        for arm,row in arms.items():
            if 'metrics' in row:
                role = 'replication' if key=='trace-native' else ('primary' if arm in s.MAIN else 'supplement')
                summary.append(dict(cohort=key,role=role,method=arm,answers=row['count'],
                                    **{field:row['metrics'][field] for field in METRIC}))
    if summary:
        files['summary.csv'] = to_csv(summary)
    for name_path,body in files.items():
        path = out/name_path
        if check:
            require(path.exists() and path.read_bytes()==body.encode(),f'Stale report {path}')
        else:
            path.parent.mkdir(parents=True,exist_ok=True)
            path.write_text(body)
    return len(files)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--check',action='store_true')
    p.add_argument('--complete',action='store_true',help='Require the original comparisons and diagnostics')
    p.add_argument('--supplements',action='store_true',help='Require all supplementary training, alignment and depth subsets')
    args=p.parse_args()
    verified=collect(strict=args.complete)
    if args.supplements:
        check_additions(verified)
        check_masks(verified)
        check_orthogonal(verified)
        check_last_call(verified)
        check_restarts(verified)
        check_switches(verified)
    print('Report files',render(verified,check=args.check),{k:len(v) for k,v in verified.items()})
