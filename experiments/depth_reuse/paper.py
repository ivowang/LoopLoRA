"""Recompute the numerical part of paper §4.21 from the audited public records."""
import argparse
from statistics import fmean

from . import audit, forecast_report as f, locality_report as loc, report as r, scores as s

BEGIN = '#### 一阶预测与实际交叉熵'
END = '## 5. 实验范围与重复计量'
LINK = 'experiments/depth_reuse/report'
ORDER = ('tied','pooled','ours')


def fmt(x):
    return f'{x:.4f}'.replace('-', '−')


def forecast(key):
    audit.forecast_tracking(key,'forecast')
    tag,_ = r.l.GROUPS[key]
    data = f.load(f.REPORT/f'{tag}.json.gz')
    rows = f.audit(tag,data)
    results = []
    for c in f.FRACTIONS:
        for m in ORDER:
            group = f.summarize([x for x in rows if x['fraction']==c and x['mode']==m])
            n = group['count']
            scale = '$10^{-5}$' if c==1.e-5 else '$10^{-4}$'
            results.append([scale,s.NAMES[m],*[fmt(group[k]) for k in f.GAINS[:3]],
                            *[f"{group['positive'][k]}/{n}" for k in ('new','old_token')]])
    count = len(data['rows'])*len(f.PROJECTIONS)
    bench = r.name(key)
    return r.combine(r.table([bench+' 预算比例','方向与统计','预测新题下降','实测新题下降','实测旧题下降',
                              '新题下降次数','旧题下降次数'],results),
                     f'{bench} 的 {n} 次切换共核对 {count} 个 Q/V 投影的 DualGPM 子空间摘要，'
                     f'均与训练检查点相同。[逐次切换]({LINK}/forecast/{tag}.md)')


def locality(key):
    audit.forecast_tracking(key,'locality')
    tag,_ = r.l.GROUPS[key]
    points = loc.verify(tag,r.l.load(loc.OUT/f'{tag}.json.gz'))
    groups = {(v['cap'],v['mode']):v for v in loc.aggregate(points)}
    matched = {(v['cap'],v['mode']):v for v in loc.paired(points)}
    rows,counts = [],[]
    for c in loc.CAPS:
        for m in ORDER:
            v=groups[c,m]
            n=v['count']
            rows.append([c,s.NAMES[m],*[fmt(v[k]) for k in ('predicted','held_prediction','new_gain','old_gain')],
                         f"{v['positive']}/{n}",f"{v['old_positive']}/{n}"])
        counts.append([c,*[f'{matched[c,m][k]}/{n}' for k in ('new_wins','both') for m in ('tied','pooled')]])
    bench = r.name(key)
    return r.combine(r.table([bench+' 上限 c','方向与统计','标定预测','独立新题预测','实测新题下降',
                              '实测旧题下降','新题下降次数','旧题下降次数'],rows),
                     r.table([bench+' 上限 c','新题优于共享','新题优于合并','新旧均优于共享','新旧均优于合并'],counts),
                     f'[逐项与预算比例]({LINK}/forecast/locality/{tag}.csv) · '
                     f'[三档步长的预测与实测图]({LINK}/{key}/figures/locality.pdf)')


def error_counts(ours):
    from . import errors as e
    data=e.verify('ours',ours,r.l.load(e.DEST/'ours.json.gz'))
    index={(x['task'],x['stage']):x for x in data}
    y,z=index[e.MATRIX,7],index[e.MATRIX,8]
    u,v=index[e.ALT,2],index[e.ALT,10]
    r.require(y["valid"]==z["valid"]==256 and y["capped"]==z["capped"]==0, "Changed CRG format tally")
    return (f"逐轮复用完成十项训练后，按各任务即时至终点的得分下降量选取两项作事后分析。"
            f"学习第 8 项 rotate_matrix 前后，binary_matrix 的整题正确数从 {y['correct']} 题降至 {z['correct']} 题。"
            "两次的 256 份输出均格式合法，均未触及生成长度上限。"
            f"在 {z['valid_cells']:,} 个矩阵元素中，错误数从 {y['wrong']} 格增至 {z['wrong']} 格。"
            f"后者有 {z['to_one']} 格将至少为 2 的距离写成 1，有 {z['one_bad']} 题只错一格。"
            f"binary_alternation 从第 2 项结束时的 {u['correct']} 题正确降至终点的 {v['correct']} 题，"
            f"有解且非负计数相差 1 的题数从 {u['near']} 增至 {v['near']}。"
            f"[逐组错误计数]({LINK}/crg/errors.md)")


def scores(key,arms):
    base=f'{LINK}/{key}'
    body=[f'##### {r.TITLE[key]}',
          f'[阶段 × 任务矩阵]({base}/matrices.md) · [逐任务得失]({base}/tasks.md) · '
          f'[配对差值]({base}/paired.md) · [训练与评测开销]({base}/training.md)']
    selected = [m for m in s.EXPECTED[key] if m in arms]
    body.append(r.table(['方法','即时 A','终点 P','净降 A−P','旧项净降 F','学习增量','下降量','回升量'],
                      [[s.NAMES[m],*[r.num(arms[m]['metrics'][k]) for k in r.METRIC]] for m in selected]))
    if 'mixed' in arms and 'lora' in arms:
        g = r.a.mixed_gap(arms['lora']['cells'],arms['mixed']['cells'])
        body.append(f"以混合训练终点 M 为参照，顺序 LoRA 的终点差 M−P 为 {r.num(g['total'],True)}，"
                    f"其中 M−A 为 {r.num(g['initial'],True)}，A−P 为 {r.num(g['net'],True)}。"
                    f"按任务分数的净降事后排序，{' 和 '.join(g['down'])} 占各任务正净降之和的 {g['fraction']:.1%}。"
                    f"[各方法分解]({base}/mixed-gaps.md) · [分项图]({base}/figures/mixed-gaps.pdf)")
    if key!='trace-native' and {'ours','inflora'}<=arms.keys():
        split=r.overlap.split(arms['ours']['cells'],arms['inflora']['cells'])['avg']
        body.append('逐题比较逐轮复用和同机 InfLoRA 8。以双方刚学完时得分的较小值为共同部分，'
                    '将终点得分依次分为共同部分中仍达到的分数、各自即时领先部分中仍达到的分数、'
                    '超过自身即时成绩的新增分数。连续评分取对应分数区间的长度。'
                    f"三项按任务等权的分差分别为 {r.num(split['common_gap'],True)}、"
                    f"{r.num(split['survived_gap'],True)}、{r.num(split['later_gap'],True)}，"
                    f"用未舍入值合计为 {r.num(split['P'],True)}。"
                    f'[逐题分解与区间]({base}/overlap.md) · [分项图]({base}/figures/overlap.pdf)')
    if key=='crg' and {'inflora','historical'}<=arms.keys():
        body.append(f'[两条 InfLoRA 8 训练记录的逐任务差值]({base}/reference.md)')
    if key=='crg' and 'ours' in arms:
        body.append(error_counts(arms['ours']))
        if 'current-off' in arms:
            moves,_ = r.a.partition(arms['ours']['cells'],arms['current-off']['cells'])
            x = r.a.binary_counts(moves)[6]
            body.append('在第 8 项训练后的同一检查点上，仅切换该任务新增的秩 2 分支。'
                        f"从关闭到开启，rotate_matrix 的正确数从 {x['new_off']} 增至 {x['new_on']}。"
                        f"{x['largest']} 从 {x['old_off']} 降至 {x['old_on']}。"
                        f"前七项一共 {x['lost']} 题由对变错，{x['recovered']} 题由错变对，"
                        f"八项总正确数变化为 {x['net']} 题。"
                        f'[全部九次切换]({base}/interventions.md)')
    if key=='trace' and {'ours','inflora'}<=arms.keys():
        rows = r.lengths.account(arms['ours']['cells'],arms['inflora']['cells'])
        parts = {x['stage']:x for x in rows if x['task']=='MeetingBank'}
        last = parts[8]
        body.append('按去补齐组终点分差事后选取 MeetingBank。逐轮复用减同机 InfLoRA 8 的分差在'
                    f"第 3 项结束时为 {r.num(parts[3]['gap'],True)}，第 4 项 Py150 结束时为 "
                    f"{r.num(parts[4]['gap'],True)}，第 8 项结束时为 {r.num(last['gap'],True)}。"
                    f"终点两边均未因长度上限停止的 {last['n00']} 题对总分差的贡献为 "
                    f"{r.num(last['delta00'],True)}，分母为所有 {last['rows']} 题。"
                    f"[各停止条件的贡献]({base}/lengths.md)")
    if key!='trace-native' and set(f.MODES)<=arms.keys():
        body.append('三种方向的训练和静态 InfLoRA 的 forecast 在第 2 项具有相同的起点权重和方向标定样本。'
                    f'[五档临时扰动、十段训练 CE 与第 2 项生成成绩]({base}/first-switch.md)')
    if any(m in arms for m in r.l.BRANCH):
        body.append(f'[训练结束后的逐轮响应能量]({base}/response.md)')
    if key=='crg' and 'projected' in arms:
        body.extend(['**CRG 补充训练**　在获得逐轮复用的两个开发集结果后，额外做一次 256k 训练。'
                     '从第二项开始，在每次 AdamW 更新后为每个 Q/V 投影确定一个缩放系数。'
                     '保持共享输出不变，取满足四轮约束的最大系数。每轮新增分支自身的响应能量与'
                     '联合响应相对共享响应增加的能量均不超过该轮共享能量的 1/4。'
                     f'[逐步约束与对照数据]({base}/projected.md)', r.totals(arms,('projected',))])
    if 'orthogonal' in arms:
        body.extend(['**补空间对照**　获得原逐轮复用的开发结果后，固定共享八维与额外两维的结构，'
                     '将两维的逐轮搜索范围改为历史保护方向和当前共享输入行的共同正交补。'
                     '沿用原始优化器和末轮监督。'
                     f'[补空间维数、入口梯度占比与逐项得失]({base}/orthogonal.md)',
                     r.totals(arms,('orthogonal',))])
    for method,run in arms.items():
        if 'alignment' in run:
            groups=run['alignment'][0]
            ratios=[fmean(v['ratio'] for v in groups if v['panel']==m) for m in ('cal','panel')]
            body.append(f'{s.NAMES[method]}的事后测量固定实际输入方向和各投影提交时含岭项的四轮合计响应代价。'
                        '计算新增输出的实际一阶量与同代价下最优一阶量之比，最优值不加各轮上限，各次切换等权。'
                        f'标定组均值 {ratios[0]:+.4f}，标定外的当前任务训练题均值 {ratios[1]:+.4f}。'
                        f'[各次切换的方向与数值]({base}/alignment.md)')
    if 'depth_effects' in arms.get('current-off',{}):
        grid,entries=arms['current-off']['depth_effects']
        k,j=r.depth_report.CASES[key]
        tasks=r.l.TASKS[r.l.GROUPS[key][0]]
        rows=[]
        for task in (tasks[k-1],tasks[j-1],'old'):
            cells=[e for e in entries if e['task']==task]
            rows.append(['旧项均值' if task=='old' else task,
                         r.num(cells[0]['on']-cells[0]['off'],True),*[r.num(e['share'],True) for e in cells]])
        body += [f'在原逐轮复用轨迹上，事后选取旧任务单次降幅最大的第 {k} 阶段。'
                 '固定共享更新与往期增量，在相同已见任务上评测本期额外分支的 16 种轮次开关组合。'
                 '下表按全部 24 种加入顺序平均各轮的边际分差，单位为百分点。'
                 f'[逐轮开关与分摊方法]({base}/depth-effects.md)',
                 r.table(['任务','全开减全关','第 1 轮','第 2 轮','第 3 轮','第 4 轮'],rows)]
        pair=next(x for x in r.depth_report.pairs(key,grid)
                  if x['task']==tasks[j-1] and (x['i'],x['j'])==(3,4))
        body.append(f"在 {tasks[j-1]} 上将前两轮的当期额外分支关闭，后两轮全关、只开第 3 轮、"
                    f"只开第 4 轮和两轮同开的分数依次为 "
                    + '、'.join(r.num(pair[t]) for t in ('off','only_i','only_j','both'))
                    + f"。两轮同开分数减去按单轮分差相加得到的分数为 {r.num(pair['other_00'],True)} 个百分点。"
                    f"对前两轮四种状态等权平均，该二阶差分为 {r.num(pair['mean'],True)} 个百分点。"
                    f"该组合在看到 CRG 开关结果后选取。[全部六对轮次]({base}/depth-pairs.csv)")
        if 'patterns' in arms['current-off']:
            patterns={x['task']:x for x in arms['current-off']['patterns'] if
                      (x['i'],x['j'],x['base'])==(3,4,'0000')}
            body.append(f"固定前两轮关闭，{tasks[j-1]} 中有 {patterns[tasks[j-1]]['p1110']}/256 题在后两轮"
                        f"全关或仅开一轮时均正确，两轮同开时错误。{tasks[k-1]} 中有 "
                        f"{patterns[tasks[k-1]]['p0001']}/256 题仅在两轮同开时正确。"
                        f"[四种作答的配对计数]({base}/depth-patterns.csv)")
    if 'last-call' in arms:
        body.extend(['**仅末轮额外分支**　看到 CRG 的 16 组开关结果后增加一条训练轨迹，'
                     '固定只有第 4 轮允许使用当前及以往任务的额外两维。共享八维的四轮前向和反向保持不变。'
                     '额外输入行按四轮均方归一，末轮非零行的范数为 2。'
                     f'[入口梯度、对照与阶段分数]({base}/last-call.md)',r.totals(arms,('last-call',))])
        if key=='crg':
            case=r.paired_matrix_case(arms['last-call']['cells'])
            body.append(f"该轨迹第 7、第 8 和第 10 项结束时，binary_matrix 分别答对 "
                        f"{case['binary_pre']}、{case['binary_post']} 和 {case['binary_end']} 题。"
                        f"rotate_matrix 在第 8 和第 10 项结束时分别答对 {case['rotate_post']} 和 "
                        f"{case['rotate_end']} 题。每项共 256 题。")
        if key=='trace' and {'inflora','orthogonal'}<=arms.keys():
            seq = r.lengths.meeting('last-call',arms['last-call']['cells'],arms['inflora']['cells'])
            body.append('仅末轮补测第 7 阶段的开发结果可见后，对 MeetingBank 的生成长度作追加统计。'
                        f"该方案在阶段 3、7、8 的得分依次为 {'、'.join(r.num(seq[i]['score']) for i in (0,4,5))}，"
                        f"首个生成 token 即 EOS 的题数依次为 {'、'.join(str(seq[i]['immediate']) for i in (0,4,5))}，"
                        f"各阶段均为 256 题。[各方法的停止情况和分差]({base}/lengths.md)")
            if 'switches' in arms.get('current-off',{}):
                measured=arms['current-off']['switches']
                body.append('在获得全部开发结果后，按原逐轮复用的同阶段开关方案，对补空间和仅末轮两个检查点序列各增加 '
                            '13,464 题次的生成。只关闭当期新增的两维，保留共享列与所有先前提交。'
                            '下表取第 8 项 20Minuten 学完时的检查点。列中的差为开启减关闭，旧项差对前七项取等权均值。'
                            f'[全部开关及逐阶段分解]({base}/switches.md)')
                body.append(r.table(['方案','MeetingBank 开启','关闭','开启首步 EOS','关闭首步 EOS','20Minuten 差','旧项差'],
                             [[s.NAMES[arm],r.num(z['full']),r.num(z['disabled']),z['on'],z['off'],
                               r.num(z['current'],True),r.num(z['old'],True)]
                              for arm,x in measured.items() for z in [x['meeting'][-1]]]))
                stage4=[obs['meeting'][1] for obs in measured.values()]
                body.append('在第 4 项 Py150 结束的检查点上，按表中方案顺序，开启当期两维对 Py150 的分差依次为 '
                            f"{'、'.join(r.num(z['current'],True) for z in stage4)}，对 MeetingBank 的分差依次为 "
                            f"{'、'.join(r.num(z['effect'],True) for z in stage4)}。分差只对应同一检查点的生成。")
            if all('repeat' in arms[m] for m in ('orthogonal','last-call')):
                n = sum(t['rows'] for m in ('orthogonal','last-call') for t in arms[m]['repeat'])
                body.append('补空间和仅末轮两项训练均在最后一项训练期间并行评测前七项。'
                            f'两个方案另在新 vLLM 进程中连续复评阶段 7、8。共 {n:,} 题次，'
                            f'逐题 token 序列、停止原因和分数均与分卡结果一致。[核验记录]({LINK}/throughput.md#trace-分卡解码复核)')
    return r.combine(*body).rstrip()


def effects(checked):
    rows = []
    for key,arms in checked.items():
        for m in s.intervention.MODES:
            if m in arms:
                grid = r.a.intervention(arms['ours']['cells'],arms[m]['cells'],m)
                name = '开启当期分支' if m=='current-off' else '按响应上限缩放'
                rows.append([f'[{r.name(key)}]({LINK}/{key}/interventions.md)',name,
                             *[r.num(fmean(v[k] for v in grid),True) for k in ('new','old','seen')]])
    if not rows:
        return ''
    return r.combine('#### 解码时改变已学分支',
                     '各次任务切换等权，单位为百分点。开启当期分支取原模型减去仅关掉当期额外分支的模型。'
                     '按响应上限缩放取校正后减去原模型。新项为刚学完的任务，旧项对更早的任务等权，'
                     '已见对当期及所有更早的任务等权。同一阶段的两次解码共用训练检查点。两项干预均不参与后续训练。',
                     r.table(['基准','干预','新项差','旧项差','已见差'],rows))


def body(checked):
    def groups(probe):
        return [key for key in ('crg','trace') if (r.l.ROOT/key/'tracking'/f'{probe}.json').exists()]
    parts = ['CRG 使用 §4.18 的同机静态 InfLoRA 8，TRACE 使用本节去补齐训练的静态 InfLoRA 8。'
             '每次切换从刚学完前一任务的模型出发，临时加入下一任务的候选分支。每个投影分配的代价等于历史输出能量乘以给定比例。'
             '预测使用当前任务的 128 条训练标定题。实测使用与各自标定题分离的固定训练题，当前任务至多 64 题，每个旧任务至多 16 题。'
             '旧题曾参与顺序训练。下降量为更新前减更新后的末轮 CE，单位为 nat/监督 token，包含 EOS。'
             '每次切换内旧题按所有旧任务的监督 token 合并加权，随后各次切换等权平均。'
             '临时更新在打分后移除。完整训练时新增输出因子以零初始化。']
    parts.extend(forecast(k).rstrip() for k in groups('forecast'))
    if groups('locality'):
        parts += ['#### 小步长补测',
                  '每次切换使用同一能量比例，将三种方向中最大的标定预测降幅限定为 $c$。'
                  '各方向固定后，另用独立新题计算同一更新的一阶预测。每个基准的第二张表统计逐轮复用相对两种对照的实测下降量严格更大的次数。'
                  f'[正负扰动、误差分解和逐次比较]({LINK}/forecast/locality/README.md)']
        parts.extend(locality(k).rstrip() for k in groups('locality'))
    if checked:
        parts += ['#### 完整训练后的生成评测',
                  '以下只列出已经完成全部预定训练和生成的配置。原生 vLLM 四轮贪心生成，'
                  'CRG 取严格 pass@1，TRACE 按任务评分，均为百分制。即时 A 为刚学完各任务的对角线均值，终点 P 为末行均值。'
                  '旧项净降 F 排除最后一项。学习增量对第二项起的每项计算刚学完减去学习前的分差，再取均值。'
                  '下降量、回升量对逐题即时与终点的差分别取正部和负部的绝对值，再按任务等权平均，两者之差为 A−P。'
                  '混合训练只评终点。各列用未舍入数值计算。',
                  'CRG 使用原生补齐训练。TRACE 主表采用独立序列的变长注意力，保留训练顺序、监督 token 和优化器更新边界。'
                  'TRACE 原生补齐复核单列。两种 TRACE 路径的微批、注意力内核及浮点归约有差异。'
                  'Multi-depth Fisher、混合训练与历史 InfLoRA 的训练机器和本次实验不同，均在本机按相同推理协议计分。'
                  'CRG 的历史 InfLoRA 8 与 InfLoRA 8 加历史响应正则为补充参照。'
                  f'[全部结果和来源]({LINK}/README.md)']
        if (r.OUT/'comparison.pdf').is_file():
            parts.append(f'[两个基准的即时得分、保留贡献与终点得分对照图]({LINK}/comparison.pdf) · '
                         f'[相对同机 InfLoRA 8 的分差]({LINK}/comparison.csv)')
        parts.extend(scores(k,arms) for k,arms in checked.items())
        parts.append(effects(checked).rstrip())
    return r.combine(*parts)


def replace(text,content):
    r.require(text.count(BEGIN)==text.count(END)==1 and text.index(BEGIN)<text.index(END),
              'Expected a unique numerical section before section 5')
    return text.split(BEGIN)[0]+BEGIN+'\n\n'+content.strip()+'\n\n'+END+text.split(END)[1]


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    option=parser.add_mutually_exclusive_group(required=True)
    option.add_argument('--write',action='store_true')
    option.add_argument('--check',action='store_true')
    parser.add_argument('--complete',action='store_true')
    args=parser.parse_args()
    paper=r.l.REPO/'paper.md'
    text=paper.read_text()
    checked=r.collect(strict=args.complete)
    r.render(checked,check=True)
    proposal=replace(text,body(checked))
    if args.write:
        paper.write_text(proposal)
    else:
        r.require(text==proposal,'Paper §4.21 differs from the audited records')
