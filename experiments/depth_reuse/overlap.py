"""Track the same score thresholds at task acquisition and at the endpoint."""
from statistics import fmean

import numpy as np

from experiments.long_training_retention.catalog import require
from . import analysis as a, scores as s

PARTS = ('common_gap', 'survived_gap', 'later_gap')


def _terms(x, p, y, q):
    """At any threshold z, the two immediate scores both pass, only one passes, or neither."""
    require(x.shape == y.shape == p.shape == q.shape and x.ndim == 1 and
            all(np.all((0 <= v) & (v <= 100)) for v in (x, p, y, q)), 'Invalid paired scores')
    c = np.minimum(x, y)
    kept_x, kept_y = np.minimum(c, p), np.minimum(c, q)
    ex = np.minimum(x, p) - kept_x
    ey = np.minimum(y, q) - kept_y
    later_x, later_y = np.maximum(p-x, 0.), np.maximum(q-y, 0.)
    require(np.allclose(p, kept_x+ex+later_x, atol=1.e-10, rtol=0.) and
            np.allclose(q, kept_y+ey+later_y, atol=1.e-10, rtol=0.), 'Unmatched endpoint contributions')
    return dict(common=c, kept_left=kept_x, kept_right=kept_y,
                edge_left=x-c, edge_right=y-c, survived_left=ex, survived_right=ey,
                later_left=later_x, later_right=later_y, A=x-y, P=p-q,
                common_gap=kept_x-kept_y, survived_gap=ex-ey, later_gap=later_x-later_y)


def split(left, right, *, draws=0):
    """Equal task means. At the final task acquisition coincides with the endpoint."""
    g, n, complete = a.indexed(left)
    h, m, other = a.indexed(right)
    require(n == m and complete and other and
            all(row.get('method') not in s.intervention.MODES for group in (left, right) for row in group)
            and all(g[t][key] == h[t][key] for t in g for key in a.PAIRED),
            'Need matched, complete training trajectories')
    rows = []
    columns = (*PARTS, 'P')
    sample = np.zeros((draws, len(columns)))
    for j in range(1, n+1):
        vectors = [np.asarray(r['values'], dtype=np.float64) for r in (g[j,j], g[n,j], h[j,j], h[n,j])]
        terms = _terms(*vectors)
        avg = {k:float(v.mean()) for k,v in terms.items()}
        rows.append(dict(position=j, task=g[j,j]['task'], rows=len(vectors[0]), **avg))
        if draws:
            rng = np.random.default_rng(1009*a.SEED+j)
            data = np.column_stack([terms[k] for k in columns])
            sample += a.cluster_means(data, g[j,j]['cluster'], rng, draws)
    def mean(items):
        return {k:fmean(row[k] for row in items) for k in terms}
    ci = {key:tuple(np.quantile(sample[:,i]/n, [.025,.975])) for i,key in enumerate(columns)} if draws else {}
    return dict(tasks=rows, avg=mean(rows), old=mean(rows[:-1]), ci=ci)


def comparisons(arms):
    result = {}
    for candidate in ('ours', *s.EXTRA):
        if candidate not in arms:
            continue
        for ref in ('inflora', 'r10', 'fisher', 'lora', 'tied', 'pooled', *s.SUPPLEMENT):
            if ref not in arms:
                continue
            draws = a.DRAWS if (candidate,ref) == ('ours','inflora') else 0
            result[candidate,ref] = split(arms[candidate]['cells'], arms[ref]['cells'], draws=draws)
    return result


def switches(left, right, disabled):
    """Signed on-minus-off terms in the common part of the paired gap."""
    grid, n, _ = a.indexed(left)
    ref, _, _ = a.indexed(right)
    off, _, _ = a.indexed(disabled, diagnostic=True)
    group = split(left, right)
    a.intervention(left, disabled, 'current-off')
    rows = []
    for j in range(1, n):
        c = np.minimum(grid[j,j]['values'], ref[j,j]['values'])
        def retained(record, k):
            return float(np.minimum(c, record[k,j]['values']).mean())
        prev = 0.
        for k in range(j+1, n+1):
            on, without, static = (retained(g, k) for g in (grid, off, ref))
            gap = on-static
            rows.append(dict(stage=k, current=grid[k,k]['task'], position=j, task=grid[j,j]['task'],
                             on=on, off=without, static=static, delta=on-without,
                             residual=without-static-prev))
            prev = gap
        require(abs(prev-group['tasks'][j-1]['common_gap']) < 1.e-9, 'Mismatched reference')
    return rows


def files(arms):
    from .report import to_csv
    results = comparisons(arms)
    main = results['ours','inflora']
    aggregate, tasks = [], []
    for (x,y), out in results.items():
        aggregate.extend(dict(candidate=x, reference=y, scope=k, **out[k]) for k in ('avg','old'))
        tasks.extend(dict(candidate=x, reference=y, **item) for item in out['tasks'])
    block = {'overlap.csv':to_csv(aggregate), 'overlap-tasks.csv':to_csv(tasks)}
    states = []
    if 'current-off' in arms:
        states = switches(*(arms[m]['cells'] for m in ('ours','inflora','current-off')))
        block['overlap-switches.csv'] = to_csv(states)
    block['overlap.md'] = page(results, main, states, arms['ours']['tag'])
    return block


def page(results, main, states, tag):
    from .report import num, combine, table
    parts = [
        '# 刚学完时双方都有的得分，多少在终点仍可见',
        '[本组结果](README.md) · [图](figures/overlap.pdf) · [全部方法与旧任务均分](overlap.csv) · '
        '[逐任务数据](overlap-tasks.csv) · [计算代码](../../overlap.py)',
        '事后逐题分解。主比较为逐轮复用减同机 InfLoRA 8，任务等权。每题各方法有一个即时分和一个终点分。'
        'CRG 按答对与否分组。TRACE 兼有连续分，按 0 到 100 的分数阈值计算各段长度。'
        '例如即时分别得 80 和 65，终点分别得 50 和 90。双方都达到的 65 分在终点分别剩 50 和 65，'
        '第一种方法独有的 15 分在终点剩 0，第二种方法又增加 25 分。终点差为 −15 + 0 − 25 = −40。',
        '设同一题的两个即时分为 $a,b$，共同部分 $c=\\min(a,b)$。对即时分为 $a$、终点分为 $p$ 的一方，',
        r'$$p=\underbrace{\min(c,p)}_{\text{common}}+'
        r'\underbrace{\min(a,p)-\min(c,p)}_{\text{exclusive}}+'
        r'\underbrace{\max(p-a,0)}_{\text{later}}.$$',
        '双方对应项相减得到共同分差、独有分差和后增分差。三者以未舍入值相加为终点差。'
        '独有指即时领先的部分在终点仍达到的分数。后增指终点超过自己即时分的部分，双方都可能获得。'
        '两次都有得分不保证中途一直保留。连续分的交集只说明超过同一阈值，无法确认文本或知识相同。',
        '## 逐轮复用与同机 InfLoRA 8',
        '下列差值为百分点。[配对区间](paired.md)在每项内重抽提示簇 10,000 次，固定任务集合与训练轨迹。'
        '只反映开发题抽样，不含训练种子、顺序或多重比较校正。']
    v = main['avg']
    cols = ('kept', 'survived', 'later')
    head = ['共同部分','独有部分','后续新增','终点']
    parts.append(table(['终点构成','逐轮复用','InfLoRA 8','差','95% 区间'], [
        [label, *[num(v[f'{col}_{side}'] if col else sum(v[f'{t}_{side}'] for t in cols))
                  for side in ('left','right')], num(v[k],True),
         '['+', '.join(num(a,True) for a in main['ci'][k])+']']
        for label,col,k in zip(head, (*cols,None), (*PARTS,'P'), strict=True)]))
    if tag == 'ouro-crg':
        require(all(t['rows']==256 for t in main['tasks']) and len(main['tasks'])==10, 'Changed CRG panel')
        def counts(row, n):
            return [round(row[k]*n/100) for k in ('common','kept_left','kept_right','edge_left','survived_left',
                                                      'edge_right','survived_right','later_left','later_right','P')]
        parts.extend(['**按答对题数核对**　每格按逐轮复用 / InfLoRA 8 排列。独有列按即时 → 终点排列。'
                      '各任务均为 256 题，末行合计 2,560 题。',
            table(['任务','即时都对','其中终点对','复用独有','静态独有','后增','终点差'],
                  [[name,c,f'{u} / {w}',f'{a} → {b}',f'{d} → {e}',f'{f} / {g}',f'{p:+d}']
                   for name,(c,u,w,a,b,d,e,f,g,p) in
                   ([(z['task'],counts(z,256)) for z in main['tasks']]+[('总计',counts(v,2560))])])])
    parts.extend(['**逐任务分数**　即时差是两种方法刚学完的分数之差。末任务即时即为终点。旧任务均值排除了末任务。',
        table(['任务','即时差','共同分差','独有分差','后增分差','终点差'],
              [[name,*[num(t[k],True) for k in ('A',*PARTS,'P')]]
               for name,t in ([(z['task'],z) for z in main['tasks']]+[('旧任务均值',main['old']),('全体均值',v)])])])
    if states:
        rows = []
        for t in main['tasks']:
            deltas = [r for r in states if r['position']==t['position']]
            effect, rest = (sum(row[k] for row in deltas) for k in ('delta','residual'))
            require(abs(t['common_gap']-effect-rest)<1.e-9, 'Common terms do not telescope')
            rows.append((t['task'],effect,rest,t['common_gap']))
        rows.append(('全体均值',*[fmean(row[k] for row in rows) for k in range(1,4)]))
        parts.extend(['## 在共同部分上切换本期额外分支',
            '按各任务即时的 $c$ 固定范围。之后每个阶段，先在同一检查点仅切换本阶段的额外分支，'
            '比较开启和关闭时两份 $\\min(c,p)$。把历次开关差相加，再加其余变化，等于与静态方法的终点共同分差。'
            '其余变化含共享分支、此前训练的影响及静态方法的同步变化。每次关闭都保留先前任务的额外分支。'
            '累加值不能预测从未训练额外分支的效果。[逐次开关](overlap-switches.csv) · [完整干预](interventions.md)',
            table(['任务','开关差累加','其余变化','共同分差'],
                  [[task,*[num(x,True) for x in row]] for task,*row in rows])])
    parts.extend(['## 其他配对与追加训练',
        '表内差值均为左侧方法减对照。Fisher 和历史 InfLoRA 8 在另一台机器上训练。'
        '逐步约束、补空间、仅末轮的训练在原开发结果已知后增加。完整来源见[成本与核验](training.md)。',
        table(['方法','对照','即时差','共同分差','独有分差','后增分差','终点差'],
           [[s.NAMES[m],s.NAMES[ref],*[num(d['avg'][k],True) for k in ('A',*PARTS,'P')]]
            for (m,ref),d in results.items()])])
    return combine(*parts)
