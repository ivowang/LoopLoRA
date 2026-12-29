"""Paired contribution of each observed length-limit pattern to a TRACE score gap."""
from math import fsum, isclose
from statistics import median

from experiments.long_training_retention.catalog import require
from . import analysis as a

CASES = ('00','10','01','11')


def account(left,right):
    """All seen cells. Keep the full denominator even when a stratum is empty."""
    lhs,n,x = a.indexed(left)
    rhs,m,y = a.indexed(right)
    require(x and y and n==m==8 and set(lhs)==set(rhs),'Mismatched TRACE stages')
    groups = []
    for (i,j), u in lhs.items():
        v = rhs[i,j]
        require(all(u[k]==v[k] for k in a.PAIRED|{'cap','item_ids','rows'}),
                'Unpaired decoder or prompts')
        if i<j:
            continue
        rows=u['rows']
        require(len(u['tokens'])==len(v['tokens'])==len(u['values'])==rows,'Changed row counts')
        parts = {k:[] for k in CASES}
        for c,d,p,q in zip(u['length'],v['length'],u['values'],v['values'],strict=True):
            require(c in (0,1) and d in (0,1),'Invalid finish reason')
            parts[f'{int(c)}{int(d)}'].append(p-q)
        diff = 100*(u['score']-v['score'])
        counts = {'n'+k:len(g) for k,g in parts.items()}
        deltas = {'delta'+k:fsum(g)/rows for k,g in parts.items()}
        require(sum(counts.values())==rows and isclose(fsum(deltas.values()),diff,abs_tol=1.e-9),
                'Length categories do not reconcile')
        groups.append(dict(stage=i,task=u['task'],position=j,rows=rows,cap=u['cap'],
                           score_left=100*u['score'],score_right=100*v['score'],gap=diff,
                           token_left=median(u['tokens']),token_right=median(v['tokens']),**counts,**deltas))
    return groups


def page(rows):
    from .report import table,num,combine
    meeting = [q for q in rows if q['task']=='MeetingBank']
    require(len(meeting)==6 and all(q['position']==3 and q['cap']==192 for q in meeting),
            'Unexpected MeetingBank panel')
    def row(q,overall):
        scores=[num(q['score_left']),num(q['score_right']),num(q['gap'],True)]
        contrib = [f"{q['n'+c]} / {num(q['delta'+c],True)}" for c in CASES]
        return [q['task'] if overall else q['stage'],*scores,
                f"{q['token_left']:g} / {q['token_right']:g}",*contrib]
    head=['复用','静态','总差','输出 token 中位数','皆未达','仅复用达','仅静态达','都达到']
    return combine('# TRACE · 生成长度与终点分差',
        '[本组汇总](README.md) · [全部已见任务和阶段 CSV](lengths.csv) · [逐题得失](tasks.md)',
        '同一道题比较逐轮复用与同机 InfLoRA 8，沿用原始指标。按两份生成记录中是否因达到长度上限而停止分成四组。'
        '输出长度按复用 / 静态列出。后四列为题数 / 对总分差的贡献。贡献为组内逐题分差之和除以该任务全部题数。'
        '总差为复用减静态，等于四项贡献之和。分组依赖模型生成，无法推断提高解码上限会改变多少分。',
        '## MeetingBank 逐阶段',
        '在去补齐训练的两条轨迹中，按终点分差事后选取 MeetingBank。共 256 题，解码上限为 192 个 token。'
        '第 3 项学习 MeetingBank，第 4 项学习 Py150。后续分数使用相同提示与解码设置。',
        table(['阶段',*head],[row(q,False) for q in meeting]),
        '## 所有任务的最终分差',
        table(['任务',*head],[row(q,True) for q in rows if q['stage']==8]))


TYPES = ('eos', 'cap', 'regular')


def meeting(arm, left, right):
    """Separate first-token EOS from length-limit termination, at fixed paired prompts."""
    terms = [r for r in account(left,right) if r['task']=='MeetingBank']
    lhs, rhs = (a.indexed(rows)[0] for rows in (left,right))
    groups = []
    for r in terms:
        k, j, n = r['stage'], r['position'], r['rows']
        x, y = lhs[k,j], rhs[k,j]
        require(j==3 and n==256 and r['cap']==192 and x['method']==arm and y['method']=='inflora',
                'Expected the paired MeetingBank panel')
        parts = {t:[] for t in TYPES}
        for idx in range(n):
            for obs in (x,y):
                if obs['tokens'][idx]==1:
                    require(obs['length'][idx]==0 and obs['values'][idx]==0., 'Invalid single EOS response')
            group = ('eos' if min(x['tokens'][idx],y['tokens'][idx])==1 else
                     'cap' if x['length'][idx] or y['length'][idx] else 'regular')
            parts[group].append(x['values'][idx]-y['values'][idx])
        require(isclose(fsum(fsum(v) for v in parts.values())/n,r['gap'],abs_tol=1.e-9),
                'Unmatched EOS terms')
        groups.append(dict(arm=arm,stage=k,score=r['score_left'],static=r['score_right'],median=r['token_left'],
                           immediate=x['tokens'].count(1), capped=sum(x['length']), gap=r['gap'],
                           **{'n_'+t:len(v) for t,v in parts.items()},
                           **{'delta_'+t:fsum(v)/n for t,v in parts.items()}))
    require([r['stage'] for r in groups]==list(range(3,9)),'Missing stage')
    return groups


def meeting_table(arms):
    from .report import table, combine, num, to_csv
    from .scores import NAMES
    measurements=[]
    summary=[]
    for arm,run in arms.items():
        if arm not in ('lora','inflora','r10','tied','pooled','ours','fisher','orthogonal','last-call'):
            continue
        seq = meeting(arm,run['cells'],arms['inflora']['cells'])
        measurements.extend(seq)
        summary.append([NAMES[arm],*[f"{num(z['score'])} / {z['median']:g} / {z['immediate']}" for z in seq]])
    return to_csv(measurements), combine(
        '## MeetingBank 在各条训练轨迹中的生成长度',
        '第 3 项学习 MeetingBank。下表按顺序给出每阶段的 **得分 / 输出 token 中位数 / 首个 token 即 EOS 的题数**。'
        '每格分母为相同的 256 题，长度计入 EOS。末轮补测第 7 阶段的结果可见后增加这一核对。'
        '空格或其他短回答不计入首步停止。',
        table(['方法','3 · MeetingBank','4 · Py150','5 · ScienceQA','6 · NumGLUE-cm','7 · NumGLUE-ds','8 · 20Minuten'],summary),
        '下表按和同机 InfLoRA 8 的配对结果分解终点差。先取任一侧首步停止的题，再从剩余题中取任一侧因长度上限停止的题。'
        '其余题形成第三组。恰好在第 192 个 token 生成 EOS 计为正常停止。每列给出题数与对全部 256 题平均分差的贡献。按实际生成分组无法估计改变停止条件后的表现。'
        '[全部阶段的数量和分差](meetingbank.csv)',
        table(['方法','终点差','首步停止','因长度上限停止','其余'],
              [[NAMES[z['arm']],num(z['gap'],True),
                *[f"{z['n_'+t]} / {num(z['delta_'+t],True)}" for t in TYPES]]
               for z in measurements if z['stage']==8]))
