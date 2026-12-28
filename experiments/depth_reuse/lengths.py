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
