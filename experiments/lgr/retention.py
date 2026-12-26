"""Account for every previously correct answer at task boundaries, including recoveries."""
import numpy as np

from .metrics import require


def decompose(data, x, scope):
    require(scope in ('stream','fork'), 'Only matched old tasks have before and after states')
    end = 8 if scope=='fork' else 9
    cells = {(c['k']-1,c['position']-1):c for c in data['cells']}
    rows = []
    for j in range(end):
        begin = 7 if scope=='fork' else j
        first, last = (cells[k,j] for k in (begin,end))
        path = x[begin:end+1,j]
        require(np.isin(path,[0.,1.]).all(), 'Missing generation history')
        entry, exit_ok = path[0]==1, path[-1]==1
        lost = entry & ~exit_ok
        ever = entry & (path==0).any(axis=0)
        capped = np.asarray(last['length'])==1
        valid = np.asarray(last['valid'])==1
        same = np.asarray(first['tokens'])==np.asarray(last['tokens'])
        r = dict(scope=scope,method=data['method'],j=j+1,task=data['tasks'][j],
                 start=int(entry.sum()),always=int((entry & ~ever).sum()),ever_lost=int(ever.sum()),
                 back=int((ever & exit_ok).sum()),lost=int(lost.sum()),won=int((~entry & exit_ok).sum()),
                 capped=int((lost & capped).sum()),invalid_uncapped=int((lost & ~valid & ~capped).sum()),
                 valid_uncapped=int((lost & valid & ~capped).sum()),
                 same_tokens=int((lost & valid & ~capped & same).sum()))
        require(r['start']==r['always']+r['back']+r['lost']
                and r['ever_lost']==r['back']+r['lost']
                and r['lost']==r['capped']+r['invalid_uncapped']+r['valid_uncapped']
                and exit_ok.sum()==r['start']+r['won']-r['lost'], 'Lost answers do not balance')
        rows.append(r)
    return rows


def render(output, archive, panels):
    from .report import label, save, table, text
    all_rows, totals = [], []
    doc = ['# 旧题的失答、恢复和输出格式','[结果入口](README.md) · [逐项明细](retention-tasks.csv) · [汇总](retention.csv)',
           '以起点答对的题为分母。全程正确、曾错后恢复、终点失答三项之和等于起点答对数。'
           '只观测各任务训练结束后的模型。新答对指起点答错、终点答对的题。',
           '失答按终点输出依次分为达到长度上限时停止、正常停止但格式不符、正常停止且格式有效。'
           '等长列仅计最后一类中生成 token 数与起点相同的题。有效格式不保证答案正确。']
    for scope in ('fork','stream'):
        fork = scope=='fork'
        methods = [n for n in panels if (n.startswith('fork-') if fork else
                   not n.startswith('fork-') and n!='mixed')]
        if fork:
            methods += ['inflora']
        if not methods:
            continue
        rows = []
        keys = ('start','always','back','lost','won','capped','invalid_uncapped','valid_uncapped','same_tokens')
        for name in methods:
            per_task = decompose(archive[name],panels[name],scope)
            all_rows.extend(per_task)
            counts = {k:sum(x[k] for x in per_task) for k in (*keys,'ever_lost')}
            totals.append(dict(scope=scope,method=name,**counts))
            rows.append([label(name),*[counts[k] for k in keys]])
        doc += ['## 从第八至第九项，固定前八项' if fork else '## 从每项刚学完至第十项结束，统计前九项',
                table(['方法','起点答对','全程正确','曾错后恢复','失答','新答对','长度停止','格式不符','有效格式','等长'],rows)]
    save(output/'retention-tasks.csv',all_rows)
    save(output/'retention.csv',totals)
    text(output/'retention.md',doc)
    return '[旧题失答、恢复与格式](retention.md)'
