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


def joint_exit(x,y,tasks,other):
    """Partition the final score gap by the two answers at each task's own exit."""
    require(x.shape==y.shape and x.ndim==3 and x.shape[:2]==(10,10) and x.shape[-1]>0
            and len(tasks)==10 and all(np.isin(z,[0,1]).all() for z in (x,y)), 'Unpaired scores')
    rows=[]
    for j,name in enumerate(tasks):
        a,b=x[j,j]==1,y[j,j]==1
        groups={'both':a&b,'lgr_only':a&~b,'other_only':~a&b,'neither':~a&~b}
        if j==9:
            groups={'last':np.ones_like(a)}
        for group,mask in groups.items():
            first,second=(int(z[-1,j,mask].sum()) for z in (x,y))
            rows.append(dict(other=other,j=j+1,task=name,group=group,n=int(mask.sum()),
                             lgr_correct=first,other_correct=second,gap=first-second))
    require(sum(r['n'] for r in rows)==x[-1].size
            and sum(r['gap'] for r in rows)==int(x[-1].sum())-int(y[-1].sum()),
            'Groups do not account for the full score difference')
    return rows


def shared_section(output,panels,tasks):
    from .report import label,save,table
    values,items=[],[]
    for name,y in panels.items():
        if name in ('stream-loop','mixed') or name.startswith('fork-'):
            continue
        pairs=joint_exit(panels['stream-loop'],y,tasks,name)
        items.extend(pairs)
        both=[r for r in pairs if r['group']=='both']
        counts=[sum(r[k] for r in both) for k in ('n','lgr_correct','other_correct')]
        gaps=[sum(r['gap'] for r in pairs if r['group']==g)
              for g in ('both','lgr_only','other_only','neither','last')]
        values.append([label(name),*counts,*[f'{n:+d}' for n in (*gaps,sum(gaps))]])
    if not values:
        return []
    save(output/'shared-answers.csv',items)
    return ['## 两种方法刚学完时都答对的题',
            '对每个对照分别给前九项的每道题分组。前三个数字依次为双方刚学完时都答对的题数，'
            '以及其中 LGR、对照在终点仍答对的题数。接下来五列均为各组终点答对数之差，LGR 减对照。'
            '第十项没有后续训练，单列后计入十项总差。',
            table(['对照','共同答对','LGR 保留','对照保留','共同答对组','仅 LGR 答对组','仅对照答对组',
                   '都错组','第十项','十项总差'],values),
            '分组只看任务刚学完时的结果，允许中途失答再恢复。各行的题目集合随对照改变。'
            '这是观察到两种方法训练结果后的描述性分解，不能将分组视为随机干预。'
            '总差乘以 100 / 2,560 得终点分差的百分点数。[逐任务题数与分差](shared-answers.csv)']


def render(output, archive, panels, records=None):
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
    if 'stream-loop' in panels:
        doc.extend(shared_section(output,panels,archive['stream-loop']['tasks']))
        if records is not None:
            from .error_patterns import section
            doc.extend(section(records,output,archive))
    text(output/'retention.md',doc)
    return '[旧题失答、恢复与格式](retention.md)'
