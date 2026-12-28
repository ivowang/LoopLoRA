"""Recover all loop marginal effects at two post-hoc checkpoints from paired scores."""
from math import factorial, fsum, isclose, isfinite
from statistics import fmean

from . import scores as s, ledger as l

CASES={'crg':(8,3),'trace':(4,3)}
PAIRING=('tag','budget','seed','depth','schedule','k','task','position','ids','item_ids','cluster',
         'prompts','hardware','decoder','cap','engine','rows')
OUTCOME=('projection_sha256','texts','tokens','length','valid','values','trim','rows_sha256','score')


def bits(mask):
    l.require(type(mask) is int and 0<=mask<16,'Expected four binary calls')
    return f'{mask:04b}'[::-1]


def effects(scores):
    """Exact Shapley values plus the two extremal orders of entry."""
    l.require(scores.keys()==set(range(16)) and all(isfinite(v) for v in scores.values()),
              'Expected all 16 subsets')
    rows=[]
    for i in range(4):
        bit=1<<i
        def term(mask):
            n=mask.bit_count()
            return factorial(n)*factorial(3-n)*(scores[mask|bit]-scores[mask])/24
        val=fsum(term(m) for m in scores if not m & bit)
        rows.append(dict(depth=i+1,share=val,only=scores[bit]-scores[0],last=scores[15]-scores[15-bit]))
    l.require(isclose(fsum(x['share'] for x in rows),scores[15]-scores[0],abs_tol=1.e-10),
              'Marginals do not recover the endpoint difference')
    return rows


def case(key,cells):
    l.require(key in CASES,'Unsupported case')
    tag=l.GROUPS[key][0]
    s.validate(tag,'ours',cells)
    n=len(l.TASKS[tag])
    grid={(x['k'],x['position']):x['score'] for x in cells}
    delta,i,j=min((grid[k,j]-grid[k-1,j],k,j) for k in range(2,n+1) for j in range(1,k))
    l.require(delta<0 and CASES[key]==(i,j),'Changed case selection')
    return i,j


def endpoint(a,b):
    l.require(all(a[k]==b[k] for k in PAIRING+OUTCOME),'Rerun does not match the archived endpoint')


def parents(key,root=l.ROOT):
    original={}
    for method in ('ours','current-off'):
        item=l.load(root/key/f'{method}-scores.json.gz')
        s.verify(key,method,item,root=root)
        original[method]=item['scores']
    data=original['ours']
    k,j=case(key,data['cells'])
    header=dict(tag=data['tag'],key=key,stage=k,affected=j,role='posthoc_depth_effects',
                driver=data['driver'],source=l.sha(l.HERE/'depth_effects.py'),
                weights=data['stages'][k-1]['weights'],factors=data['stages'][k-1]['factors'],
                receipts={m:x['receipt'] for m,x in original.items()})
    references={i:[r for r in original[method]['cells'] if r['k']==k and r['position']<=k]
                for i,method in [(0,'current-off'),(15,'ours')]}
    return header,references


def descriptor(master,mask,token):
    h=dict(tag=master['tag'],budget=256000,depth=4,seed=101,schedule=l.SCHEDULE[master['tag']],
           arm='depth-effects-'+bits(mask),driver=master['driver'])
    change=dict(parent=master['weights'],mask=bits(mask),factors=token)
    info=dict(stage=master['stage'],weights=l.digest(change),signature=l.digest(master),**change)
    return h,info


def check(master,reference,mask,record):
    k=master['stage']
    token=record['factors']
    l.require(s.valid_hash(token) and (mask==15)==(master['factors']==token),'Wrong masked factor receipt')
    header,info=descriptor(master,mask,token)
    cells=record['cells']
    l.require(len(cells)==k and len({x['projection_sha256'] for x in cells})==1,'Wrong number of models')
    for x,r in zip(cells,reference[15],strict=True):
        l.require(all(x[h]==r[h] for h in PAIRING) and x['checkpoint']==l.digest(info)
                  and x['signature']==info['signature'] and x['model']==info['weights']
                  and x['method']==header['arm'],'Changed masked checkpoint or panel')
        n=x['rows']
        l.require(all(len(x[h])==n for h in ('values','tokens','length','trim','valid'))
                  and all(0<=v<=100 for f in ('values','trim') for v in x[f])
                  and isclose(fmean(x['values']),100*x['score'],abs_tol=1.e-9,rel_tol=0.)
                  and set(x['length'])<={0,1} and all(0<t<=x['cap'] for t in x['tokens'])
                  and x['elapsed']>0 and x['calls']>0 and x['peak']>0
                  and all(s.valid_hash(x[h]) for h in ('receipt','sha256','texts','rows_sha256','projection_sha256')),
                  'Changed generated responses')
        if master['key']=='crg':
            l.require(set(x['pass'])<={0,1} and set(x['valid'])<={0,1}
                      and x['values']==x['trim']==[b*100 for b in x['pass']]
                      and all(i<=j for i,j in zip(x['pass'],x['valid'],strict=True)),'Incorrect CRG pass rate')
        else:
            l.require(set(x['valid'])=={-1},'Unexpected TRACE validity field')
        if mask in reference:
            endpoint(x,reference[mask][x['position']-1])
    values=[x['score']*100 for x in cells]
    return dict(mask=bits(mask),new=values[-1],affected=values[master['affected']-1],old=fmean(values[:-1]),
                seen=fmean(values),count=sum(x['rows'] for x in cells),seconds=fsum(x['elapsed'] for x in cells),
                **{x['task']:v for x,v in zip(cells,values,strict=True)})


def check_calls(data):
    a,b=data['0000']['calls'],data['1111']['calls']
    l.require(len(a)==len(b)==4 and all(s.valid_hash(x) and s.valid_hash(y) and x!=y
              for x,y in zip(a,b,strict=True)), 'Indistinguishable loop-specific deployments')
    for label,value in data.items():
        l.require(value['calls']==[b[i] if digit=='1' else a[i] for i,digit in enumerate(label)],
                  'Deployed loop differs from its matching endpoint')


def verify(key,record,root=l.ROOT):
    head,ref=parents(key,root)
    data=record['subsets']
    l.require(record['header']==head and data.keys()=={bits(i) for i in range(16)}
              and len({x['factors'] for x in data.values()})==16
              and len({v['receipt'] for x in data.values() for v in x['cells']})==16*head['stage']
              and len({x['cells'][0]['projection_sha256'] for x in data.values()})==16,
              'Incomplete masks or duplicate models')
    check_calls(data)
    scores=[check(head,ref,i,data[bits(i)]) for i in range(16)]
    names=[x['task'] for x in ref[15]]+['old','seen']
    rows=[]
    for name in names:
        v={i:x[name] for i,x in enumerate(scores)}
        rows.extend(dict(task=name,off=v[0],on=v[15],**r) for r in effects(v))
    return scores,rows


def archive(key,record):
    verify(key,record)
    l.store(l.ROOT/key/'depth-effects.json.gz',record)


def ordered(scores):
    return {f'step-{i+1}':{'subset/'+h:v for h,v in row.items() if h not in ('mask','count','seconds')}
            for i,row in enumerate(scores)}


def series(key,root=l.ROOT):
    record=l.load(root/key/'depth-effects.json.gz')
    scores,_=verify(key,record,root)
    return ordered(scores),l.digest(record)


def tracked(key,root=l.ROOT):
    record=l.load(root/key/'depth-effects.json.gz')
    scored=verify(key,record,root)
    h=l.digest(ordered(scored[0]))
    cfg=dict(project='loora',cohort=key,tag=l.GROUPS[key][0],arm='depth-effects',budget=256000,
             seed=101,depth=4,series=h,binding=l.digest(record),role='posthoc_depth_effects')
    n=CASES[key][0]+4
    expected=dict(name=f'depth-reuse-eval-{key}-depth-effects-256k',project='loora',state='FINISHED',
                  signature=l.digest(cfg),series=h,metrics=n,scalars=n*16)
    l.require(l.read(root/key/'tracking/depth-effects.json')==expected,'Unmatched depth-effect series')
    return scored


def page(key,result):
    from .report import combine,table,num
    grid, attribution=result
    k,j=CASES[key]
    tag=l.GROUPS[key][0]
    names=list(l.TASKS[tag][:k])
    labels={'seen':'已见项均分','old':'旧项均分'}
    def get(name):
        return [x for x in attribution if x['task']==name]
    score_table=[]
    for name in [*names,'old','seen']:
        line=get(name)
        score_table.append([labels.get(name,name),num(line[0]['off']),num(line[0]['on']),
                            num(line[0]['on']-line[0]['off'],True),*[num(x['share'],True) for x in line]])
    desc=['## 每次调用的两种边际效应',
          '只开取只启用该轮减全部关闭。最后开取全部开启减只关该轮。正值表示启用该轮后分数提高。']
    for name in [names[k-1],names[j-1],'old']:
        desc += [f'### {labels.get(name,name)}',
                 table(['轮次','只开','最后开','顺序平均'],
                       [[x['depth'],*[num(x[h],True) for h in ('only','last','share')]] for x in get(name)])]
    return combine('# 四轮分别开关本阶段的新增分支',
        '[测量定义](../../../../docs/studies/depth-reuse/depth-effects.md) · [同一检查点的整支开关](interventions.md) · '
        '[开关组合 CSV](depth-subsets.csv) · [全部效应 CSV](depth-effects.csv) · '
        f'[逐题结果](../../records/{key}/depth-effects.json.gz) · '
        f'[SwanLab 核验](../../records/{key}/tracking/depth-effects.json)',
        f"事后选择旧任务单次降幅最大的第 {k} 阶段。当前任务为 {names[k-1]}，对应的旧任务为 {names[j-1]}。"
        '除当前任务的额外秩 2 分支外全部权重保持不变。下表只改变该分支在哪几轮开启。'
        '所有任务共用同一组开关。四轮始终都执行。两端逐题复现上次开关实验的生成。'
        f"共 {sum(x['count'] for x in grid):,} 题次，生成计时 {fsum(x['seconds'] for x in grid)/60:.2f} 分钟。",
        '## 按全部加入顺序平均的贡献',
        '以四轮的 24 种加入顺序平均边际变化。四列之和为全开减全关，按未舍入分数核对。'
        '分数为百分制。对交互的分摊取决于所用定义，模型内部实际计算顺序没有改变。',
        table(['任务','全关','全开','差值','第 1 轮','第 2 轮','第 3 轮','第 4 轮'],score_table),
        '## 全部 16 组',
        '开关从左至右为第 1 至第 4 轮，1 表示开启。阶段和任务由原结果选择。这里没有挑选子集作为新的主结果。',
        table(['开关',*names,'旧项','已见项'],[['`'+x['mask']+'`',*[num(x[t]) for t in names],num(x['old']),num(x['seen'])]
                                           for x in grid]),*desc)
