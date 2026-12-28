"""Recompute response-metric angles from sealed scalar and 2x2 statistics."""
from math import isfinite, fsum, sqrt
from statistics import median

from . import forecast_report as f, ledger as l

PANELS = ('cal','panel')
FIELDS = ('ratio','median','neg','unit_sum','opt','actual','shared')


def spec(key,arm,root=l.ROOT):
    l.require((key,arm) in (('trace','ours'),('crg','ours'),('crg','projected')),
              'Unspecified alignment measurement')
    return l.GROUPS[key][0], root/key/f'alignment-{arm}.json.gz'


def symmetric(g):
    l.require(len(g)==2 and all(len(row)==2 and all(isfinite(x) for x in row) for row in g)
              and abs(g[0][1]-g[1][0])<=1.e-10*(1.+abs(g[0][1])), 'Invalid rank-two matrix')
    a,b,c = g[0][0],.5*(g[0][1]+g[1][0]),g[1][1]
    l.require(min(a,c)>=0 and b*b<=(1.+1.e-8)*a*c+1.e-20,'Non-positive Gram matrix')
    return a,b,c


def fit(raw,stats,ridge,expected=None):
    """Traces for two-dimensional symmetric matrices in the frozen FP32 row basis."""
    l.require((stats['shared'],stats['extra'])==(8,2) and ridge>0 and isfinite(ridge),
              'Unexpected metric or rank')
    def restrict(mat):
        return [row[8:] for row in mat[8:]]
    v = stats['input']
    q = [[fsum(g[i+8][j+8] for g in v)+ridge*raw['rows'][i][j] for j in range(2)] for i in range(2)]
    symmetric(raw['rows'])
    u,z,w = symmetric(q)
    det = u*w-z*z
    l.require(det>0,'Singular metric')
    a,b,c = symmetric(raw['norm'])
    unit = sqrt(max(0.,fsum([a*w,-2*b*z,c*u])/det))
    m,t,n = symmetric(restrict(stats['output']))
    cost = fsum([u*m,2*z*t,w*n])
    l.require(cost>=0. and isfinite(cost) and isfinite(unit),'Invalid norm')
    opt = unit*sqrt(cost)
    actual,shared = raw['actual'],raw['shared']
    l.require(isfinite(actual) and isfinite(shared) and abs(actual)<=opt*(1+1.e-7),
              'Invalid response-metric alignment')
    err = abs(unit/expected-1.) if expected else None
    if expected is not None:
        l.require(expected>0 and err<=5.e-4, f'Failed to recover calibration gain, got {unit} vs {expected}')
    return dict(cost=cost,unit=unit,opt=opt,actual=actual,shared=shared,
                cos=actual/opt if opt else None, error=err)


def summarize(rows):
    values = [x['cos'] for x in rows if x['cos'] is not None]
    errors = [x['error'] for x in rows if x['error'] is not None]
    s = {k:fsum(x[k] for x in rows) for k in ('opt','actual','shared')}
    l.require(values and s['opt']>0,'No nonzero slope')
    return dict(**s,ratio=s['actual']/s['opt'],median=median(values),defined=len(values),
                neg=sum(v<0 for v in values),unit_sum=fsum(x['unit'] for x in rows),
                error=max(errors) if errors else None)


def parents(key,arm,root=l.ROOT):
    from . import audit
    tag,_ = spec(key,arm,root)
    tape = l.load(root/key/f'{arm}-training.json.gz')
    grams = l.load(root/key/f'{arm}-response.json.gz')
    l.verify(key,arm,tape)
    audit.responses(tape,grams)
    return tape,grams,f.design(tag)


def header(k,item,tape):
    stage = tape['stages'][k-1]
    l.require(l.digest(item['cal'])==stage['calibration'] and set(item['cal']).isdisjoint(item['panel']),
              'Changed calibration samples or panel leakage')
    return dict(stage=k,task=item['task'],source=l.sha(l.HERE/'alignment.py'),signature=stage['signature'],
                previous=tape['stages'][k-2]['weights'],current=stage['weights'],
                ids={m:l.digest(item[m]) for m in PANELS},rows={m:len(item[m]) for m in PANELS},
                tokens=dict(cal=item['calibration_tokens'],panel=sum(item['tokens'])))


def check_stage(rec,k,tape,grams,item):
    head = header(k,item,tape)
    l.require(rec.keys()==head.keys()|set(PANELS) and all(rec[key]==v for key,v in head.items()),
              'Changed alignment source, model, stage or panel')
    groups, details = [], []
    for field in PANELS:
        sub=rec[field]
        l.require(sub['stats'].keys()==l.PROJECTIONS and 0.<sub['seconds']<float('inf'),
                  'Missing gradient measurements')
        ids = dict(stage=k,task=item['task'],panel=field)
        rows = []
        for name in sorted(l.PROJECTIONS):
            raw=sub['stats'][name]
            l.require(raw['rows']==rec['cal']['stats'][name]['rows'],'Changed input directions')
            info=tape['stages'][k-1]['opened']['branch'][name]
            row=fit(raw,grams[k-2]['stats'][name],info['ridge'],info['predicted_gain'] if field=='cal' else None)
            rows.append(row)
            details.append(dict(**ids,layer=name,**row))
        groups.append(dict(**ids,**summarize(rows),rows=head['rows'][field],tokens=head['tokens'][field],
                           seconds=sub['seconds']))
    return groups,details


def verify(key,arm,records,root=l.ROOT):
    tape,grams,design=parents(key,arm,root)
    l.require(len(records)+1==len(design)==len(tape['stages']),'Missing task switches')
    groups, details=[],[]
    for k,rec in enumerate(records,2):
        a,b=check_stage(rec,k,tape,grams,design[k-1])
        groups.extend(a)
        details.extend(b)
    return groups,details


def archive(key,arm,records):
    verify(key,arm,records)
    l.store(spec(key,arm)[1],records)


def series(key,arm,root=l.ROOT):
    label=arm.removeprefix('alignment-')
    tag,path=spec(key,label,root)
    records=l.load(path)
    groups,_=verify(key,label,records,root)
    return points_by_stage(tag,groups),l.digest(records)


def points_by_stage(tag,groups):
    result={}
    for item in groups:
        row=result.setdefault(f"step-{l.END[tag][item['stage']-1]}",{})
        for field in FIELDS:
            row[item['panel']+'/'+field]=item[field]
    return result


def tracked(key,arm,root=l.ROOT):
    tag,path=spec(key,arm,root)
    probe='alignment-'+arm
    records=l.load(path)
    rows=verify(key,arm,records,root)
    points=points_by_stage(tag,rows[0])
    series_hash=l.digest(points)
    n=len(PANELS)*len(FIELDS)
    l.require(list(points)==[f"step-{g}" for g in l.END[tag][1:]]
              and all(len(m)==n for m in points.values()),'Missing aligned outputs')
    cfg=dict(project='loora',cohort=key,tag=tag,arm=probe,budget=256000,seed=101,depth=4,
             series=series_hash,binding=l.digest(records),role='entry_direction')
    expected=dict(name=f'depth-reuse-eval-{key}-{probe}-256k',project='loora',state='FINISHED',
                  signature=l.digest(cfg),series=series_hash,metrics=n,scalars=n*len(points))
    l.require(l.read(root/key/'tracking'/f'{probe}.json')==expected,'Changed scalar receipt')
    return rows


def page(arms):
    from .report import table,num,combine, s
    parts=['# 任务入口的最优方向与实际提交增量',
           '[测量定义](../../../../docs/studies/depth-reuse/alignment.md) · [本组矩阵](matrices.md) · '
           '[各次切换](alignment.csv) · [逐投影结果](alignment-layers.csv)',
           '使用各方法自己的任务入口，还原末轮 CE 梯度。固定新增输入方向和各投影提交时含岭项的四轮合计响应代价。'
           '用提交输出沿初始负梯度的一阶量除以同代价下的最优一阶量。比较最优值时不施加逐步约束版的各轮上限。'
           '合计比值在 −1 与 1 之间。1 表示达到局部上界。逐投影比值为负表示夹角大于 90 度。'
           '另列 48 个物理投影的比值中位数和负值数。共享、实际、上界均为单次切换内所有投影之和。',
           '标定组沿用当前项训练入口的 128 题。固定组为与标定组互斥的当前项训练题，最多 64 题，可能参与了后续训练。'
           '这个补测在获知原开发结果后提出。两列一阶量的数值不代表真实 CE 变化。']
    for arm,d in arms.items():
        if 'alignment' not in d:
            continue
        rows=d['alignment'][0]
        error=max(v['error'] for v in rows if v['error'] is not None)
        seconds=fsum(v['seconds'] for v in rows)
        parts += [f'## {s.NAMES[arm]}',
                  f'核对 {len(rows)//2*48} 个进入任务时的单位预算预测，最大相对差为 {error:.3g}。'
                  f"测量用时 {seconds:.1f} 秒，累计 {sum(q['rows'] for q in rows):,} 题次，"
                  f"{sum(q['tokens'] for q in rows):,} 个监督 token。计时包含额外梯度和统计收缩，不含模型加载。"
                  f'[数值记录](../../records/{d["key"]}/alignment-{arm}.json.gz) · '
                  f'[SwanLab 校验](../../records/{d["key"]}/tracking/alignment-{arm}.json)']
        for field,label in (('cal','标定组'),('panel','固定组')):
            parts += ['### '+label,
                      table(['阶段','任务','合计比值','中位数','负值 / 有定义','共享','实际','上界'],
                            [[r['stage'],r['task'],f"{r['ratio']:+.4f}",f"{r['median']:+.4f}",
                              f"{r['neg']} / {r['defined']}",num(r['shared'],True),num(r['actual'],True),num(r['opt'])]
                            for r in rows if r['panel']==field])]
    return combine(*parts)
