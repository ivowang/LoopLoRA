"""Verify both archived anchors and compute the four fixed-read/write contrasts."""
import argparse
import math
from statistics import fmean
from pathlib import Path
import os

from experiments.long_training_retention.catalog import digest,require
from . import records as a, positions
from .metrics import trials
from .probe_report import table,write_csv,avg

MODES=('MM','TM','MT','TT')
MASKS=('first','rest','context','label')
ARMS=(*MODES,*(f'{m}_{v}' for m in ('MM','TT') for v in MASKS))
RATES=(.001,.0003)


def changes(cells,field):
    mm,tm,mt,tt=[cells[mode][field] for mode in MODES]
    read_m,read_t=tm-mm,tt-mt
    write_m,write_t=mt-mm,tt-tm
    return dict(read_M=read_m,read_T=read_t,write_M=write_m,write_T=write_t,
                read=(read_m+read_t)/2,write=(write_m+write_t)/2,interaction=tt-tm-mt+mm,total=tt-mm)


def geometry(group):
    c=group['cosines']
    s=group['weights']
    require(len(c)==len(s['M'])==len(s['T'])==24 and all(len(t)==4 for t in c)
            and all(abs(v)<=1.00001 for t in c for v in t)
            and all(len(t)==4 and min(t)>=0 and abs(sum(t)-1)<1.e-5 for key in ('M','T') for t in s[key]),
            'Unexpected write geometry')
    def weighted(key):
        return fmean(sum(abs(x)*y for x,y in zip(v,w,strict=True)) for v,w in zip(c,s[key],strict=True))
    return dict(cosine=fmean(abs(x) for v in c for x in v),weighted_M=weighted('M'),weighted_T=weighted('T'),
                shift=fmean(sum(abs(x-y) for x,y in zip(m,t,strict=True))*.5 for m,t in zip(s['M'],s['T'],strict=True)))


def anchor(row,ref,rate):
    def data(t):
        return {k:v for k,v in t.items() if k!='trials'}
    require(data(row)==data(ref), 'Changed measurement inputs')
    for key,arm in [('MM','matched'),('TT','trajectory')]:
        here,=[t for t in row['trials'] if t['arm']==key and t['rho']==rate]
        prev,=[t for t in ref['trials'] if t['arm']==arm and t['rho']==rate]
        require(dict(here,arm=arm)==prev,'Unmatched CE, KL or response on the frozen channels')


def check(tag,publish=False):
    path=a.path(tag,'decompose')
    if publish:
        root=Path(os.environ['TRAJECTORY_ROOT'])
        rows=[a.read(root/tag/'decompose'/f'{k}.json') for k in a.stages(tag)]
        log=a.proof(root,tag,'decompose')
    else:
        rec=a.ledger.load(path)
        rows,log=rec['rows'],rec['log']
    parents=[a.check(tag,p)['rows'] for p in ('probe','local')]
    for k,group,main,fine in zip(a.stages(tag),rows,*parents,strict=True):
        require(group['stage']==len(group['tasks'])==k and group['source']==main['source']
                and group['parents']==[digest(main),digest(fine)] and group['selection']==main['selection']
                and group['version']==a.version('decompose','probe','features','collect')
                and group['seconds']>0 and group['peak_mib']>0,'Changed source of diagnostic')
        geometry(group)
        for row,r,s in zip(group['tasks'],main['tasks'],fine['tasks'],strict=True):
            a.grid(row,RATES,ARMS)
            anchor(row,r,RATES[0])
            anchor(row,s,RATES[1])
    require(log['name']==f'ffn-trajectory-{tag}-decompose','Wrong run name')
    a.verify_log(log,digest(rows),a.tracking.probe_stream(rows))
    if publish:
        a.ledger.store(path,dict(rows=rows,log=log))
    return rows


def breakdown(tag,groups):
    data=[]
    for group in groups:
        task=a.ledger.TASKS[tag][group['stage']-1]
        for rate in RATES:
            grid={t['arm']:t for t in trials(group['tasks']) if t['rho']==rate}
            for item in ('kl','old','new','old_rms'):
                row=changes(grid,item)
                require(math.isclose(row['read']+row['write'],row['total'],abs_tol=1e-12),'Incorrect 2x2 split')
                data.append(dict(tag=tag,stage=group['stage'],task=task,rho=rate,metric=item,**row))
    return data


def report(publish=False):
    rows=[]
    splits=[]
    geom=[]
    lines=['# 跨轮激活诊断 · 读写交换与位置开关','',
           '[干预公式](../../../docs/studies/ffn-trajectory/diagnostics.md) · [原始探针](probe.md) · [补点](local.md) · '
           '[各切换的 12 种组合](interventions.csv) · [对比明细](factorial.csv) · [写入方向与能量](geometry.csv)','',
           '使用同一批训练探针与真实答案前缀。MM 只读末轮，TT 读取四轮。两者使用相同的通道索引。'
           'TM 只把 MM 的读取换成四轮，MT 只把 MM 的写入换成 TT 的方向和能量分配。'
           '对每个切换、每项任务和每个预算，重新测量的 MM、TT 的 CE、KL 和 RMS 均与原始记录逐格相同。','',
           '横向交换读法时保持每列名义能量，实际网络的 RMS 会变。表中「读」平均两种固定写入时的差，'
           '「写」平均两种固定读出时的差。两者相加为 TT 减 MM。这一对称分配约定将交互项各分一半。'
           '交互等于 TT − TM − MT + MM。每项旧任务、每次切换等权。Δ新 CE 降为正表示改善增大，Δ旧 KL 为正表示漂移增大。','',
           '只写首位与只写其余位置成对，只写上下文与只写监督位置另成一对。位置限制不重标定，'
           'RMS 仍对全部有效位置求均方，包括未写入的位置。分区之间的影响不可加。','',
           '![各预算下三种位置选择的预测漂移、即时学习与写入幅度](positions.png)','',
           '下文的“去掉首位”只将第四轮 FFN 增量在首个有效位置清零。原有输入、底座计算、注意力和其他位置的更新都保留。'
           'MM 和 TT 均使用 Trajectory 选择的通道。MM 与完整训练中单独选通道的 Final 不同。','']
    for tag in a.TAGS:
        groups=check(tag,publish)
        label=tag.split('-')[-1].upper()
        details=breakdown(tag,groups)
        splits+=details
        local=[]
        for group in groups:
            k=group['stage']
            base=dict(tag=tag,task=a.ledger.TASKS[tag][k-1])
            local.append(dict(base,stage=k,**geometry(group)))
            rows.extend(dict(base,**r) for r in trials(group['tasks']))
        geom+=local
        lines+=[f'## {label}','',
                f"每个通道的写入向量绝对余弦均值为 {avg(local,'cosine'):.3f}，按 M 和 T 的名义能量分别加权为 "
                f"{avg(local,'weighted_M'):.3f} 和 {avg(local,'weighted_T'):.3f}。每层四列名义能量分布的平均总变差距离为 "
                f"{avg(local,'shift'):.3f}。",'']
        for rate in RATES:
            lines+=[f'### 预算 {rate:g}','']
            arms={m:[r for r in rows if r['arm']==m and r['tag']==tag and r['rho']==rate] for m in ARMS}
            cols=('new','old','kl','old_rms')
            lines+=table(['组合','新 CE 降','旧 CE 升','旧 KL','旧 RMS'],
                         [[m,*[f'{avg(arms[m],x):.6f}' for x in cols]] for m in MODES])
            effects=[]
            for field,title in [('kl','旧 KL'),('new','新 CE 降')]:
                items=[r for r in details if r['rho']==rate and r['metric']==field]
                effects.append([title,*[f'{avg(items,k):+.6f}' for k in
                                 ('read_M','read_T','write_M','write_T','read','write','total','interaction')]])
            lines+=table(['差值','读｜写 M','读｜写 T','写｜读 M','写｜读 T','读','写','合计','交互'],effects)
            old=[r for r in details if r['rho']==rate and r['metric']=='kl']
            both=sum(r['read_T']>0 and r['read_M']>0 for r in old)
            lines += [f'在两套写入都固定检验时，切换为四轮读出后两次旧 KL 都升高的切换有 {both}/{len(old)} 个。','']
            masks=[]
            for name,v in [('全部',''),('只写首位','_first'),('去掉首位','_rest'),('只写上下文','_context'),('只写监督位置','_label')]:
                masks.append([name,*[f"{avg(arms[m+v],x):.6f}" for x in ('kl','old_rms','new') for m in ('MM','TT')]])
            lines+=table(['写入位置','MM 旧 KL','TT 旧 KL','MM 旧 RMS','TT 旧 RMS','MM 新 CE 降','TT 新 CE 降'],masks)
            less,n=positions.counts(groups,rate,'TT')
            drop=1-avg(arms['TT_rest'],'kl')/avg(arms['TT'],'kl')
            kept=avg(arms['TT_rest'],'new')/avg(arms['TT'],'new')
            lines+=[f'TT 去掉首位写入后，有 {less}/{n} 个旧任务单元的 KL 下降。'
                    f'按旧任务再按切换等权，平均 KL 下降 {drop:.2%}，新 CE 降幅为全部位置写入时的 {kept:.2%}。'
                    '这是两种干预均值的比较，不能解读为首位对总漂移的贡献份额。','']
    a.REPORT.mkdir(parents=True,exist_ok=True)
    (a.REPORT/'diagnosis.md').write_text('\n'.join(lines).rstrip()+'\n')
    for key,data in [('geometry',geom),('interventions',rows),('factorial',splits)]:
        write_csv(a.REPORT/f'{key}.csv',data)
    positions.plot(rows,RATES)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--export',action='store_true')
    report(p.parse_args().export)
