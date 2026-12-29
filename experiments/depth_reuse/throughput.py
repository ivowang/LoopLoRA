"""Time the delivered protocols without equating padding or floating point arithmetic."""
import csv
from datetime import datetime
from math import fsum
from statistics import fmean

from . import ledger as l, scores as s


def compare(native,packed):
    a,b = native['tape'],packed['tape']
    ids = ('g','batch','rows','tokens','stage')
    l.require(len(a['events'])==len(b['events'])>0 and all(
        all(u[k]==v[k] for k in ids) for u,v in zip(a['events'],b['events'],strict=True)),
        'Cannot time unmatched batch streams')
    rows=[]
    def row(label,i,j,t,u):
        l.require(j>i and min(t,u)>0,'Non-monotone stage time or length')
        src=a['events'][i:j]
        n=sum(x['rows'] for x in src)
        return dict(task=label,steps=j-i,examples=n,tokens=sum(x['tokens'] for x in src),
                    native_micro=sum(x['micro'] for x in src),
                    packed_micro=sum(x['micro'] for x in b['events'][i:j]),
                    native_s=t,packed_s=u,native_per_s=n/t,packed_per_s=n/u,ratio=t/u)
    first=t0=u0=0
    for k,(x,y,p,q) in enumerate(zip(a['stages'],b['stages'],a['boundaries'],b['boundaries'],strict=True),1):
        l.require(x['stage']==y['stage']==p['stage']==q['stage']==k and x['g']==y['g'],
                  'Changed transition or endpoint')
        t,u=p['elapsed'],q['elapsed']
        rows.append(row(l.TASKS['ouro-trace'][k-1],first,x['g'],t-t0,u-u0))
        first,t0,u0=x['g'],t,u
    l.require(first==len(a['events']),'Missing a timed segment')
    return rows+[row('total',0,first,t0,u0)]


def sample(label):
    with (l.ROOT/f'utilization-{label}.csv').open() as fp:
        data=list(csv.DictReader(fp))
    l.require(len(data)>0 and [int(x['gpu']) for x in data]==list(range(4))*(len(data)//4),
              'Unexpected physical GPU stream')
    rows=[]
    for i in range(4):
        samples=data[i::4]
        times=[datetime.fromisoformat(x['utc']) for x in samples]
        util=[float(x['util_percent']) for x in samples]
        l.require(all(b>a for a,b in zip(times,times[1:])) and
                  all(0<=x<=100 for x in util) and len({x['phase'] for x in samples})==1,
                  'Invalid GPU samples')
        rows.append(dict(gpu=i,phase=samples[0]['phase'],samples=len(util),mean=fmean(util),
                         below_50=sum(x<50 for x in util),power=fmean(float(x['power_w']) for x in samples)))
    return rows


def generate(checked):
    from .report import TITLE, num, table, combine, to_csv
    files={}
    content=['# 实测训练与评测吞吐','[总表](README.md) · [计算路径](../README.md#trace-去补齐实验及原生计算复核)',
             '时间来自本机 A800 运行记录。题次含重复。GPU 利用率是短窗口的设备采样，不等于吞吐或峰值算力占比。']
    native=checked.get('trace-native',{}).get('ours')
    packed=checked.get('trace',{}).get('ours')
    if native and packed:
        matched=compare(native,packed)
        files['training-speed.csv']=to_csv(matched)
        content+=['## TRACE 逐轮复用的两条训练路径',
           '逐步匹配样本编号摘要、阶段、批次边界和监督 token。微批划分、浮点运算、激活保留与内核不同。'
           '时间是各阶段提交时累计计时器之差，包括标定、训练与阶段存盘，排除暂停期间。'
           '末列用原生耗时除以去补齐耗时。两次运行共享主机的其他负载可能不同。'
           '[微批和每秒题次](training-speed.csv) · [原生](trace-native/training.md) · [去补齐](trace/training.md)',
           table(['任务','步数','题次','监督 token','原生秒','去补齐秒','吞吐比'],
             [[x['task'],x['steps'],f"{x['examples']:,}",f"{x['tokens']:,}",num(x['native_s']),
               num(x['packed_s']),num(x['ratio'])] for x in matched])]
    entries=[]
    for key,arms in checked.items():
        for arm,run in arms.items():
            if 'tape' not in run:
                continue
            cells=run['cells']
            n=sum(len(x['tokens']) for x in cells)
            tokens=sum(sum(x['tokens']) for x in cells)
            sec=fsum(x['elapsed'] for x in cells)
            entries.append(dict(cohort=key,arm=arm,rows=n,tokens=tokens,seconds=sec,
                                rows_s=n/sec,tokens_s=tokens/sec))
    if entries:
        files['decoding-speed.csv']=to_csv(entries)
        content+=['## 本次训练并评测的完整轨迹',
            '每个单元格的计时从调用 vLLM 批量生成开始，在返回时结束，包含预填充。以下为各单元格之和，'
            '不含引擎加载、阶段切换、评分、写盘或归档。token 数是原始输出长度。'
            '不同方法的输出长度与终止条件分布可能不同。[数值](decoding-speed.csv)',
            table(['路径','方法','题次','输出 token','秒','题次 / 秒','输出 token / 秒'],
              [[TITLE[x['cohort']],s.NAMES[x['arm']],f"{x['rows']:,}",f"{x['tokens']:,}",num(x['seconds']),
                num(x['rows_s']),num(x['tokens_s'])] for x in entries])]
    content+=['## GPU 0–3 的同步采样',
              '按主机时钟每秒一次，时间戳转为 UTC。各列为该 GPU 在采样期间的平均利用率、低于 50% 的样本数及平均功率。'
              '评测窗口可能包括模型间切换、CPU 评分和 I/O。没有用这些计时调整批次或选择训练权重。']
    for label in ('training','trace-eval','crg-eval'):
        if (l.ROOT/f'utilization-{label}.csv').exists():
            rows=sample(label)
            content+=[f'[原始采样 · {label}](../records/utilization-{label}.csv)',
                      table(['卡','进程','样本数','利用率 %','低于 50%','功率 W'],
                        [[x['gpu'],x['phase'],x['samples'],num(x['mean']),x['below_50'],num(x['power'])] for x in rows])]
    files['throughput.md']=combine(*content)
    return files
