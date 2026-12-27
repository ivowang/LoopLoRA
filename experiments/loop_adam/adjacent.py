"""Separate the angle to Adam from the angle between successive actual updates."""
import argparse
from itertools import pairwise
import json
import math
import os
from pathlib import Path

import numpy as np

from experiments.lgr.metrics import digest, require
from experiments.lgr.report import text, table, save
from .report import HERE, label, select_arms, read, verified_events
from .transfer_report import sha

ARMS=select_arms(controls=['global'])
START=15600
END=16000


def seal(data):
    require('checksum' not in data,'Unexpected checksum')
    return dict(data,checksum=digest(data))


def check_receipt(raw):
    require(raw.get('checksum')==digest({k:v for k,v in raw.items() if k!='checksum'}),
            'Replay contents changed')


def cosine(row):
    m=row['motion']
    r,q=row.get('radius',m),row.get('shift',0.)
    require(m>0 and r>0 and q>=0,'Undefined update angle')
    c=(m*m+r*r-(r*q)**2)/(2*m*r)
    require(abs(c)<=1.000001,'Impossible step geometry')
    return min(1.,max(-1.,c))


def flips(events):
    c=[cosine(r) for r in events]
    total=changed=joint=both=0
    for i,(a,b) in enumerate(pairwise(events)):
        require(a['g']+1==b['g'],'Missing update')
        if a['stage']!=b['stage']:
            continue
        switched=c[i]*c[i+1]<0.
        total+=1
        changed+=switched
        if a['accepted'] and b['accepted']:
            joint+=1
            both+=switched
    return dict(pairs=total,switches=changed,accepted_pairs=joint,accepted_switches=both,
                obtuse=sum(v<0 for v in c),min_abs=min(map(abs,c)))


def adjacent(events,steps,distance):
    require(len(events)==len(steps)>1 and 0<=distance<math.inf,'Invalid replay length or distance')
    actual,native=[],[]
    for i,(r,q) in enumerate(zip(events,steps,strict=True)):
        m,a=q['length'],q['adam']
        require(q['g']==r['g']==START+1+i and r['stage']==10 and m>0 and a>0 and
                math.isclose(m,r['motion'],rel_tol=2e-5) and
                math.isclose(a,r.get('radius',r['motion']),rel_tol=2e-5) and
                abs(q['dot']/(m*a)-cosine(r))<1e-6,'Step geometry disagrees with journal')
        if not i:
            require(q['prev'] is q['prev_adam'] is None,'Unexpected preceding update')
            continue
        p=steps[i-1]
        c=q['prev']/(m*p['length'])
        d=q['prev_adam']/(a*p['adam'])
        require(max(abs(c),abs(d))<=1+1e-10 and math.isfinite(c+d),'Invalid adjacent cosine')
        if not r.get('accepted') and not events[i-1].get('accepted'):
            require(abs(c-d)<1e-10,'Native steps disagree')
        actual.append(c)
        native.append(d)
    s2=math.fsum(q['length']**2 for q in steps)
    near=2*math.fsum(q['prev'] for q in steps[1:])
    far=distance**2-s2-near
    bound=math.fsum(q['length'] for q in steps)**2-s2-2*math.fsum(
        a['length']*b['length'] for a,b in pairwise(steps))
    require(abs(far)<=bound+1e-9*s2,'Impossible endpoint')
    return dict(pairs=len(actual),negative=sum(c<0 for c in actual),
                adam_negative=sum(c<0 for c in native),median=float(np.median(actual)),
                adam_median=float(np.median(native)),net=distance**2/s2,adjacent=near/s2,far=far/s2)


def verify(raw,arm,body,events):
    check_receipt(raw)
    tr=body['training']
    require(raw['arm']==arm==body['arm'] and raw['program']==sha(HERE/'adjacent_replay.py')
            and raw['signature']==digest(tr['manifest']) and raw['prefix']==digest(events[:START])
            and raw['tail']==digest(events[START:]) and len(raw['steps'])==END-START
            and raw['factors']==tr['stages'][-1]['factors'] and raw['weights']==tr['stages'][-1]['weights']
            and len(raw['restart'])==64,'Replay source or endpoint mismatch')
    return adjacent(events[START:],raw['steps'],raw['distance'])


def report(records=HERE/'records',out=HERE/'report',ingest=False):
    counts,neighbors,links=[],[],[]
    for arm in ARMS:
        body=read(records/(arm+'.json.gz'))
        events=verified_events(records,arm,body['training'])
        if not arm.endswith('-adam'):
            for stage in [0,*range(2,11)]:
                subset=[r for r in events if r['stage']>1 and (not stage or r['stage']==stage)]
                counts.append(dict(arm=arm,stage=stage or 'all',**flips(subset)))
        path=records/('adjacent-'+arm+'.json.gz')
        if ingest:
            from experiments.loop_correction.archive import save_gz
            root=Path(os.environ['LOOP_ADAM_ROOT'])
            raw=json.loads((root/'adjacent'/(arm+'.json')).read_bytes())
            from experiments.loop_correction.train import sha as file_sha
            require(raw['restart']==file_sha(root/arm/f'restart-{START:06}.pt'),'Restart hash mismatch')
        else:
            raw=read(path)
        result=verify(raw,arm,body,events)
        signs=[step['dot'] for step in raw['steps']]
        changes=sum(a*b<0 for a,b in pairwise(signs))
        neighbors.append(dict(arm=arm,**result,adam_relative_switches=changes))
        if ingest:
            save_gz(path,raw)
        links.append(f'[{label(arm)}](../records/{path.name})')
    out.mkdir(exist_ok=True,parents=True)
    save(out/'angle-signs.csv',counts)
    save(out/'adjacent.csv',neighbors)
    text(out/'adjacent.md',['# 相对 Adam 的角度与相邻更新之间的角度',
        '[成绩](README.md) · [阶段首尾的净位移](motion.md) · [全程逐阶段计数](angle-signs.csv) · [末段重放](adjacent.csv) · [方法](../README.md#相邻更新的事后核对)',
        '事后测量。根据全空间转向的训练记录提出问题，只检查两个宿主的原生 Adam、跨轮、全空间三组。没有改写任何训练结果。',
        '## 第 2 至 10 阶段，方向相对每步自己的 Adam 提议是否交替',
        r'用实际步 $s_t$、原生提议 $a_t$ 的长度和两者距离按余弦定理还原 $c_t=\cos(s_t,a_t)$。转向回退时 $c_t=1$。只在同一阶段内计数。相邻两个 $c_t$ 异号时，各自参照的 $a_t$ 可能不同。',
        table(['更新','钝角步','相邻异号','相邻步对','连续接受且异号','连续接受步对'],
              [[label(r['arm']),r['obtuse'],r['switches'],r['pairs'],r['accepted_switches'],r['accepted_pairs']]
               for r in counts if r['stage']=='all']),
        '## 第 15,601 至 16,000 步，两个相邻更新是否反向',
        '各组在独立副本恢复第 15,600 步，重放相同批次，核对原始 400 行日志的全部字段和第十阶段因子摘要。直接对实际写入前后的因子做双精度差分。原生提议在每次 AdamW 写入后、转向前读取。两条序列均来自同一条轨迹的状态。每组各 399 个相邻步对，负内积表示夹角大于 90°。',
        r'末列与首表的相邻异号使用同一定义，在这 399 对中直接根据 $\langle s_t,a_t\rangle$ 的符号计数。实际负内积列统计的是 $\langle s_t,s_{t+1}\rangle<0$。[逐步余弦图](figures/adjacent.pdf)',
        table(['更新','实际负内积','原生提议负内积','实际余弦中位数','原生提议余弦中位数','相对 Adam 异号'],
              [[label(r['arm']),r['negative'],r['adam_negative'],f"{r['median']:.4f}",f"{r['adam_median']:.4f}",
                r['adam_relative_switches']] for r in neighbors]),
        '## 末段净位移的平方分解',
        r'以 $S^2=\sum_t\|s_t\|^2$ 归一化。净位移平方比 $D^2/S^2$ 等于 1 加相邻贡献 $2\sum_t\langle s_t,s_{t+1}\rangle/S^2$ 加其余步对贡献。后者由首尾距离和前两项相减得到。内积贡献同时取决于方向和长度。',
        table(['更新','净位移平方比','相邻贡献','其余步对贡献'],
              [[label(r['arm']),*(f"{r[k]:+.4f}" for k in ('net','adjacent','far'))] for r in neighbors]),
        '每组只保留第 15,600 和 16,000 步的重启文件，能重放的区间是末项 ab 的最后四分之一。该区间内的夹角不代表其他区间。相邻步对共享更新，未按独立样本构造区间。',
        '## 末段内积记录',' · '.join(links),'[重放代码](../adjacent_replay.py) · [汇总代码](../adjacent.py)'])


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--ingest',action='store_true')
    report(**vars(cli.parse_args()))
