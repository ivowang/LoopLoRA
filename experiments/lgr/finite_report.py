"""Comparable finite responses on the same model, optimizer, examples and random signs."""
import argparse
import gzip
import json
from math import fsum
import os
from pathlib import Path

import numpy as np

from .metrics import digest, require
from .report import HERE, save, table, text

MODES = ('loop','tied','loop-sep','tied-sep','adam')
CUTS = (200,600,1000,1400)
RECORD = HERE/'records'/'256000'/'single-step.json.gz'


def decode(r, arm):
    u = r['updates'][arm]
    def vector(x,n=8):
        z = np.asarray(x,dtype=float)
        require(z.shape==(n,) and np.isfinite(z).all(), "Missing response")
        return z
    pre = vector(r['risk'])
    after = vector(u['observed'])
    lin,quad,actual_lin,actual_quad = (vector(u[k]) for k in
                                  ('linear','square','exact_linear','exact_square'))
    limit = np.maximum(pre.astype(np.float32),np.float32(.01)) + np.float32(1.e-6)
    held = vector(u['dev_decrease'],12)
    require(np.allclose(after-pre,actual_lin+actual_quad,atol=1.e-7,rtol=0) or
            np.allclose(after,pre+actual_lin+actual_quad,atol=1.e-7,rtol=1.e-6), "Broken exact decomposition")
    result = dict(g=r['g'],cut=r['cut'],slot=r['slot'],arm=arm,checked=r['checked'],
                  scale_used_on_original=r['scale'],gain=u['gain'],actual=u['actual'],
                  old_dev=held[:8].mean(),new_dev=held[8:].mean(),motion=u['motion'],
                  linear_mae=np.abs(actual_lin-lin).mean(),square_mae=np.abs(actual_quad-quad).mean(),
                  total_mae=np.abs(after-pre-lin-quad).mean(),square=quad.mean(),
                  actual_square=actual_quad.mean(),rise=(after-pre).mean(),
                  violating=int((after>limit).sum()),pred_violating=int((pre+lin+quad>limit).sum()),
                  above=int((pre>.01).sum()),fallback=u['solver_fallback'])
    if arm in ('loop','tied'):
        for k in ('joint','separate','remainder'):
            result[k] = vector(u[k]).mean()
    return result


def check_game(game,event):
    """Map logged physical coefficients back to the summed-column basis."""
    alpha=np.asarray(event['alpha'])
    coeff=np.r_[alpha[-2],alpha[:-2]-alpha[-2],alpha[-1]]
    gram,gain,h,q,limits=(np.asarray(game[k]) for k in ('gram','gain','linear','quad','limits'))
    cost=np.asarray(event['risk'])
    require(abs(game['radius']-event['radius'])<1.e-8
            and abs(game['chosen']-event['gain'])<1.e-7
            and abs(gain[0]-event['raw_gain'])<1.e-7
            and abs(coeff@gain-event['gain'])<1.e-7
            and np.allclose(limits,np.maximum(0,.01-cost),atol=1.e-8,rtol=1.e-6)
            and np.allclose(cost+h@coeff+(q@coeff)@coeff,event['predicted'],atol=1.e-7,rtol=1.e-6)
            and np.allclose((q@coeff)@coeff,event['joint'],atol=1.e-7,rtol=1.e-6)
            and np.allclose(q[:,0,0],event['raw_joint'],atol=1.e-7,rtol=1.e-6)
            and coeff@gram@coeff <= event['radius']**2*(1.+1.e-5)+1.e-10,
            "Constraint geometry does not reproduce the recorded optimum")


def check_windows(windows,events,signature):
    require(len(windows)==4 and len(events)==1600,"Need all four windows and all original updates")
    rows=[]
    for w,cut in zip(windows,CUTS,strict=True):
        require(w['cut']==cut and len(w['steps'])==16 and w['signature']==signature and
                w['source']==windows[0]['source'], "Inconsistent frozen replay")
        for i,r in enumerate(w['steps']):
            step = events[cut+i]
            check_game(r['game'],step)
            require(r['cut']==cut and r['slot']==16*CUTS.index(cut)+i
                    and r['g']==step['g']==12800+cut+i+1 and r['exact']==digest(step)
                    and r['checked']==step['checks'] and r['scale']==step['scale']
                    and set(r['updates'])==set(MODES) and np.allclose(step['risk'],r['risk'],atol=1e-8,rtol=1e-6)
                    and abs(r['updates']['loop']['gain']-step['gain'])<1.e-7
                    and abs(r['updates']['tied']['gain']-step['tied_gain'])<1.e-7,
                    "Replay state does not match the training trace")
            rows.extend(decode(r,name) for name in MODES)
    return rows


def summary(rows):
    def total(key):
        return (fsum if isinstance(rows[0][key],float) else sum)(r[key] for r in rows)
    result = dict(arm=rows[0]['arm'],n=len(rows),violating_steps=sum(r['violating']>0 for r in rows),
                  violating=total('violating'),pred_violating=total('pred_violating'),
                  fallback=total('fallback'),ce_rises=sum(r['actual']<0 for r in rows))
    for k in ('motion','gain','actual','old_dev','new_dev','square','actual_square',
              'rise','linear_mae','square_mae','total_mae','joint','separate','remainder'):
        if k in rows[0]:
            result[k]=total(k)/len(rows)
    if 'joint' in rows[0]:
        result['joint_ratio']=total('joint')/total('separate') if total('separate')>0 else None
    return result


def archive(base):
    from experiments.long_training_retention.catalog import sha
    from experiments.loop_correction.archive import read,save_gz
    from . import finite
    f=base/'fork'/'256000'/'loop'
    sig=digest(read(f/'manifest.json'))
    events=[json.loads(x) for x in (f/'events.jsonl').read_text().splitlines()]
    require(read(f/'complete.json')['records']==digest(events),"Stale training log")
    ws=[read(base/'diagnostic'/f'window-{c}.json') for c in CUTS]
    for w in ws:
        snap=base/'diagnostic'/'snapshots'/'loop'/f"restart-{12800+w['cut']:06d}.pt"
        require(sha(snap)==w['snapshot'] and w['source']==sha(finite.__file__),"Wrong replay source")
    check_windows(ws,events,sig)
    anchors=read(base/'diagnostic'/'anchors.json')
    require(anchors['signature']==sig and anchors['source']==sha(finite.__file__),"Wrong cache diagnostics")
    save_gz(RECORD,dict(windows=ws,signature=sig,training=digest(events),anchors=anchors))


def render(output=HERE/'report'):
    data=json.loads(gzip.decompress(RECORD.read_bytes()))
    model=json.loads(gzip.decompress((RECORD.parent/'fork-loop.json.gz').read_bytes()))
    require(model['training']['completion']['records']==data['training'] and
            model['training']['completion']['signature']==data['signature'], "Mismatched official training")
    rows=[decode(r,name) for w in data['windows'] for r in w['steps'] for name in MODES]
    require(sorted((r['slot'],r['arm']) for r in rows)==sorted((i,n) for i in range(64) for n in MODES),
            "Incomplete replay")
    arm_rows={a:[r for r in rows if r['arm']==a] for a in MODES}
    totals = [summary(v) for v in arm_rows.values()]
    checked=[r for r in arm_rows['loop'] if r['checked']]
    unchecked=summary([r for r in arm_rows['loop'] if not r['checked']])
    require(len(checked)==4 and all(r['scale_used_on_original']==1. for r in arm_rows['loop']
                                     if not r['checked']), 'Unexpected audit cadence')
    save(output/'finite-steps.csv',rows)
    save(output/'finite-totals.csv',totals)
    save(output/'finite-windows.csv',[dict(cut=c,**summary([r for r in arm_rows[a] if r['cut']==c]))
                                      for c in CUTS for a in MODES])
    def milli(r,*ks):
        return [f"{r[k]*1000:.4f}" for k in ks]
    gains=table(['提议','训练预测','训练实测','训练变差步数','新开发题','旧开发题','步长'],
                [[r['arm'],*milli(r,'gain','actual'),r['ce_rises'],*milli(r,'new_dev','old_dev'),
                  f"{r['motion']:.4f}"] for r in totals])
    risks=table(['提议','预计超额题次','实测超额题次','实测超额步数','平均变化','线性 MAE','平方 MAE','总 MAE'],
                [[r['arm'],r['pred_violating'],r['violating'],r['violating_steps'],
                  *milli(r,'rise','linear_mae','square_mae','total_mae')] for r in totals])
    impulses=table(['提议','随机估计','逐轮平方 S','相加再平方 J','J / S','同时写入','非加性余项'],
                   [[r['arm'],*milli(r,'square','separate','joint'),f"{r['joint_ratio']:.3f}",
                     *milli(r,'actual_square','remainder')] for r in totals if 'joint' in r])
    pairs=[]
    for a,b in [('loop','tied'),('loop-sep','tied-sep'),('loop','loop-sep'),('tied','tied-sep'),('loop','adam')]:
        p,q=arm_rows[a],arm_rows[b]
        vals=[]
        for key in ('gain','actual','new_dev','old_dev'):
            ds=np.array([u[key]-v[key] for u,v in zip(p,q,strict=True)])
            vals.append(f"{1000*ds.mean():+.4f} ({(ds>1.e-8).sum()} / {(ds<-1.e-8).sum()})")
        pairs.append([a+' − '+b,*vals])
    text(output/'finite.md',['# 相同模型状态上的单步复算',
         '[结果入口](README.md) · [复算规则](../README.md#同一权重上的单步复算) · [汇总](finite-totals.csv) · [分窗](finite-windows.csv) · [逐步](finite-steps.csv)',
         '观察到早期缩步后增加。使用 fork-loop 第 200、600、1,000、1,400 步的权重和动量，每个位置重放后续 16 步。'
         '五个提议使用同一批题和随机符号，按缩步前的完整位移测量。adam 是当前状态下的无约束提议。'
         '每个位置只沿原训练记录推进，所有反事实提议用后丢弃。',
         '## 新任务与旧任务交叉熵下降',
         '正值表示下降。单位为千分之一 nat。训练列在当前训练批的所有答案 token 上等权。'
         '开发列先对各题的参考答案 token 取均值，再对题等权。新任务共 256 题，旧任务每项 64 题，共 512 题。'
         '每个提议共 64 步，步长为因子位移的平均二范数。',gains,
         '### 同一步的配对差',
         '格内依次给出前者减后者的均值，以及前者更大和更小的步数。绝对差在 $10^{-8}$ nat 以内计作持平。'
         '64 步位于同一训练轨迹的四个短窗口，彼此相关。',table(['差值','训练预测','训练实测','新开发题','旧开发题'],pairs),
         '## 训练缓存中的局部风险',
         '每组 512 个题次。超额按更新后超过 $\\max(0.01,R_i)+10^{-6}$ 统计。线性和平方列将局部模型两项与'
         '实际残差变化的对应项分别比较。总误差是预测与实测风险增量的绝对差均值。平均变化及误差均乘 1,000。',risks,
         f"原 LGR 训练中，4 个核验步有 {sum(r['scale_used_on_original']==0 for r in checked)} 步回退为零，"
         f"核验后均满足当步上限。60 个非核验步按提议写入，其中 {unchecked['violating_steps']} 步有旧题超额，"
         f"合计 {unchecked['violating']} / 480 题次。各状态含当前权重、动量和训练批次，权重在零步后相同。",
         '## 同一共享更新只作用于一次调用',
         '各项为缓存题上平方残差的平均值，除比值外均乘 1,000。S 将四个单独干预的响应分别平方相加，'
         'J 先将响应相加再平方。同时写入列为四次调用均改变时的实测平方响应。'
         '非加性余项为同时写入的响应向量减去四个单独响应之和的平方范数。随机估计在求解方向上计算。',impulses])


if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('--archive',action='store_true')
    args=cli.parse_args()
    if args.archive:
        archive(Path(os.environ['LGR_ROOT']))
    render()
