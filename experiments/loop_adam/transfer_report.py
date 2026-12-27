"""Recompute the 54 frozen-state comparisons from text-free archived records."""
import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import random

import numpy as np

from experiments.lgr.metrics import digest,require
from experiments.lgr.report import save,table,text
from .report import HOSTS,read,HERE,verified_events

LAYOUT=(400,800,1200)
ACTUAL=('loop','global_free')
PAIRED=('raw_loop','equal_chord')
NAMES=dict(loop='实际跨轮',global_free='全空间自选幅度',raw_loop='跨轮原始提议',
           equal_chord='全空间同弦长',raw_pair='跨轮相对同弦长')


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def rejection(reasons):
    freq=Counter(reasons)
    labels=('accepted','non_descent','no_space','proxy','constraint','numerics','unchanged','unpaired')
    require(set(freq)<=set(labels),'Invalid screening reason')
    n=len(reasons)-freq['unchanged']-freq['unpaired']
    k=n-freq['accepted']
    return dict(checked=n,rejected=k,rejection_pct=100*k/n if n else None,
                **{name:freq[name] for name in labels})


def check_panels(item):
    ident,res=item['identity'],item['result']
    k,offset=ident['stage'],ident['offset']
    require(2<=k<=10 and offset in LAYOUT and ident['step']==(k-1)*1600+offset+1,
            'Invalid diagnostic state')
    orig,matched=res['original'],res['matched']
    require(orig['accepted']==res['actual']['accepted'],'Inconsistent applied proposal')
    for a in (orig,matched,res['actual'],res['global_free']):
        require((a['reason']=='accepted')==a['accepted'],'Incorrect rejection status')
        if a['accepted']:
            require(a['change']<0 and 0<=a['gain_error']<=1.e-5 and 0<=a['norm_error']<=1.e-5,
                    'Accepted an invalid finite proposal')
    if matched['chord'] is not None:
        require(abs(orig['chord']-matched['chord'])<=2.e-5*res['actual']['radius'],'Unequal chords')
    require(len(res['panels'])==k,'Missing task')
    keys={'adam',*ACTUAL,'raw_loop'}
    if matched['chord'] is not None:
        keys.add('equal_chord')
    require(set(res['current'])==keys|{'before'},'Invalid training intervention')
    meta=res.get('updates')
    if meta is not None:
        aliases=meta['aliases']
        require(set(aliases)==keys and set(aliases.values())==set(meta['signatures'].values())
                and aliases['loop']==aliases['raw_loop' if orig['accepted'] else 'adam']
                and meta['signatures'][res['replay_sha256']]==aliases['loop']
                and (res['global_free']['accepted'] or aliases['global_free']==aliases['adam']),
                'Inconsistent proposal archive')
    for i,p in enumerate(res['panels'],1):
        ids=list(range(256))
        random.Random(101000+100*k+i).shuffle(ids)
        lo,hi={400:(0,86),800:(86,171),1200:(171,256)}[offset]
        require(p['task']==i and p['indices']==ids[lo:hi],'Dev panel mismatch')
        require(set(p['ce'])==keys and (p['entry_slopes'] is not None)==(k==i)
                and set(p['slopes'])=={'global','loop'},'Invalid panel values')
        for d in [p['ce'],res['current']]:
            require(all(math.isfinite(x) and x>=0 for x in d.values()),'Invalid loss')
            require(d['loop']==d['raw_loop' if orig['accepted'] else 'adam'],'Mismatched applied CE')
            require(res['global_free']['accepted'] or d['global_free']==d['adam'],'Global fallback mismatch')
            if meta is not None:
                require(all(d[name]==d[ref] for name,ref in aliases.items()),'Duplicates with different CE')


def stats(history,events,arm):
    verifier=sha(HERE/'transfer.py')
    manifest=history['manifest']
    require(manifest['mode']=='loop' and manifest['arm']==arm,'Incorrect branch')
    for k in range(2,11):
        for offset in LAYOUT:
            g=1600*(k-1)+offset
            yield g,digest(events[:g]),digest(events[g]),digest(manifest),verifier


def verify(data,body,events):
    arm=body['arm']
    require(len(data)==27,'Missing or extra states')
    per_stage={}
    for item,(g,source,event,sig,code) in zip(data,stats(body['training'],events,arm),strict=True):
        ident,result=item['identity'],item['result']
        snap=ident['source']
        require(ident['arm']==arm and ident['step']==g+1 and ident['event']==event and
                ident['signature']==sig==snap['signature'] and snap['g']==g and
                snap['source']==source and ident['verifier']==code and
                per_stage.setdefault(ident['stage'],snap['shared'])==snap['shared'] and
                result['actual']==events[g] and len(result['replay_sha256'])==64,'Invalid replay identity')
        check_panels(item)
        if arm=='inflora-loop':
            m=result['spectrum']
            require(m['active']*2048==body['training']['stages'][ident['stage']-1]['opened']['parameters']
                    and m['minimum']<=m['median']<=m['maximum'],'Invalid historical spectrum')
        else:
            require(result['spectrum'] is None,'Unexpected frozen input basis')


def collect(folder,arm,target):
    from experiments.loop_correction.archive import save_gz
    from . import snapshots,train,proposals
    root=train.root()
    probes=root/'transfer'/arm
    data=[]
    for g in snapshots.steps():
        item=json.loads((probes/f'step-{g+1}.json').read_text())
        snap=root/'snapshots'/arm
        require(json.loads((snap/f'state-{g}.json').read_text())==item['identity']['source'],
                'Replaced local receipt')
        sig=item['identity']['signature']
        native=snapshots.restore(snap,g,sig)['native']
        result=item['result']
        pack=proposals.load(probes/f'step-{g+1}.pt',result['updates'],result['replay_sha256'],arm)
        previous=train.load_stage(root/arm,g//1600,sig) if arm=='inflora-loop' else {}
        proposals.check_native(pack,native,previous,result['actual']['motion'])
        del native,pack,previous
        data.append(item)
    body=read(folder/(arm+'.json.gz'))
    verify(data,body,verified_events(folder,arm,body['training']))
    save_gz(target,data)


def mean(arr):
    return None if any(v is None for v in arr) else float(np.mean(arr))


def weighted(records,key):
    """Pool the three disjoint panels within each stage, then equal stages when complete."""
    valid=[r for r in records if r[key] is not None]
    if not valid:
        return None
    return float(np.average([r[key] for r in valid],weights=[r['n'] for r in valid]))


def training_averages(rows,key):
    """Aggregate the same per-batch loss changes under four weighting conventions."""
    require(rows and len({r['step'] for r in rows})==len(rows) and
            all(r['train_tokens']>0 and r['n']>0 and math.isfinite(r[key]) for r in rows),
            'Invalid batch loss or duplicated training state')
    def tokens(batch):
        return float(np.average([r[key] for r in batch],weights=[r['train_tokens'] for r in batch]))
    stages=sorted({r['stage'] for r in rows})
    within=mean([tokens([r for r in rows if r['stage']==k]) for k in stages])
    return weighted(rows,key),mean([r[key] for r in rows]),within,tokens(rows)


def counts(rows,name,suffix=''):
    pairs=[(r[name+'_new'+suffix],r[name+'_old'+suffix]) for r in rows]
    pairs=[(a,b) for a,b in pairs if a is not None and b is not None]
    return [len(pairs),sum(a>0 and b>0 for a,b in pairs),sum(a>0 and b<0 for a,b in pairs),
            sum(a<0 and b>0 for a,b in pairs),sum(a<0 and b<0 for a,b in pairs),
            sum(a==0 or b==0 for a,b in pairs)]


def deltas(ce):
    vals={name:ce['adam']-ce[name] if name in ce else None for name in (*ACTUAL,*PAIRED)}
    vals['raw_pair']=ce['equal_chord']-ce['raw_loop'] if 'equal_chord' in ce else None
    return vals


def contributions(item,names):
    check_panels(item)
    ident,res=item['identity'],item['result']
    panels=res['panels']
    k=ident['stage']
    common={key:ident[key] for key in ('arm','step','stage','offset')}
    orig,match=res['original'],res['matched']
    nonzero=orig['chord']>0
    pairable=nonzero and match['chord'] is not None
    row=dict(common,n=len(panels[0]['indices']),**res['geometry'],action=res['actual']['reason'],
             matched=match['reason'],nonzero=nonzero,pairable=pairable,chord=orig['chord'],
             unpaired_reason=match.get('unpaired_reason'),construction_error=match.get('construction_error'),
             global_reason=res['global_free']['reason'],
             both_pass=bool(pairable and orig['accepted'] and match['accepted']),
             global_accepted=res['global_free']['accepted'],
             ce_path_gap=max(abs(p['grad_ce']-p['ce']['adam']) for p in panels))
    for d in ('loop','global'):
        row[d+'_new_slope']=panels[-1]['slopes'][d]
        row[d+'_old_slope']=mean([p['slopes'][d] for p in panels[:-1]])
        row[d+'_entry']=panels[-1]['entry_slopes'][d]
        row[d+'_path']=None if row[d+'_entry'] is None else row[d+'_new_slope']-row[d+'_entry']
    bytask=[]
    for i,p in enumerate(panels,1):
        bytask.append(dict(common,position=i,task=names[i-1],n=len(p['indices']),
                           seen='new' if i==k else 'old',**deltas(p['ce']),
                           loop_slope=p['slopes']['loop'],global_slope=p['slopes']['global']))
    for name,v in deltas(res['current']).items():
        row[name+'_train']=v
        row[name+'_new']=bytask[-1][name]
        row[name+'_old']=mean([r[name] for r in bytask[:-1]])
    return row,bytask


def form(v):
    return '—' if v is None else f'{1.e4*v:+.3f}'


def describe(items):
    finite,local,divide,stages,checks=[],[],[],[],[]
    for host,rows in items.items():
        h=HOSTS[host]
        pairs=[r for r in rows if r['pairable']]
        both=[r for r in rows if r['both_pass']]
        for key,title in [('action','跨轮'),('global_reason','全空间自选幅度'),('matched','全空间同弦长')]:
            stat=rejection([r[key] for r in rows])
            rate=stat['rejection_pct']
            checks.append([h,title,stat['checked'],stat['accepted'],stat['rejected'],
                           '—' if rate is None else f'{rate:.1f}%',
                           *(stat[field] for field in ('non_descent','no_space','proxy','constraint','numerics',
                                                        'unchanged','unpaired'))])
        divide.append([h,len(rows),sum(r['nonzero'] for r in rows),len(pairs),len(both),
                       sum(r['global_accepted'] for r in rows),f"{max(r['ce_path_gap'] for r in rows):.3g}"])
        for mode in ('loop','global'):
            name='跨轮切向' if mode=='loop' else '全空间切向'
            local.append([h,name,*(form(weighted(rows,mode+j)) for j in ('_entry','_path','_new_slope','_old_slope')),
                          *counts(rows,mode,'_slope')])
        for subset,part,methods in [('全部',rows,ACTUAL),('同弦长',pairs,(*PAIRED,'raw_pair')),
                                   ('共同通过',both,('raw_pair',))]:
            for mode in methods:
                values=[form(weighted(part,mode+j)) for j in ('_train','_new','_old')]
                finite.append([h,subset,NAMES[mode],*values,*counts(part,mode)])
        for k in range(2,11):
            group=[r for r in rows if r['stage']==k]
            require(sum(r['n'] for r in group)==256,'Incomplete within-stage weighting')
            stages.append([h,k,*(form(weighted(group,mode+j)) for mode in ACTUAL for j in ('_new','_old')),
                           sum(r['action']=='accepted' for r in group)])
    return finite,local,divide,stages,checks


def run(records=HERE/'records',out=HERE/'report',ingest=False):
    groups,rows,panels,sources={},[],[],[]
    changes,rounding=[],[]
    for host in HOSTS:
        arm=host+'-loop'
        path=records/('transfer-'+arm+'.json.gz')
        if ingest:
            collect(records,arm,path)
        data=read(path)
        body=read(records/(arm+'.json.gz'))
        events=verified_events(records,arm,body['training'])
        verify(data,body,events)
        states=[]
        for p in data:
            row,tasks=contributions(p,body['tasks'])
            row['train_tokens']=events[row['step']-1]['tokens']
            if row['pairable']:
                result=p['result']
                gap=abs(result['original']['chord']-result['matched']['chord'])/result['actual']['radius']
                require(gap<=2.e-5,'Matched proposal exceeds the chord tolerance')
                row['chord_error']=gap
            states.append(row)
            panels.extend(tasks)
        matched=[r['chord_error'] for r in states if r['pairable']]
        rounding.append([HOSTS[host],len(matched),f'{max(matched):.4g}' if matched else '—'])
        for field,name in [('loop_train','跨轮'),('global_free_train','全空间自选幅度')]:
            changes.append([HOSTS[host],name,sum(r['train_tokens'] for r in states),
                            *map(form,training_averages(states,field))])
        groups[host]=states
        rows.extend(states)
        sources.append([f'[{HOSTS[host]}](../records/{path.name})',sha(path)])
    out.mkdir(exist_ok=True,parents=True)
    finite,local,divide,stages,checks=describe(groups)
    save(out/'transfer-states.csv',rows)
    save(out/'transfer-panels.csv',panels)
    signs=['有效','新旧均降','仅新降','仅旧降','新旧均升','至少一项持平']
    text(out/'transfer.md',['# 同一训练状态下，一步更新怎样影响新旧题',
        '[结果汇总](README.md) · [预设方案](../README.md#补充诊断) · [54 个状态](transfer-states.csv) · [逐任务分片](transfer-panels.csv)',
        '每条跨轮训练轨迹各 27 个冻结状态，在第 2 至 10 项的第 401、801、1,201 步重放。训练日志逐字段匹配。训练批内按监督 token 加权。每项开发题按 86、85、85 分片，先平均题内答案 token，再平均题。每个状态先对旧任务等权取均值，再记录新旧两组的符号。完整比较中各列均对阶段等权，在阶段内按分片题数加权，训练批列也使用这一组状态权重。对子集只用入选状态，按各自分片题数加权。最后六列按状态计数。',
        '## 有限更新的实测损失',
        '前三个数值列是参照减候选的末轮交叉熵，单位为 $10^{-4}$ nat/token。正数表示候选损失更低。参照为同状态的 Adam，仅“跨轮相对同弦长”以同弦长的全空间提议为参照。全部状态使用各方法复核后的实际步，包括沿用 Adam 的情况。同弦长子集仅保留非零且可匹配的原始提议。共同通过子集再要求两边均通过相同的代理和约束复核。',
        table(['宿主','子集','候选','训练批','新题','旧题',*signs],finite,3),
        '## 训练批损失的汇总口径',
        '这里对同一组 27 个实际更新做事后复算，单位和符号同上。每批内部一律按监督 token 加权。第一种汇总沿用上表的 86、85、85 权重，第二种让每个状态等权，第三种先在阶段内按 token 汇总再对阶段等权，第四种直接合并所有监督 token。最后一种使长答案较多的任务权重更高。仅本表改变训练批损失的汇总方式。开发题和生成结果保持原口径。',
        table(['宿主','候选','监督 token','按开发题分片','状态等权','阶段内按 token','全部 token 合并'],changes,2),
        '## 可动球面上最速降低代理误差的切向',
        '在 Adam 提议处，用给定答案的独立开发题梯度估计两个方向的交叉熵下降率，单位为 $10^{-4}$ nat/token/rad。弧度以各自可动分量的转角定义。新题在原参数处沿相同速度的下降率为“批间项”，因训练梯度与速度正交。由原参数走到 Adam 提议后的下降率之差为“路径项”。两项相加等于新题的局部下降率。不可定义的方向不纳入分母。',
        table(['宿主','方向','批间项','路径项','新题','旧题',*signs],local,2),
        '## 各阶段的实测开发题损失差',
        '与第一表同单位。最后一列为三个预定状态中实际采用跨轮提议的次数。',
        table(['宿主','阶段','跨轮新题','跨轮旧题','全空间新题','全空间旧题','跨轮采用'],stages),
        '## 配对范围与数值核验',
        '同弦长对照匹配原始提议离 Adam 的欧氏距离。下表的全空间采用指自行选择幅度的对照。最后一列为同一 Adam 参数下有梯度与无梯度前向所得分片平均 CE 的最大绝对差，单位为 nat/token，未乘倍率。实测损失全部使用无梯度前向。方向导数使用训练路径的自动微分估计。',
        table(['宿主','状态','非零弦长','可配对','共同通过','全空间采用','最大 CE 差'],divide),
        r'匹配时以原生 Adam 步长为分母，实际两条弦的长度差绝对值除以该分母须不超过 $2\times10^{-5}$。FP32 写入后若超限则不配对。逐状态数值见 CSV 的 chord_error 列。',
        table(['宿主','匹配状态','最大归一化弦长差'],rounding),
        '跨轮与自选幅度两组以 27 个预定状态为分母。同弦长组单列零弦长和无法配对的状态，并从拒绝率分母扣除。',
        table(['宿主','提议','分母','接受','拒绝','拒绝率','非下降','无空间','代理未降','等式','数值','零弦长','无法配对'],checks,2),
        '这里均沿跨轮轨迹取状态。同一任务的开发题在不同阶段重复使用。一项内三个状态的题目不同。结果限于这些给定状态和题目上的局部读数。生成成绩使用完整独立训练流各阶段的 vLLM 评测。CSV 保留未乘倍率的值。',
        table(['逐状态记录','SHA-256'],sources)])
    return rows


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--records',type=Path,default=HERE/'records')
    cli.add_argument('--out',type=Path,default=HERE/'report')
    cli.add_argument('--ingest',action='store_true')
    run(**vars(cli.parse_args()))
