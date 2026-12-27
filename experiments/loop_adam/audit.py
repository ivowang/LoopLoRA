"""Verify the full raw streams and produce text-free, reproducible score records."""
import argparse
from collections import Counter
import json
import math
import os
from pathlib import Path

import torch

from experiments.lgr.audit import pack_cell, prompt_split
from experiments.long_training_retention.catalog import digest, require, sha
from experiments.long_training_retention.measure import grade
from experiments.loop_correction import archive
from . import evaluate as ev, train
from .tracking import ARMS, series

TAG,N=ev.TAG,ev.N
RECORDS=Path(__file__).resolve().parent/'records'


def check_event(r,g,mode,batch_hash,rows,tokens):
    k=(g-1)//1600+1
    require((r['g'],r['stage'],r['batch'],r['rows'],r['tokens'],r['micro'])==(g,k,batch_hash,rows,tokens,1),
            'Unpaired training event')
    require(all(math.isfinite(v) for v in r.values() if isinstance(v,float)) and
            min(r['norm'],r['ce'],r['motion'])>=0,'Non-finite or invalid event')
    if mode in ('adam','penalty'):
        require('accepted' not in r and ('penalty_norm' in r)==(k>1 and mode=='penalty'),
                'Wrong comparison update')
        return
    if mode in ('loop','sample'):
        require(0<=r['split_error']<=(1e-4 if mode=='loop' else .05) and r['sum_error']>=0,
                'Inconsistent partitioned gradient')
    if k==1:
        require(not r['accepted'] and r['reason']=='no_history','History used on first task')
        return
    require(r['reason'] in ('accepted','non_descent','numerics','no_space','constraint','proxy')
            and r['accepted']==(r['reason']=='accepted'),'Unexplained rotation')
    if r['accepted']:
        require(0<=r['norm_error']<=1e-5 and 0<=r['gain_error']<=1e-5 and r['gain']>0 and r['radius']>0
                and r['dim']>0 and 0<r['shift']<=2*r['movable']+2e-5
                and r['change']<0 and abs(r['motion']/r['radius']-1)<=1e-5
                and all(r[key]==r['proposed_'+key] for key in ('change','shift','norm_error','gain_error')),
                'Invalid accepted proposal')
    else:
        require(r['radius']==r['motion'] and r['change']==r['shift']==r['norm_error']==r['gain_error']==0,
                'Fallback must write Adam')
        if r['reason']=='proxy':
            require(r['proposed_change']>=0,'Unexpected response rejection')
        if r['reason']=='non_descent':
            require(r['gain']<=0,'Rejected a downhill native step')
        if r['reason']=='no_space':
            require(r['dim']==0 or r['movable']<1e-8,'Unexplained empty space')
        if r['reason']=='constraint':
            require(r['proposed_change']<0,'Expected proxy improvement before a constraint rejection')


def validate_finish(info,sig,journal,count):
    require((info['signature'],info['g'],info['examples'],info['tokens'],info['records'],count)==
            (sig,16000,256000,4616784,journal,16000),'Incomplete or modified training')


def freeze_hash(opened,prior,now):
    require(prior.keys()==now.keys()==opened['projections'].keys(),'Mismatched Q/V targets')
    ranks=0
    for name,old in prior.items():
        cur=now[name]
        record=opened['projections'][name]
        r=record['rank']
        require(0<=r<=8 and cur[:len(old)]==old and len(cur)==len(old)+int(r>0)
                and (not r or record['input']==cur[-1][0]),'Frozen prefix or input basis changed')
        ranks+=r
    require(opened['parameters']==2048*ranks,'Wrong InfLoRA size')


def _weights(folder,info,prior,host):
    from experiments.inflora_scaling import engine
    loaded=torch.load(folder/f"stage-{info['stage']}.pt",map_location='cpu',weights_only=True)
    require(list(loaded)==[f'core.{i}.{p}_proj' for i in range(24) for p in ('q','v')],
            'Q/V layout drift')
    for item in loaded.values():
        require(item['subspace'] is None and set(item)=={'updates','subspace'},'Unexpected inference parameters')
        for a,b in item['updates']:
            require(a.shape==(len(a),2048) and b.shape==(2048,len(a)) and (host!='lora' or len(a)==8),
                    'Factor dimensions')
    if host=='lora':
        require(all(len(x['updates'])==1 for x in loaded.values()) and info['opened']['parameters']==1572864
                and info['closed'] is None,'Unexpected LoRA branch, reset or size')
        original={name:{'all':{'branches':[dict(a=v['updates'][0][0],b=v['updates'][0][1])]}}
                  for name,v in loaded.items()}
        keys=engine.fingerprints(original,True)
    else:
        keys=engine.fingerprints(loaded,False)
        freeze_hash(info['opened'],prior or {n:[] for n in keys},keys)
    require(digest(keys)==info['factors'],'Training factors differ from submitted weights')
    return keys


def _stages(folder,plan,sizes,completed,cfg):
    host,mode=cfg['host'],cfg['mode']
    prior=None
    data=[]
    for k in range(1,completed+1):
        info=ev.stage(folder,plan,k)
        b=ev.read(folder/f'boundary-{k}.json')
        if mode!='adam' and k<10:
            require(b['history_positions']==4*sum(x[0] for x in sizes[k-1]) and b['history_energy']>0
                    and b['history_seconds']>0, 'Invalid input summary')
        if host=='inflora':
            n=4*sum(sizes[k-1][i][0] for i in plan.cal[k-1])
            require(all(info[x]['rows']==128 and info[x]['inputs']==n for x in ('opened','closed')),
                    'Wrong calibration size')
            from looplora.inflora import energy_threshold
            require(info['closed']['threshold']==energy_threshold(k,10),'Wrong DualGPM threshold')
        prior=_weights(folder,info,prior,host)
        data.append(dict(info,boundary=b))
    return data


def cloud(done,verified,sig,name,sampled):
    receipt=archive.cloud_receipt(done,verified,sig,name)
    require(verified['series']==digest(sampled) and receipt['records']==len(sampled)
            and receipt['scalars']==sum(map(len,sampled.values()))
            and receipt['metrics']==len({key for row in sampled.values() for key in row}),
            'Incomplete upload or different scalar schema')
    return {k:receipt[k] for k in ('name','state','metrics','scalars','records')}


def training(folder,plan,sizes,*,partial=False):
    from experiments.inflora_scaling import engine
    cfg=ev.read(folder/'manifest.json')
    arm=folder.name
    host,mode=arm.split('-')
    require(cfg==train.configuration(host,mode,plan.key,engine.identity(TAG)),'Training configuration drift')
    sig=digest(cfg)
    if mode!='adam':
        from .preflight import certified
        check=ev.read(train.root()/'preflight'/(arm+'.json'))
        certified(check)
        require(check['signature']==sig,'Mismatched validation model')
    tip=ev.read(folder/'tip.json')
    require(tip['signature']==sig and 0<tip['g']<=16000,'Wrong resume tip')
    if partial:
        events=train.records(folder/'events.jsonl',0,tip['g'])
    else:
        events=list(map(json.loads,(folder/'events.jsonl').read_bytes().splitlines()))
        require(tip['g']==16000 and tip['sha']==sha(folder/tip['file']),'Invalid final resume state')
    journal=digest(events)
    sampled={}
    verified=None
    if not partial:
        info=ev.read(folder/'complete.json')
        validate_finish(info,sig,journal,len(events))
        checkpoint=torch.load(folder/tip['file'],map_location='cpu',weights_only=True,mmap=True)
        require((checkpoint['g'],checkpoint['signature'],checkpoint['records'])==(16000,sig,journal),
                'Final checkpoint does not match the journal')
        weights=engine.fingerprints(checkpoint['native']['weights'],host=='lora')
        require(digest(weights)==ev.read(folder/'stage-10.json')['factors'],'Final weights differ')
        sampled=series(folder,sig)
        directory=train.root()/'swanlab'/f'loop-adam-{arm}-256k'
        verified=cloud(ev.read(directory/'complete.json'),ev.read(directory/'verified.json'),
                       sig,directory.name,sampled)
    else:
        info=dict(g=tip['g'],signature=sig,records=journal)
    require(len(events)<=len(plan.batches),'Extra events')
    for g,(row,group) in enumerate(zip(events,plan.batches[:len(events)],strict=True),1):
        check_event(row,g,mode,digest(group),len(group),sum(sizes[i][j][1] for i,j in group))
    counts=Counter(r.get('reason','native') for r in events)
    stages=_stages(folder,plan,sizes,tip['g']//1600,cfg)
    return dict(manifest=cfg,complete=info,stages=stages,reasons=dict(counts),tip=tip,swanlab=verified,
                sampled_points=len(sampled),scalars=sum(map(len,sampled.values()))),events


def _decoder(folder,code,locked):
    data=ev.read(folder/'decoders'/(code+'.json'))
    require(ev.decoder_id(data)==code and data['engine']=='vllm' and data['native']==locked.code_id()
            and data['config']==vars(ev.common.config(TAG)) and data['evaluate']==sha(ev.common.__file__)
            and data['deploy']==sha(Path(ev.common.__file__).with_name('deploy.py'))
            and data['base']==ev.common.base_identity(TAG),'Unmatched evaluation backend')
    return data


def decoded(root,arm,names,dev,training,tok):
    from experiments.inflora_scaling import evaluate as locked
    cells=[]
    driver=sha(ev.__file__)
    code=decoder=None
    for k in ev.wanted(arm,None):
        folder=root/arm/f'stage-{k}'
        projection=None
        for j,(name,rows) in enumerate(zip(names,dev,strict=True),1):
            if code is None:
                code=ev.read(folder/(name+'.json'))['source']['decoder']
                decoder=_decoder(root,code,locked)
            key=training['stages'][k-1]['weights'] if k else digest(decoder['base'])
            src=ev.source(arm,k,key,name,j,locked.EVAL_TOKENS[name],rows,code)
            header,items=ev.common.verify_file(folder,src,rows)
            ev.common.check_vllm(header,items,rows,tok)
            require(header['driver']==driver and header['hardware']=='NVIDIA A800-SXM4-40GB'
                    and header['torch']==decoder['torch'],'Mixed generation settings')
            if projection is None:
                projection=header['projection_sha256']
            require(header['projection_sha256']==projection,'Model changed between tasks')
            values=grade(name,rows,items,header['score'])
            for row,item,val in zip(rows,items,values,strict=True):
                val.update(archive.identity_flags(name,row,item['prediction']))
            cells.append(pack_cell(src,header,values))
    return dict(decoder=decoder,driver=driver,cells=cells)


def run(arms,train_only=False,partial=False,output=RECORDS):
    from experiments.inflora_scaling import protocol
    plan=protocol.plan(TAG,N)
    require(plan.key==train.SCHEDULE==digest(plan.batches),'Wrong reference schedule')
    sizes=protocol.lengths(TAG)
    names=protocol.settings(TAG)[2]
    dev=protocol.inputs(TAG,'dev')
    for examples,rows in zip(protocol.inputs(TAG,'train'),dev,strict=True):
        prompt_split(examples,rows)
        require(len(examples)==1600 and len(rows)==256,'Inconsistent data split')
    if not train_only and not partial:
        from transformers import AutoTokenizer
        tok=AutoTokenizer.from_pretrained(os.environ['LOOPLORA_OURO_SNAPSHOT'],trust_remote_code=True,
                                         local_files_only=True)
    for arm in arms:
        work={}
        events=[]
        if arm!='base':
            work,events=training(train.root()/arm,plan,sizes,partial=partial)
            print(arm,len(events),'audited updates',len(work['stages']),'stages',work['reasons'],flush=True)
        if train_only or partial:
            continue
        raw=decoded(train.root()/'eval',arm,names,dev,work,tok)
        body=dict(arm=arm,tag=TAG,budget=N,schedule=plan.key,tasks=names,training=work,**raw)
        if events:
            archive.save_gz(output/'logs'/(arm+'.json.gz'),events)
        archive.save_gz(output/(arm+'.json.gz'),body)
        print(arm,len(raw['cells']),'cells, verified and archived',flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('arms',nargs='+',choices=['base',*ARMS])
    parser.add_argument('--partial',action='store_true')
    parser.add_argument('--train-only',action='store_true')
    parser.add_argument('--output',type=Path,default=RECORDS)
    run(**vars(parser.parse_args()))
