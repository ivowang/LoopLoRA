"""Merged Ouro vLLM inference for verified stage snapshots and the frozen base."""
import argparse
from importlib.metadata import version
import json
import os
from pathlib import Path
import time

import torch

from experiments.long_training_retention.catalog import digest, require, sha
from experiments.long_training_retention.measure import grade
from experiments.loop_correction import evaluate as common
from .tracking import ARMS

TAG='ouro-crg'
N=256000
TOKENS=(122704,176608,1356864,1713152,2505152,2556352,3237552,4160080,4313616,4616784)


def read(path):
    return json.loads(path.read_text())


def wanted(arm,stages):
    require(arm in (*ARMS,'base'),'Unknown run')
    allowed=[0] if arm=='base' else list(range(1,11))
    if stages is None:
        return allowed
    require(len(stages)>0 and len(set(stages))==len(stages) and set(stages)<=set(allowed),'Invalid stages')
    return stages


def stage(folder,plan,k):
    """A stage can be decoded while later training continues, only after tip advancement."""
    arm=folder.name
    require(arm in ARMS and 1<=k<=10,'Unexpected checkpoint')
    cfg=read(folder/'manifest.json')
    sig=digest(cfg)
    host,mode=arm.split('-')
    plain=host=='lora'
    expected=dict(arm=arm,host=host,mode=mode,tag=TAG,budget=N,seed=101,depth=4,rank=8,
                  lr=.0003 if plain else .0005,total_steps=16000,schedule=plan.key)
    require(all(cfg[name]==val for name,val in expected.items()),'Mismatched host, policy or schedule')
    tip=read(folder/'tip.json')
    require(tip['signature']==sig and 1600*k<=tip['g']<=16000,'Stage is not committed')
    b=read(folder/f'boundary-{k}.json')
    require(b['signature']==sig and b['stage']==k and
            b.get('history_questions',0)==(1600 if k<10 and mode!='adam' else 0),
            'Missing or changed historical calibration')
    path=folder/f'stage-{k}.pt'
    info=read(path.with_suffix('.json'))
    expected=dict(stage=k,signature=sig,g=k*1600,examples=k*25600,tokens=TOKENS[k-1],
                  optimizer_step=k*1600 if plain else 1600,weights=sha(path),
                  calibration=None if plain else digest(plan.cal[k-1]))
    require(all(info[key]==val for key,val in expected.items()),'Invalid weights or stage data')
    return info


def decoder(ev):
    return dict(native=ev.code_id(),deploy=sha(Path(common.__file__).with_name('deploy.py')),
                evaluate=sha(common.__file__),engine='vllm',torch=str(torch.__version__),
                transformers=version('transformers'),base=common.base_identity(TAG),
                vllm=version('vllm'),sources=common.implementation(TAG),config=vars(common.config(TAG)))


def decoder_id(spec):
    code=digest(spec)
    require(code=='7a5f47be70cbdf05b3039e434603d0516e449c808efbb1bae51ddbc22fdec914',
            'Expected the reference Ouro CRG 256k vLLM environment')
    return code


def source(arm,k,key,name,j,cap,rows,code):
    return dict(method=arm,k=k,model=key,task=name,position=j,cap=cap,ids=digest([r['id'] for r in rows]),
                depth=4,tag=TAG,budget=N,engine='vllm',kind='primary',decoder=code)


def run(arms,stages=None):
    from experiments.inflora_scaling import evaluate as ev, protocol
    from experiments.ouro_crg_full_sft.common import lock, log, write
    require(os.environ.get('CUDA_VISIBLE_DEVICES') in ('0','1','2','3') and
            os.environ['CUDA_DEVICE_ORDER']=='PCI_BUS_ID' and torch.cuda.device_count()==1,'Expected one local GPU')
    root=Path(os.environ['LOOP_ADAM_ROOT'])
    output=root/'eval'
    plan=protocol.plan(TAG,N)
    names=ev.settings(TAG)[2]
    dev=ev.inputs(TAG,'dev')
    require(len(names)==len(dev)==10 and all(len(x)==256 for x in dev),'Wrong dev panel')
    spec=decoder(ev)
    code=decoder_id(spec)
    # Content-addressed and atomically replaced, even with concurrent writers.
    write(output/'decoders'/(code+'.json'),spec)
    with common.engines(TAG,'vllm',ev) as (backend,worker):
        for arm in arms:
            for k in wanted(arm,stages):
                if arm=='base':
                    key,layout,state=digest(spec['base']),'base',{}
                else:
                    key=stage(root/arm,plan,k)['weights']
                    # Both hosts export lists of raw (A, B) pairs in stage order.
                    layout='inflora'
                    state=torch.load(root/arm/f'stage-{k}.pt',map_location='cpu',weights_only=True)
                out=output/arm/f'stage-{k}'
                with lock(out/'worker.lock'), common.installed(backend,worker,state,layout,4) as folded:
                    for j,(name,rows) in enumerate(zip(names,dev,strict=True),1):
                        cap=ev.EVAL_TOKENS[name]
                        src=source(arm,k,key,name,j,cap,rows,code)
                        if not (out/(name+'.json')).exists():
                            torch.cuda.reset_peak_memory_stats()
                            start=time.monotonic()
                            items,extra=common.generate_vllm(backend,worker,rows,cap)
                            extra.update(elapsed=time.monotonic()-start,projection_sha256=folded,
                                         hardware=torch.cuda.get_device_name(),torch=str(torch.__version__),
                                         gpu=str(torch.cuda.get_device_properties(0).uuid),
                                         peak=torch.cuda.max_memory_allocated(),driver=sha(__file__))
                            common.store_file(out,src,rows,items,extra)
                        rec,items=common.verify_file(out,src,rows)
                        require(rec['projection_sha256']==folded and rec['driver']==sha(__file__),
                                'Changed projection or evaluation code')
                        common.check_vllm(rec,items,rows,backend.tokenizer)
                        grade(name,rows,items,rec['score'])
                        log('scored',arm=arm,k=k,position=j,task=name,score=rec['score']*100)
                del state


if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('arms',nargs='+',choices=[*ARMS,'base'])
    cli.add_argument('--stages',nargs='+',type=int)
    run(**vars(cli.parse_args()))
