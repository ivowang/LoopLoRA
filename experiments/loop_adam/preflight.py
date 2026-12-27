"""Disposable native equivalence, stage transition and checkpoint tests on GPU."""
import argparse
import gc
import json
import time

import torch

from experiments.loop_correction.train import write
from experiments.loop_correction.prefix import load_backend
from .train import N, TAG, HOSTS, root, native_step, curriculum, digest, configuration
from .optimizer import Trainer


def certified(r):
    if (not r['first_equal'] or not r['exact_resume'] or r['mask_positions']!=526380
            or r['history_questions']!=1600 or r['post_steps']<4
            or not 0<=r['max_norm_error']<=1e-5 or not 0<=r['max_gain_error']<=1e-5
            or r['positive_changes'] or not 0<=r['accepted']<=r['post_steps']):
        raise ValueError('Invalid disposable trajectory')


def run(host,mode):
    from experiments.inflora_scaling import engine, protocol
    from experiments.inflora_scaling.preflight import same,copy_state
    protocol_id=configuration(host,mode,protocol.plan(TAG,N).key,engine.identity(TAG))
    all_tasks,order,_=curriculum(N)
    start=time.monotonic()
    with load_backend(TAG) as backend:
        data=engine.train_data(TAG,backend)
        e=engine.Learner(TAG,backend,mixed=host=='lora')

        def cal(j):
            return [data[j][i] for i in order[j][:128]]

        def batch(j,b):
            return [data[i][x] for i,x in all_tasks[j]['groups'][b]]

        def move(j,b,tr):
            s=native_step(e,batch(j,b),tr)
            print(j,b,json.dumps(s),flush=True)
            return s

        e.begin(None if e.mixed else cal(0))
        initial=copy_state(e.snapshot())
        reference=[move(0,b,None) for b in range(4)]
        trained=copy_state(e.snapshot())
        e.restore(initial)
        trainer=Trainer(e,mode,None)
        trainer.begin(1)
        first=[move(0,b,trainer) for b in range(4)]
        first_equal=(all(all(s[k]==t[k] for k in s) for s,t in zip(reference,first,strict=True))
                     and same(trained,copy_state(e.snapshot())))
        if not first_equal:
            raise ValueError('Changed native trajectory without history')
        if not e.mixed:
            e.finish(cal(0))
        metadata=trainer.finish(1,data[0])
        print('calibration',metadata,flush=True)
        if not e.mixed:
            e.begin(cal(1))
        trainer.begin(2)
        post=[move(1,0,trainer)]
        source,extra=copy_state(e.snapshot()),trainer.state()
        for b in range(1,4):
            post.append(move(1,b,trainer))
        ref_state=copy_state(e.snapshot())
        ref_m=None if trainer.m is None else trainer.m.cpu()
        del trainer
        gc.collect()
        e.restore(source)
        trainer=Trainer(e,mode,None,extra)
        del extra
        trainer.begin(2)
        tail=[move(1,b,trainer) for b in range(1,4)]
        resume=(same(post[1:],tail) and same(ref_state,copy_state(e.snapshot()))
                and same(ref_m,None if trainer.m is None else trainer.m.cpu()))
        # Stress-test the largest sequence batch separately, never serialize this trajectory.
        j,b=max(((j,b) for j in range(10) for b in range(1600)),
                key=lambda x:len(batch(*x))*max(len(v.ids) for v in batch(*x)))
        stress=move(j,b,trainer)
        all_moves=post+[stress]
        result=dict(host=host,mode=mode,signature=digest(protocol_id),first_equal=first_equal,exact_resume=resume,
            history_questions=metadata['history_questions'],mask_positions=metadata['history_positions'],
            post_steps=len(post),accepted=sum(s.get('accepted',False) for s in post),
            positive_changes=sum(s.get('change',0)>0 for s in all_moves),
            max_split_error=max(s.get('split_error',0) for s in all_moves+first),
            max_gain_error=max(s.get('gain_error',0) for s in all_moves),
            max_norm_error=max(s.get('norm_error',0) for s in all_moves),stress=stress,
            peak=torch.cuda.max_memory_allocated(),seconds=time.monotonic()-start)
        certified(result)
        write(root()/'preflight'/f'{host}-{mode}.json',result)
        print(json.dumps(result),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('host',choices=HOSTS)
    p.add_argument('mode',choices=['loop','global','sample','penalty'])
    run(**vars(p.parse_args()))
