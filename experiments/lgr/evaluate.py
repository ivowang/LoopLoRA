"""Verified merged Q/V loading and common vLLM decoding for LGR and controls."""
import argparse
from functools import lru_cache
from importlib.metadata import version
import json
import os
from pathlib import Path
import time

import torch

from experiments.long_training_retention.catalog import digest, require, sha
from experiments.long_training_retention.measure import grade
from experiments.loop_correction import evaluate as common

TAG = "ouro-crg"
SERIAL_SOURCE = 'ac6301d3fd2ab7fd9c791521e334d7d3b88a3b08'
CONTROLS = ('inflora', 'mixed', 'serial', 'fisher')
# Evaluation runs in a vLLM environment without the training-time solver.
ARMS = ('loop', 'tied', 'loop-sep', 'tied-sep', 'sample', 'plain', 'replay')


def deployment(scope, arm):
    if scope == 'control' and arm in CONTROLS:
        return arm, 'plain' if arm == 'serial' else arm
    if scope in ('fork', 'stream') and arm in ARMS:
        return f'{scope}-{arm}', 'inflora'
    raise ValueError("Unsupported scope or method")


@lru_cache(maxsize=3)
def serial_loader(n):
    from experiments.loop_correction import serial_reference as serial
    return serial.loader({n:serial.published(n, SERIAL_SOURCE)})


def control_stage(arm, n, k):
    deployment('control', arm)
    wanted('control', [k], arm)
    if arm == 'serial':
        return serial_loader(n)('plain', TAG, n, k)
    return common.checkpoint(arm, TAG, n, k)


def wanted(scope, stages, arm=None):
    allowed = {'fork': [8, 9], 'stream': list(range(1,11)),
               'control': [10] if arm == 'mixed' else list(range(1,11))}[scope]
    stages = allowed if stages is None else stages
    if not stages or len(set(stages)) != len(stages) or not set(stages).issubset(allowed):
        raise ValueError("Unexpected evaluation stage")
    return stages


def candidate_stage(folder, scope, arm, n, k, schedule):
    cfg = json.loads((folder/'manifest.json').read_text())
    key = folder/f'stage-{k}.pt'
    meta = json.loads(key.with_suffix('.json').read_text())
    require(cfg['tag']==TAG and cfg['budget']==n and cfg['arm']==arm and cfg['scope']==scope
            and cfg['depth']==4 and cfg['schedule']==schedule and k in wanted(scope,None)
            and meta['signature']==digest(cfg) and meta['stage']==k and meta['g']==n//160*k
            and meta['examples']==n//10*k and meta['weights']==sha(key), "Checkpoint mismatch")
    return torch.load(key, weights_only=True, map_location='cpu'), meta['weights']


def run(scope, arms, n, stages):
    from experiments.inflora_scaling import evaluate as ev, protocol
    from experiments.ouro_crg_full_sft.common import lock, log, write
    require(os.environ["CUDA_VISIBLE_DEVICES"] in ("0","1","2","3") and torch.cuda.device_count()==1,
            "Expected exactly one approved GPU")
    base = Path(os.environ['LGR_ROOT'])
    dest = base/'eval'/'vllm'
    schedule = protocol.plan(TAG,n).key
    names = ev.settings(TAG)[2]
    dev = ev.inputs(TAG, 'dev')
    require(len(dev)==10 and all(len(rows)==256 for rows in dev), "Changed panel")
    decoder = dict(native=ev.code_id(), deploy=sha(common.__file__.replace("evaluate.py","deploy.py")),
                   evaluate=sha(common.__file__), engine='vllm', torch=str(torch.__version__),
                   transformers=version("transformers"), base=common.base_identity(TAG),
                   vllm=version("vllm"), sources=common.implementation(TAG),config=vars(common.config(TAG)))
    code = digest(decoder)
    write(dest/'decoders'/(code+'.json'), decoder)
    with common.engines(TAG, 'vllm', ev) as (backend, worker):
        for arm in arms:
            method, layout = deployment(scope,arm)
            for k in wanted(scope, stages,arm):
                if scope == 'control':
                    state, key = control_stage(arm,n,k)
                else:
                    state, key = candidate_stage(base/scope/str(n)/arm,scope,arm,n,k,schedule)
                out = dest/method/TAG/str(n)/f'stage-{k}'
                # The serialization is a list of ordinary (A, B) pairs, in the same
                # order and FP32 sum-before-cast convention as the InfLoRA reader.
                with lock(out/'worker.lock'), common.installed(backend,worker,state,layout,4) as folded:
                    for j, (name, rows) in enumerate(zip(names, dev, strict=True), 1):
                        cap = ev.EVAL_TOKENS[name]
                        src = dict(task=name, position=j, model=key, kind='primary', engine='vllm',
                                   tag=TAG,budget=n,method=method,k=k,depth=4,decoder=code,
                                   cap=cap,ids=digest([r['id'] for r in rows]))
                        if not (out/(name+'.json')).exists():
                            torch.cuda.reset_peak_memory_stats()
                            start = time.monotonic()
                            items, extra = common.generate_vllm(backend,worker,rows,cap)
                            extra.update(elapsed=time.monotonic()-start,projection_sha256=folded,
                                         hardware=torch.cuda.get_device_name(),torch=str(torch.__version__),
                                         gpu=str(torch.cuda.get_device_properties(0).uuid),
                                         peak=torch.cuda.max_memory_allocated(),driver=sha(__file__))
                            common.store_file(out,src,rows,items,extra)
                        rec, items = common.verify_file(out,src,rows)
                        require(folded==rec['projection_sha256'], "Folded projection mismatch")
                        common.check_vllm(rec,items,rows,backend.tokenizer)
                        grade(name,rows,items,rec['score'])
                        log('scored', method=method, k=k,j=j,task=name,percentage=rec['score']*100)
                del state


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('scope', choices=['stream','fork','control'])
    parser.add_argument('n', type=int)
    parser.add_argument('arms', nargs='+')
    parser.add_argument('--stages', nargs='+', type=int)
    run(**vars(parser.parse_args()))
