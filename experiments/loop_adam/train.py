"""One native continuous LoRA or task-local InfLoRA stream. No task ID at inference."""
import argparse
import json
import math
import os
from pathlib import Path
import time

import torch

from experiments.lgr.train import curriculum, records, load_stage, write_stage, sealed, tally
from experiments.loop_correction.learn import retain_layers
from experiments.loop_correction.prefix import SOURCE, load_backend
from experiments.loop_correction.train import digest, read_tip, sha, write, write_tip

TAG, N = 'ouro-crg', 256000
SCHEDULE = '959aa7c8a5c7da7ffb8fc3b8c7d5f519c4778748d0f60ad6f92f44a57c7cc7ee'
HOSTS = ('lora', 'inflora')
MODES = ('adam', 'loop', 'global', 'sample', 'penalty')
RETAIN = 78000


def root():
    return Path(os.environ['LOOP_ADAM_ROOT'])


def configuration(host, mode, key, deps):
    if host not in HOSTS or mode not in MODES or key != SCHEDULE:
        raise ValueError('Unknown optimizer, host or curriculum')
    repo = Path(__file__).resolve().parents[2]
    files = ['experiments/loop_adam/train.py', 'experiments/lgr/train.py',
             'experiments/loop_correction/prefix.py', 'experiments/loop_correction/train.py',
             'experiments/loop_correction/learn.py', 'looplora/training.py',
             'looplora/inflora.py', 'looplora/inflora_layer.py', 'looplora/lora.py']
    if mode != 'adam':
        files += ['experiments/loop_adam/optimizer.py', 'looplora/loop_adam_history.py',
                  'looplora/loop_adam.py']
    return dict(tag=TAG, budget=N, seed=101, schedule=key, source=SOURCE, deps=digest(deps),
                host=host, mode=mode, arm=f'{host}-{mode}', scope='paired',
                optimizer='continuous_adamw' if host=='lora' else 'stage_adamw',
                lr=.0003 if host=='lora' else .0005, depth=4, rank=8, clip=1,
                objective='CE4 + normalized historical response' if mode=='penalty' else 'CE4',
                history_rows=0 if mode=='adam' else 1600, total_steps=16000, retain=RETAIN,
                sources={f:sha(repo/f) for f in files}, torch=str(torch.__version__))


def export(weights, plain):
    """One serialization for the existing FP32 sum-before-cast evaluator."""
    if not plain:
        return weights
    out = {}
    for key, layer in weights.items():
        w, = layer['all']['branches']
        out[key] = dict(subspace=None, updates=[(w['a'], w['b'])])
    return out


def restore_events(path, tip):
    g = tip['g'] if tip else 0
    past = records(path, 0, g)
    if tip and (digest(past) != tip['records'] or not 0 <= g <= 16000):
        raise ValueError('Event digest or step count mismatch')
    tmp = path.with_suffix('.part')
    tmp.write_text(''.join(json.dumps(x, allow_nan=False)+'\n' for x in past))
    tmp.replace(path)
    return past


def check_boundary(task, k, g, examples, tokens, clock, plain):
    if (g, examples, tokens, clock) != (1600*k, 25600*k, task['tokens'], g if plain else 1600) or g != task['end']:
        raise ValueError('Cumulative tokens, examples or optimizer clock mismatch')


def native_step(e, rows, trainer):
    before = torch.nn.utils.parameters_to_vector(e.params).detach() if trainer is None else None
    with retain_layers(e.backend.model.model.layers, len(rows)*max(len(x.ids) for x in rows), RETAIN):
        if trainer is not None:
            return trainer.step(rows)
        stats = e.step(rows)
    with torch.no_grad():
        move = torch.nn.utils.parameters_to_vector(e.params)-before
        stats.update(motion=float(move.norm()))
    return stats


def run(host, mode, pause=0):
    from experiments.inflora_scaling import engine, protocol
    from experiments.inflora_scaling.train import check_stage
    from experiments.ouro_crg_full_sft.common import lock, log
    plan = protocol.plan(TAG, N)
    tasks, order, key = curriculum(N)
    if any(list(ids[:128])!=list(cal) for ids,cal in zip(order,plan.cal,strict=True)):
        raise ValueError('Wrong InfLoRA calibration IDs')
    cfg = configuration(host,mode,key,engine.identity(TAG))
    sig = digest(cfg)
    plain = host=='lora'
    folder = root()/cfg['arm']
    with lock(folder/'train.lock'):
        path = folder/'manifest.json'
        if path.exists() and json.loads(path.read_text()) != cfg:
            raise ValueError('Protocol or code changed on restart')
        if sealed(folder,sig,0,16000):
            for k in range(1,11):
                load_stage(folder,k,sig)
            log('verified', signature=sig)
            return
        write(path,cfg)
        log('start',arm=cfg['arm'],signature=sig,device=torch.cuda.get_device_name())
        with load_backend(TAG) as backend:
            data = engine.train_data(TAG,backend)
            e = engine.Learner(TAG,backend,mixed=plain)
            tip = read_tip(folder,sig)
            stream = folder/'events.jsonl'
            past = restore_events(stream,tip)
            g = len(past)
            opened = None
            elapsed = peak = 0
            if tip:
                e.restore(tip['native'])
                opened,elapsed,peak = tip['opened'],tip['elapsed'],tip['peak']
                for k in range(1,g//1600+1):
                    load_stage(folder,k,sig)
            trainer = None
            if mode!='adam':
                from .optimizer import Trainer
                trainer = Trainer(e,mode,folder,tip['custom'] if tip else None)
            del tip
            examples = sum(item['rows'] for item in past)
            tokens = sum(item['tokens'] for item in past)
            start = time.monotonic()
            torch.cuda.reset_peak_memory_stats()
            with stream.open('a') as fp:
                for k,task in enumerate(tasks,1):
                    if g >= task['end']:
                        continue
                    ids = plan.cal[k-1]
                    cal = [data[k-1][j] for j in ids]
                    if e.opt is None:
                        if g!=1600*(k-1) or (plain and g):
                            raise ValueError('Unexpected optimizer reset')
                        opened = e.begin(None if plain else cal)
                    if e.stage != (1 if plain else k) or e.opt is None:
                        raise ValueError('Unexpected host stage')
                    if trainer is not None:
                        trainer.begin(k)
                    previous = None if plain else engine.fingerprints(e.weights(),False)
                    log('active',k=k,g=g,task=task['task'],params=opened['parameters'])
                    for group in task['groups'][g-1600*(k-1):]:
                        rows = [data[i][j] for i,j in group]
                        stats = native_step(e,rows,trainer)
                        if stats['micro']!=1 or not all(math.isfinite(stats[j]) for j in ('ce','norm','motion')):
                            raise ValueError('Unexpected microbatch or nonfinite step')
                        g += 1
                        examples += len(rows)
                        tokens += stats['tokens']
                        event = dict(g=g,stage=k,rows=len(rows),batch=digest(group),**stats)
                        fp.write(json.dumps(event,allow_nan=False)+'\n')
                        past.append(event)
                        peak = max(peak,torch.cuda.max_memory_allocated())
                        if g%25==0 or g%1600 in (1,2):
                            fp.flush()
                            log('progress',g=g,ce=round(stats['ce'],6),norm=round(stats['norm'],4),
                                elapsed=round(elapsed+time.monotonic()-start,3),peak_mib=round(peak/2**20),
                                accepted=stats.get('accepted'))
                        end = g==task['end']
                        if end:
                            clocks = {int(e.opt.state[p]['step']) for p in e.params}
                            clock, = clocks
                            check_boundary(task,k,g,examples,tokens,clock,plain)
                            tally(past[g-1600:g],task['groups'],data,k)
                            closed = None if plain else e.finish(cal)
                            e.check_base()
                            weights = e.weights()
                            keys = engine.fingerprints(weights,plain)
                            if not plain:
                                check_stage(opened,closed,previous,keys)
                            write_stage(folder,k,export(weights,plain),sig,g,examples,tokens,
                                        opened=opened, closed=closed, optimizer_step=clock, factors=digest(keys),
                                        calibration=None if plain else digest(ids))
                            info = {} if trainer is None else trainer.finish(k,data[k-1])
                            peak = max(peak, torch.cuda.max_memory_allocated())
                            write(folder/f'boundary-{k}.json',dict(signature=sig,stage=k,elapsed=elapsed+time.monotonic()-start,
                                                                 peak=peak,**info))
                            log('stage',k=k,examples=examples,tokens=tokens,factors=digest(keys),**info)
                        if end or g%400==0 or pause==g:
                            fp.flush()
                            write_tip(folder,sig,g,dict(native=e.snapshot(),opened=opened,
                                custom=None if trainer is None else trainer.state(),
                                records=digest(past),elapsed=elapsed+time.monotonic()-start,peak=peak))
                            if pause==g and g<16000:
                                log('paused',g=g)
                                return
            if (g,examples,tokens)!=(16000,256000,4616784):
                raise ValueError('Incomplete training stream')
            write(folder/'complete.json',dict(signature=sig,g=g,examples=examples,tokens=tokens,records=digest(past),
                                              elapsed=elapsed+time.monotonic()-start,peak=peak))
            log('complete',arm=cfg['arm'],g=g,elapsed=elapsed+time.monotonic()-start)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('host',choices=HOSTS)
    parser.add_argument('mode',choices=MODES)
    parser.add_argument('--pause',type=int,default=0)
    run(**vars(parser.parse_args()))
