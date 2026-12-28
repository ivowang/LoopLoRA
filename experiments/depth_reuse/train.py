"""Native sequential training with depth-conditional reuse and matched controls."""
import argparse
import json
import os
from pathlib import Path
import time

import torch

from experiments.lgr.train import records, write_stage, load_stage
from experiments.loop_adam.train import native_step, export
from experiments.loop_correction.prefix import SOURCE, load_backend, save
from experiments.loop_correction.train import audit_boundary, digest, sha, read_tip, write_tip, write
from looplora.depth_reuse import ReuseLinear, solve
from . import calibration

REUSE = ('ours', 'pooled', 'tied')
ARMS = ('inflora', 'r10', 'lora', *REUSE)


def checked_plan(plan, tasks, refs, n, expected_tokens):
    cuts = []
    previous = total = 0
    if len(refs) != len(tasks) or len(plan.ends) != len(tasks):
        raise ValueError('Incomplete curriculum')
    for (end, k), name, ref in zip(plan.ends.items(), tasks, refs, strict=True):
        groups = plan.batches[previous:end]
        if (k != len(cuts)+1 or k != int(ref['stage']) or not groups
                or any(not g or any(i != k-1 for i, j in g) for g in groups)):
            raise ValueError('Wrong stage order or mixed batch')
        total += sum(map(len, groups))
        target = int(ref['target_tokens'])
        audit_boundary(end, total, target, name, groups, plan.cal[k-1], ref)
        cuts.append((previous, end, total, target))
        previous = end
    if total != n or previous != len(plan.batches) or cuts[-1][-1] != expected_tokens:
        raise ValueError('Incomplete budget')
    return cuts


def combine(shared, directions):
    return torch.cat((shared.unsqueeze(0).expand(4, -1, -1), directions.to(shared)), dim=1)


def update_mean(previous, fresh, k):
    if (previous is None) != (k == 1) or (previous is not None and previous.keys() != fresh.keys()):
        raise ValueError('Missing or inconsistent historical statistics')
    if previous is None:
        return fresh
    # V can alias Q after loading a compact history. Update fresh independently.
    for name, value in fresh.items():
        value.lerp_(previous[name], (k-1)/k)
    return fresh


def journal(path, tip):
    past = records(path, 0, tip['g'] if tip else 0)
    if tip and digest(past) != tip['records']:
        raise ValueError('Unmatched event journal')
    tmp = path.with_suffix('.part')
    tmp.write_text(''.join(json.dumps(x, allow_nan=False)+'\n' for x in past))
    tmp.replace(path)
    return past


def validate_clock(g, previous, clock, continuous):
    if clock != (g if continuous else g-previous):
        raise ValueError('Unexpected optimizer clock')


def setup(e):
    """Install the depth-aware variant without mutating the global model class."""
    for t in e.backend.targets():
        prev = e.layers[t.name]
        if prev is not getattr(t.parent, t.attribute) or prev.updates:
            raise ValueError('Expected clean InfLoRA projection')
        layer = ReuseLinear(prev.base, e.bank.current_step)
        setattr(t.parent, t.attribute, layer)
        e.layers[t.name] = e.bank.inflora_projections[t.name] = layer
    e.check_base()


def begin(e, rows, arm, history):
    from experiments.inflora_scaling.engine import rank_stats
    start = time.monotonic()
    if arm == 'lora':
        return e.begin()
    if arm == 'r10':
        e.stage += 1
        torch.manual_seed(101*1009+e.stage)
        cov, count = e._collect(rows)
        e.bank.start_task(10, covariances=cov)
        del cov
        rec = dict(rows=len(rows), inputs=count,
                   projections={key:rank_stats(layer) for key, layer in e.layers.items()})
        e._host_memory()
        rec.update(parameters=e._optimizer(), seconds=time.monotonic()-start)
        return rec
    if arm not in REUSE or not e.stage:
        return e.begin(rows)
    if history is None or history.keys() != e.layers.keys():
        raise ValueError('Incomplete historical moments')
    with torch.random.fork_rng(devices=[0]):
        gradients = calibration.gradients(e, rows)
    gradient_seconds = time.monotonic()-start
    rec = e.begin(rows)
    stats = {}
    for key, layer in e.layers.items():
        proposal = solve(gradients.pop(key).cuda(), history[key], layer.subspace, arm)
        combined = combine(layer.input_factor, proposal.directions)
        layer.input_factor = None
        layer.output_factor = None
        layer.start_task(combined)
        stats[key] = dict(**proposal.metrics, predicted_gain=proposal.gain)
    rec.update(parameters=e._optimizer(), branch=stats, gradient_seconds=gradient_seconds,
               gradient_rows=len(rows), seconds=time.monotonic()-start)
    return rec


def save_moments(folder, history, k, sig):
    # Q and V share their input. Only alias tensors proven bitwise equal.
    layers = {}
    for name, value in history.items():
        key = name.replace('.v_proj', '.q_proj')
        layers[name] = history[key] if key != name and torch.equal(value, history[key]) else value
    path = folder/f'moments-{k}.pt'
    save(path, dict(stage=k, signature=sig, layers=layers))
    return dict(file=path.name, sha=sha(path), stage=k)


def read_moments(folder, desc, sig, count):
    if not count:
        if desc is not None:
            raise ValueError('Unmatched statistics')
        return None
    if not desc or desc['stage'] != count or sha(folder/desc['file']) != desc['sha']:
        raise ValueError('Invalid history receipt')
    obj = torch.load(folder/desc['file'], map_location='cpu', weights_only=True)
    if obj['stage'] != count or obj['signature'] != sig:
        raise ValueError('Unmatched history')
    return obj['layers']


def manifest(tag, n, arm, plan, deps):
    paths = ['experiments/depth_reuse/train.py','experiments/loop_adam/train.py',
             'experiments/lgr/train.py','experiments/loop_correction/train.py',
             'experiments/loop_correction/prefix.py','experiments/loop_correction/learn.py',
             'looplora/inflora_layer.py','looplora/inflora.py','looplora/training.py','looplora/backends.py']
    if arm in REUSE:
        paths += ['experiments/depth_reuse/calibration.py','looplora/depth_reuse.py']
    repo = Path(__file__).resolve().parents[2]
    return dict(tag=tag,budget=n,arm=arm,seed=101,depth=4,schedule=plan.key,source=SOURCE,
                deps=digest(deps), sources={p:sha(repo/p) for p in paths}, objective='CE4',
                clock='continuous' if arm=='lora' else 'stage',total_steps=len(plan.batches),
                lr=.0003 if arm=='lora' else .0005,rank=10 if arm=='r10' else 8,
                extra_rank=2 if arm in REUSE else 0,clip=1.,torch=str(torch.__version__))


def run(tag, arm, budget, pause=0, inspect=False):
    from experiments.inflora_scaling import engine, protocol as p
    from experiments.ouro_crg_full_sft.common import lock, log
    plan = p.plan(tag, budget)
    tasks = p.settings(tag)[2]
    refs = [r for r in p.read_csv(p.DOC/'stages.csv') if r['tag']==tag and int(r['budget'])==budget]
    cuts = checked_plan(plan, tasks, refs, budget, p.target(tag,budget))
    cfg = manifest(tag,budget,arm,plan,engine.identity(tag))
    sig = digest(cfg)
    folder = Path(os.environ['DEPTH_REUSE_ROOT'])/tag/str(budget)/arm
    plain = arm=='lora'
    reuse = arm in REUSE
    log('course',tag=tag,arm=arm,budget=budget,schedule=plan.key,cuts=cuts,signature=sig)
    if inspect:
        return
    with lock(folder/'train.lock'):
        path = folder/'manifest.json'
        if path.exists() and json.loads(path.read_text()) != cfg:
            raise ValueError('Changed protocol or sources on restart')
        write(path,cfg)
        tip = read_tip(folder,sig)
        past = journal(folder/'events.jsonl',tip)
        g = len(past)
        for end,k in plan.ends.items():
            if g >= end:
                load_stage(folder, k, sig)
        if (folder/'complete.json').exists():
            done = json.loads((folder/'complete.json').read_text())
            if g!=len(plan.batches) or done['signature']!=sig or done['records']!=digest(past):
                raise ValueError('Inconsistent completed training')
            log('verified',g=g)
            return
        if pause and g>=pause:
            return
        elapsed = peak = 0
        start = time.monotonic()
        with load_backend(tag) as backend:
            data = engine.train_data(tag,backend)
            e = engine.Learner(tag,backend,mixed=plain)
            if reuse:
                setup(e)
            opened = history = desc = None
            if tip:
                e.restore(tip['native'])
                elapsed, peak, opened, desc = tip['elapsed'],tip['peak'],tip['opened'],tip['moments']
                if reuse and g<len(plan.batches):
                    history = read_moments(folder, desc, sig, sum(g>=end for end in plan.ends))
                del tip
            examples = sum(x['rows'] for x in past)
            tokens = sum(x['tokens'] for x in past)
            torch.cuda.reset_peak_memory_stats()
            with (folder/'events.jsonl').open('a') as fp:
                for k,(previous,end,limit,target) in enumerate(cuts,1):
                    if g>=end:
                        continue
                    ids = plan.cal[k-1]
                    cal = [data[k-1][i] for i in ids]
                    if e.opt is None:
                        if g!=previous or (plain and g):
                            raise ValueError('Invalid optimizer reset')
                        opened = begin(e,cal,arm,history)
                    if e.stage != (1 if plain else k) or e.opt is None:
                        raise ValueError('Unexpected stage')
                    log('active',stage=k,task=tasks[k-1],step=g,params=opened['parameters'])
                    for group in plan.batches[g:end]:
                        rows = [data[i][j] for i,j in group]
                        stat = native_step(e,rows,None)
                        if stat['tokens']!=sum(len(x.target_ids) for x in rows):
                            raise ValueError('Changed loss token normalization')
                        g += 1
                        examples += len(rows)
                        tokens += stat['tokens']
                        event = dict(g=g, stage=k, rows=len(rows), batch=digest(group), **stat)
                        fp.write(json.dumps(event,allow_nan=False)+'\n')
                        past.append(event)
                        peak = max(peak,torch.cuda.max_memory_allocated())
                        if g%25==0 or g-previous in (1,2) or g==end:
                            fp.flush()
                            log('progress',g=g,stage=k,ce=round(stat['ce'],6),norm=round(stat['norm'],5),
                                elapsed=round(elapsed+time.monotonic()-start,2),peak_mib=round(peak/2**20))
                        if g==end:
                            clock, = {int(e.opt.state[x]['step']) for x in e.params}
                            validate_clock(g,previous,clock,plain)
                            if examples!=limit or tokens!=target:
                                raise ValueError('Exposure mismatch')
                            closed = None if plain else e.finish(cal)
                            e.check_base()
                            weights = export(e.weights(),plain)
                            factors = {name:[[engine.tensor_hash(a),engine.tensor_hash(b)] for a,b in v['updates']]
                                       for name,v in weights.items()}
                            write_stage(folder,k,weights,sig,g,examples,tokens,optimizer_step=clock,
                                        calibration=None if plain else digest(ids),factors=digest(factors),
                                        opened=opened,closed=closed)
                            history_seconds = 0.
                            if reuse and k<len(cuts):
                                now = time.monotonic()
                                history = update_mean(history,calibration.moments(e,cal),k)
                                desc = save_moments(folder,history,k,sig)
                                history_seconds = time.monotonic()-now
                            peak = max(peak, torch.cuda.max_memory_allocated())
                            write(folder/f'boundary-{k}.json',dict(stage=k,signature=sig,history_seconds=history_seconds,
                                  elapsed=elapsed+time.monotonic()-start,peak=peak))
                            log('committed',stage=k,examples=examples,tokens=tokens,history_seconds=history_seconds)
                        if g==end or g%400==0 or pause==g:
                            fp.flush()
                            write_tip(folder,sig,g,dict(native=e.snapshot(),opened=opened,records=digest(past),
                                elapsed=elapsed+time.monotonic()-start,peak=peak,moments=desc))
                            if desc:
                                for f in folder.glob('moments-*.pt'):
                                    if int(f.stem.split('-')[-1])<desc['stage']-1:
                                        f.unlink()
                            if pause==g and g<len(plan.batches):
                                log('paused',g=g)
                                return
            if g!=len(plan.batches) or examples!=budget or tokens!=cuts[-1][-1]:
                raise ValueError('Incomplete training')
            write(folder/'complete.json',dict(signature=sig,records=digest(past),g=g,examples=examples,
                                             tokens=tokens,elapsed=elapsed+time.monotonic()-start,peak=peak))
            log('complete',tag=tag,arm=arm,g=g,elapsed=round(elapsed+time.monotonic()-start,2))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('tag',choices=['ouro-trace','ouro-crg'])
    parser.add_argument('arm',choices=ARMS)
    parser.add_argument('--budget',type=int,default=256000,choices=[128000,256000])
    parser.add_argument('--pause',type=int,default=0)
    parser.add_argument('--inspect',action='store_true')
    run(**vars(parser.parse_args()))
