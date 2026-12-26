"""Matched Ouro CRG stage forks and complete continual learning trajectories."""
import argparse
import json
import math
import os
from pathlib import Path
import time

import torch

from experiments.loop_correction.prefix import load_backend, load_prefix, save, SOURCE
from experiments.loop_correction.train import digest, write, sha, read_tip, write_tip, audit_boundary
from looplora.lgr import SplitAdam, combine
from .memory import selection, sample
from .model import Bank, assemble, capture, loss_grad, old_response, measure
from .optim import candidate, geometry

TAG = 'ouro-crg'
BUDGETS = (64000, 128000, 256000)
ARMS = ('loop', 'tied', 'loop-sep', 'tied-sep', 'sample', 'plain', 'replay')
EPS = .01
RETAIN = 84000


def stages(scope):
    if scope == 'stream':
        return list(range(2, 11))
    if scope == 'fork':
        return [9]
    raise ValueError("Unknown study")


def validate(stage, steps, count, n):
    if not 1 <= stage <= 10 or n not in BUDGETS or steps != n//160 or count != n//10:
        raise ValueError("Wrong stage or training budget")


def sliced(state, counts):
    return {key: dict(updates=item['updates'][:counts[key]], subspace=None) for key, item in state.items()}


def serialized(memory):
    return [(i, j, a.clone(), b.clone()) for (i, j), (a, b) in sorted(memory.items())]


def restore_memory(items):
    return {(i, j): (a, b) for i, j, a, b in items}


def records(path, previous, current):
    if current < previous:
        raise ValueError("Nonmonotone checkpoint")
    out = []
    if current > previous:
        with path.open() as stream:
            for g in range(previous + 1, current + 1):
                r = json.loads(stream.readline())
                if r['g'] != g:
                    raise ValueError("Event stream mismatch")
                out.append(r)
    return out


def partition(arm):
    if arm not in ARMS:
        raise ValueError("Unknown arm")
    return arm.split('-')[0] if arm not in ('replay', 'plain') else 'tied'


def step(arm, bank, w, opt, rows, old, refs, rng, *, retain, check):
    kind = partition(arm)
    raw, ce = loss_grad(bank, w, rows, kind == 'sample', retain)
    grad = combine(raw, kind)
    stat = dict(ce=ce, **geometry(raw.sum(0)))
    if arm != 'plain':
        cost, h, probe = old_response(bank, w, old, refs, rng, retain)
        if arm == 'replay':
            grad.add_(h.sum(1).mean(0))
            stat['risk'] = cost.tolist()
    steps, norm = opt.update(grad)
    stat['norm'] = float(norm)
    if not math.isfinite(ce + stat['norm']):
        raise ArithmeticError("Non-finite task data")
    scale = 1.
    if arm in ('replay', 'plain'):
        move = steps.sum(0)
    else:
        move, info = candidate(steps, grad.sum(0), cost, h, probe, EPS, arm.endswith('-sep'))
        stat.update(info)
        if check:
            # Fresh true forwards on exactly the same train probes. Include zero
            # as a fallback when no finite positive trial clears the envelope.
            bound = cost.clamp_min(EPS) + 1.e-6
            for scale in (1., .5, .25, .125, 0.):
                observed = measure(bank, w + move.view_as(w) * scale, old, refs) if scale else cost
                if (observed <= bound).all():
                    break
            stat['measured'] = observed.tolist()
    delta = move.view_as(w) * scale
    before = w.clone()
    w.add_(delta)
    stat.update(scale=scale, motion=float((w-before).norm()))
    if not math.isfinite(stat['motion']):
        raise ArithmeticError("Non-finite proposal")
    return stat


def root():
    return Path(os.environ['LGR_ROOT'])


def get_work(scope, arm, n, base=None):
    stages(scope)
    partition(arm)
    if n not in BUDGETS:
        raise ValueError("Only long budgets")
    return (root() if base is None else base)/scope/str(n)/arm


def write_stage(folder, k, state, signature, g, examples, tokens, **extra):
    dest = folder/f'stage-{k}.pt'
    save(dest, state)
    write(dest.with_suffix('.json'), dict(signature=signature, stage=k, g=g, examples=examples,
                                          tokens=tokens, weights=sha(dest), **extra))


def load_stage(folder, k, signature):
    dest = folder/f'stage-{k}.pt'
    rec = json.loads(dest.with_suffix('.json').read_text())
    if rec['signature'] != signature or rec['stage'] != k or rec['weights'] != sha(dest):
        raise ValueError("Unverified stage")
    return torch.load(dest, weights_only=True, map_location='cpu')


def opening(scope, n):
    """Restrict a verified immutable source to its actually consumed prefix."""
    if scope == 'fork':
        from experiments.loop_correction.deploy import reference
        state, counts, info = reference('inflora', TAG, n)
        return sliced(state, counts[7]), counts[:8], dict(method='inflora', keys=info['hashes'][:8])
    info, native = load_prefix(TAG, n)
    state = {}
    for name, item in native['weights'].items():
        part, = item['all']['branches']
        state[name] = dict(updates=[(part['a'], part['b'])], subspace=None)
    return state, [{name: 1 for name in state}], dict(method='lora', keys=[info['state_sha']])


def curriculum(n):
    from experiments.inflora_scaling import protocol as p
    plan = p.plan(TAG, n)
    refs = [r for r in p.read_csv(p.DOC/'stages.csv') if r['tag']==TAG and int(r['budget'])==n]
    if len(refs) != 10 or list(plan.ends.values()) != list(range(1, 11)):
        raise ValueError("Unexpected CRG curriculum")
    result = []
    prev = 0
    order = []
    for g, k in plan.ends.items():
        rec = refs[k-1]
        rows = plan.batches[prev:g]
        ids = [j for group in rows for i, j in group if i == k-1]
        validate(k, len(rows), len(ids), n)
        if len(ids) != sum(map(len, rows)) or len(set(ids)) != 1600:
            raise ValueError("Unexpected mixed stage or missing training ID")
        audit_boundary(g, k*(n//10), int(rec['target_tokens']), p.settings(TAG)[2][k-1],
                       rows, plan.cal[k-1], rec)
        order.append(ids)
        result.append(dict(groups=rows, task=rec['task'], tokens=int(rec['target_tokens']), end=g))
        prev = g
    if result[-1]['tokens'] != p.target(TAG, n):
        raise ValueError("Wrong total tokens")
    return result, order, plan.key


def fingerprints():
    parent = Path(__file__).resolve().parents[2]
    files = ['looplora/lgr.py','looplora/lgr_solve.py']
    files += ['experiments/lgr/'+name+'.py' for name in ('train','memory','model','optim')]
    files += ['experiments/loop_correction/'+name+'.py' for name in ('prefix','train','deploy','learn')]
    return {f: sha(parent/f) for f in files}


def specification(scope, arm, n, start, schedule, deps):
    from importlib.metadata import version
    return dict(scope=scope, arm=arm, tag=TAG, budget=n, seed=101, schedule=schedule,
                initial=start, deps=digest(deps), source=SOURCE, depth=4, lr=.0003, rank=8,
                objective='CE4 + mean exit risk' if arm=='replay' else 'CE4', clip=1, optimizer='stage AdamW', eps=EPS, check_every=16,
                cap=256, top=32, retain=RETAIN, versions={m: version(m) for m in ('scipy','clarabel','numpy')},
                sources=fingerprints(), total_steps=len(stages(scope))*n//160)


def teacher_set(bank, data, order, state, counts):
    ids = selection(order, len(counts))
    memory = {}
    for i, keys in enumerate(ids):
        bank.install(sliced(state, counts[i]))
        t = capture(bank, [data[i][j] for j in keys])
        memory.update({(i, j): row for j, row in zip(keys, t, strict=True)})
    return memory


def extend(bank, data, order, memory, k):
    ids = selection(order, k)
    new = {(i,j):memory[i,j] for i in range(k-1) for j in ids[i]}
    refs = capture(bank, [data[k-1][j] for j in ids[-1]])
    new.update({(k-1,j):row for j,row in zip(ids[-1],refs,strict=True)})
    return new


def tally(events, groups, data, k):
    count = tokens = 0
    for e, batch in zip(events, groups, strict=True):
        n = sum(len(data[i][j].target_ids) for i,j in batch)
        if (e['stage'] != k or e['rows'] != len(batch) or e['tokens'] != n or e['batch'] != digest(batch)
                or not all(math.isfinite(e[s]) and e[s] >= 0 for s in ('ce','norm','motion'))):
            raise ValueError("Training event mismatch")
        count += len(batch)
        tokens += n
    return count, tokens


def sealed(folder, signature, offset, steps):
    record = folder/'complete.json'
    if not record.exists():
        return False
    meta = json.loads(record.read_text())
    if meta['signature'] != signature or meta['g'] != offset + steps:
        raise ValueError("Unexpected completion marker")
    committed = records(folder/'events.jsonl', offset, meta['g'])
    if digest(committed) != meta['records']:
        raise ValueError("Corrupt completed log")
    return True


def run(scope, arm, n, *, pause=0):
    from experiments.inflora_scaling import engine
    from experiments.ouro_crg_full_sft.common import lock, log
    plan, order, key = curriculum(n)
    initial, counts, info = opening(scope, n)
    manifest = specification(scope, arm, n, info, key, engine.identity(TAG))
    sig = digest(manifest)
    where = get_work(scope, arm, n)
    start = len(counts)
    offset = plan[start-1]['end']
    with lock(where/'train.lock'):
        cfg = where/'manifest.json'
        if cfg.exists() and json.loads(cfg.read_text()) != manifest:
            raise ValueError("Changed parameters or source, cannot resume")
        if sealed(where, sig, offset, manifest['total_steps']):
            for k in [start, *stages(scope)]:
                load_stage(where, k, sig)
            log('already_complete', folder=str(where))
            return
        write(cfg, manifest)
        log('validated', signature=sig, prefix=info['keys'][-1], arm=arm, n=n, scope=scope)
        with load_backend(TAG) as be:
            data = engine.train_data(TAG, be)
            bank = Bank(be)
            if len(bank.layers) != 48:
                raise ValueError("Ouro requires 48 projections")
            tip = read_tip(where, sig)
            event_file = where/'events.jsonl'
            if tip is None:
                write_stage(where, start, initial, sig, offset, start*(n//10),
                            plan[start-1]['tokens'], anchor=True)
                be.model.eval()
                memo = {} if arm == 'plain' else teacher_set(bank, data, order, initial, counts)
                completed, g, elapsed = start, offset, 0.
            else:
                completed, g, elapsed = tip['completed'], tip['g'], tip['elapsed']
                memo = restore_memory(tip['memory'])
            history = load_stage(where, completed, sig)
            past = records(event_file, offset, g)
            if tip and digest(past) != tip['records']:
                raise ValueError("Checkpoint and committed log disagree")
            if not start <= completed <= stages(scope)[-1] or not plan[completed-1]['end'] <= g <= plan[-1]['end']:
                raise ValueError("Invalid restart boundary")
            if not (where/'complete.json').exists():
                # Only truncate a partial or uncommitted tail.
                tmp = event_file.with_suffix('.part')
                tmp.write_text(''.join(json.dumps(r,allow_nan=False)+'\n' for r in past))
                tmp.replace(event_file)
            t0 = time.monotonic()
            torch.cuda.reset_peak_memory_stats()
            with event_file.open('a') as events:
                for k in stages(scope):
                    prev, task = plan[k-2], plan[k-1]
                    if k <= completed:
                        load_stage(where, k, sig)
                        continue
                    groups = task['groups']
                    bank.install(history)
                    be.model.train()
                    pos = g-prev['end']
                    if not 0 <= pos < len(groups):
                        raise ValueError("Bad within-stage restart")
                    w = bank.start(k)
                    rng = torch.Generator(device=w.device).manual_seed(1010000 + k)
                    if pos:
                        w.copy_(tip['w'])
                        rng.set_state(tip['rng'])
                    opt = SplitAdam(1 if partition(arm)=='tied' else 4, w, tip['opt'] if pos else None)
                    if opt.t != pos:
                        raise ValueError("Adam step mismatch")
                    active = selection(order, k-1) if arm!='plain' else []
                    if set(memo) != {(i,j) for i,v in enumerate(active) for j in v}:
                        raise ValueError("Unexpected old task memory")
                    log('enter', stage=k, name=task['task'], start=g, rows=len(memo), end=task['end'])
                    for j in range(pos, len(groups)):
                        group = groups[j]
                        rows = [data[i][v] for i,v in group]
                        old_ids = list(enumerate(sample(active, j)))
                        old = [data[i][v] for i,v in old_ids]
                        refs = [memo[x] for x in old_ids]
                        check = j==0 or (j+1)%manifest['check_every']==0 or j+1==len(groups)
                        outcome = step(arm, bank, w, opt, rows, old, refs, rng, retain=RETAIN, check=check)
                        g += 1
                        tick = elapsed+time.monotonic()-t0
                        r = dict(outcome, g=g, stage=k, rows=len(group), batch=digest(group),
                                 tokens=sum(len(x.target_ids) for x in rows), elapsed=tick,
                                 old_ids=[v for _,v in old_ids], old_tokens=sum(len(x.target_ids) for x in old),
                                 checks=check and arm not in ('plain','replay'))
                        past.append(r)
                        events.write(json.dumps(r,allow_nan=False)+'\n')
                        events.flush()
                        if j < 2 or g%20==0 or j+1==len(groups):
                            log('step', g=g, stage=k, ce=r['ce'], elapsed=round(tick,2),
                                peak=round(torch.cuda.max_memory_allocated()/1.e9,2),
                                risk=max(r.get('risk',[0.])), norm=r['norm'], motion=r['motion'],
                                gain=r.get('gain'), tied=r.get('tied_gain'))
                        last = j+1 == len(groups)
                        if last:
                            count, tokens = tally(past[-len(groups):], groups, data, k)
                            validate(k, len(groups), count, n)
                            if g != task['end'] or prev['tokens'] + tokens != task['tokens']:
                                raise ValueError("Stage mismatch")
                            history = assemble(history, bank, w)
                            write_stage(where, k, history, sig, g, k*n//10, task['tokens'],
                                        training=digest(past[-len(groups):]))
                            completed = k
                            if k != stages(scope)[-1] and arm != 'plain':
                                bank.install(history)
                                be.model.eval()
                                memo = extend(bank, data, order, memo, k)
                            log('stage', k=k, task=task['task'], g=g, task_examples=count,
                                task_tokens=tokens, elapsed=round(elapsed+time.monotonic()-t0,2))
                        if last or g%100==0 or pause == g-offset:
                            write_tip(where, sig, g, dict(completed=completed, memory=serialized(memo),
                                      records=digest(past), elapsed=elapsed+time.monotonic()-t0,
                                      w=None if last else w.cpu(), opt=None if last else opt.state(),
                                      rng=rng.get_state()))
                            if pause == g-offset and g != plan[stages(scope)[-1]-1]['end']:
                                log('paused', g=g)
                                return
            if len(past) != manifest['total_steps'] or completed != stages(scope)[-1]:
                raise ArithmeticError("Incomplete training")
            for k in stages(scope):
                left = plan[k-2]['end']-offset
                right = plan[k-1]['end']-offset
                count, tokens = tally(past[left:right], plan[k-1]['groups'], data, k)
                validate(k, right-left, count, n)
                if tokens != plan[k-1]['tokens']-plan[k-2]['tokens']:
                    raise ArithmeticError("Stage token mismatch")
            if fingerprints() != manifest['sources']:
                raise ValueError("Training code changed during execution")
            write(where/'complete.json', dict(signature=sig, records=digest(past),
                  steps=g-offset, g=g, elapsed=past[-1]['elapsed'], examples=sum(r['rows'] for r in past),
                  old_examples=sum(len(r['old_ids']) for r in past), old_tokens=sum(r['old_tokens'] for r in past),
                  tokens=sum(r['tokens'] for r in past), peak=torch.cuda.max_memory_allocated()))
            log('complete', folder=str(where), g=g)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('scope', choices=('fork','stream'))
    parser.add_argument('arm', choices=ARMS)
    parser.add_argument('n', type=int, choices=BUDGETS)
    parser.add_argument('--pause', type=int, default=0)
    run(**vars(parser.parse_args()))
