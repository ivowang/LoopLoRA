"""Supplement the original response budgets with fixed bounds on predicted descent."""
import argparse
import json
import math
from pathlib import Path
from unittest.mock import patch

import torch

from experiments.long_training_retention.catalog import digest, require, sha
from . import forecast as f

CAPS = (.1, .5, 2.)


def scales(stats, cap):
    full = {mode:sum(p['gain']*math.sqrt(p['energy']) for p in stats[mode].values())
            for mode in f.MODES}
    peak = max(full.values())
    require(cap>0. and all(math.isfinite(x) and x>=0. for x in full.values()) and peak>0.,
            'Invalid calibration slope')
    ratio = cap/peak
    return dict(fraction=ratio**2, predicted={m:y*ratio for m,y in full.items()})


@torch.no_grad()
def slope(gradient, factors):
    """Use the actual FP32 factors, without forming or rounding a merged update."""
    require(all(factors[m].keys()==gradient.keys() for m in f.MODES), 'Unmatched gradient')
    result = {m:0. for m in f.MODES}
    for key, matrix in gradient.items():
        g = matrix.to(factors['ours'][key][0].device, dtype=torch.float64)
        for m in f.MODES:
            a,b = factors[m][key]
            result[m] -= float(((g @ a.double().mT) * b.double()).sum())
    return result


def verify(stats, observed):
    for mode, value in observed.items():
        expected = sum(p['gain']*math.sqrt(p['energy']) for p in stats[mode].values())
        require(math.isclose(value, expected, rel_tol=1.e-5, abs_tol=1.e-7),
                'Direction and predicted calibration slope disagree')


@torch.no_grad()
def current(e, rows):
    """Match forecast.score's token-weighted current panel, without scoring the old panel."""
    device = next(e.backend.model.parameters()).device
    total = 0.
    for part in f.microbatches(rows, e.cfg["micro_rows"], e.cfg["microbatch_tokens"]):
        batch = f.pack_examples(part, e.backend.tokenizer.pad_token_id, device)
        with f._autocast(e.bank, device):
            loss, _ = f.readout_losses(e.backend, batch, e.depth, 0.)
        total += float(loss)
    return total / sum(len(row.target_ids) for row in rows)


def compare(e, history, gradient, panel):
    factors, stats = f.proposals(e, history, gradient)
    budgets = {cap:scales(stats,cap) for cap in CAPS}
    observed = slope(gradient,factors)
    verify(stats,observed)
    # The held panel is only consulted after all directions and budgets have been fixed.
    held = slope(f.gradients(e, panel[-1]),factors)
    base = f.score(e,panel)
    zeros = {key:(a,torch.zeros_like(b)) for key,(a,b) in factors['ours'].items()}
    with f.perturb(e,zeros):
        require(f.score(e,panel)==base, 'Zero response changed the base CE')
    results = []
    for cap,opt in budgets.items():
        scale = math.sqrt(opt['fraction'])
        for mode in f.MODES:
            shifts = {key:(a,b*scale) for key,(a,b) in factors[mode].items()}
            with f.perturb(e, shifts):
                after = f.score(e,panel)
            with f.perturb(e, {k:(a,-b) for k,(a,b) in shifts.items()}):
                reverse = current(e,panel[-1])
            results.append(dict(cap=cap,mode=mode,fraction=opt['fraction'],predicted=opt['predicted'][mode],
                                held_prediction=held[mode]*scale,new_gain=base['new_ce']-after['new_ce'],
                                old_gain=base['old_ce']-after['old_ce'],reverse_ce=reverse,
                                symmetric=(reverse-after['new_ce'])/2.,**after))
    require(current(e,panel[-1])==base['new_ce'], 'Model not restored after forecasting')
    return dict(baseline=base, proposals=stats, observed=observed, held=held, results=results)


def run(tag,stages=None):
    from experiments.inflora_scaling import engine, protocol
    from experiments.ouro_crg_full_sft.common import lock, log, write

    plan = protocol.plan(tag,256000)
    folder, original = f.paths(tag,256000)
    cfg = json.loads((folder/'manifest.json').read_text())
    require((tag=='ouro-crg') == (cfg.get('compute')!='packed'), 'Wrong forecast cohort')
    out = original.parent/'locality'
    checkpoint = f.reader(folder,tag,256000,plan)
    with lock(out/'locality.lock'), f.load_backend(tag) as backend, patch.object(f, 'compare', compare):
        e = engine.Learner(tag,backend,mixed=False)
        backend.model.eval()
        data = engine.train_data(tag,backend)
        for result in f.trajectory(e,data,plan.cal,stages,checkpoint):
            e.check_base()
            k = result['stage']
            path = original/f'stage-{k}.json'
            prev = json.loads(path.read_text())
            require(all(prev[key]==val for key,val in result.items()
                        if key not in ('observed','held','results')), 'Reconstruction differs from primary')
            item = dict(result,tag=tag,source=sha(__file__),primary=digest(prev))
            dest = out/path.name
            if dest.exists():
                require(item==json.loads(dest.read_text()), 'Existing result differs')
            else:
                write(dest,item)
            log('locality',tag=tag,stage=k,measurements=len(result['results']))


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('tag',choices=('ouro-crg','ouro-trace'))
    parser.add_argument('--stages',nargs='+',type=int)
    run(**vars(parser.parse_args()))
