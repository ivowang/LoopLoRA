"""Additional CRG run. Bound each projection's cumulative extra branch after AdamW.

Use the original training driver in a separate process, including its checkpoint,
calibration and optimizer paths. A post-step hook runs before motion is measured.
"""
import argparse
from contextlib import contextmanager
import os
from pathlib import Path
from unittest.mock import patch

import torch

from . import guard, train

TAG, ARM, BUDGET = 'ouro-crg', 'projected', 256000
SHARED, EXTRA = 8, 2
RATIO = EXTRA / SHARED


def limits(shared, extra, cross):
    """Largest allowed scalar per call for both extra and joint constraints."""
    b, u = shared * RATIO, cross.clamp_min(0.)
    over = extra + u > b
    active = over & (b > 0)
    den = u + (u.square() + 4*extra*b).sqrt()
    root = 2*b / torch.where(active, den, 1.)
    return torch.where(over, torch.where(active, root.clamp(0., 1.), 0.), 1.)


@torch.no_grad()
def setup(layers, history):
    """Compress the same pre-task moments on entry or mid-task resume."""
    if not layers or history is None or history.keys() != layers.keys():
        raise ValueError('Missing pre-task historical input moments')
    params, grams = [], []
    rank = SHARED + EXTRA
    for name, layer in layers.items():
        a, b, cov = layer.input_factor, layer.output_factor, history[name]
        if (b is None or b.dtype != torch.float32 or b.ndim != 2 or b.shape[1] != rank
                or a.shape != (4, rank, b.shape[0]) or cov.shape != (4, b.shape[0], b.shape[0])
                or not torch.equal(a[:, :SHARED], a[:1, :SHARED].expand(4, -1, -1))):
            raise ValueError('This supplement requires all eight shared and two extra directions')
        f = a.double()
        m = f @ cov.to(f) @ f.mT
        grams.append((m + m.mT)*.5)
        params.append(b)
    g = torch.stack(grams)
    if not torch.isfinite(g).all():
        raise ValueError('Non-finite history')
    return params, g


@torch.no_grad()
def energies(params, grams):
    y = torch.stack(params).double()
    parts = (y.mT @ y).unsqueeze(1) * grams
    s = parts[..., :SHARED, :SHARED].sum((-2,-1))
    e = parts[..., SHARED:, SHARED:].sum((-2,-1))
    x = 2*parts[..., :SHARED, SHARED:].sum((-2,-1))
    return s, e, x


@torch.no_grad()
def bound(params, grams):
    s, e, x = energies(params, grams)
    # One common coefficient across four calls for a given physical projection.
    rho = limits(s, e, x).amin(dim=1)
    scale = rho.to(params[0])
    for param, scalar in zip(params, scale.unbind(), strict=True):
        param[:, SHARED:].mul_(scalar)
    # Recompute on actual FP32 parameters. A single host transfer per update.
    s1, e1, x1 = energies(params, grams)
    excess = ((e1+x1.clamp_min(0.)-RATIO*s1).clamp_min(0.) / s1.clamp_min(1.e-30)).amax()
    ok = ((s >= 0) & (e >= 0) & (e1 >= 0) & (s == s1) & torch.isfinite(s+e+x)
          & torch.isfinite(s1+e1+x1)).all()
    valid, err, count, lo, mean = torch.stack(
        [ok, excess, (scale < 1).sum(), scale.min(), scale.double().mean()]).tolist()
    if not valid or not 0. <= err <= 1.e-5 or not 0. <= lo <= mean <= 1.:
        raise ValueError('Nonfinite or invalid response after projection')
    return dict(scaled=int(count), rho_min=lo, rho_mean=mean, excess=err)


def guarded_step(optimizer, params, grams, fn):
    results = []
    def after(opt, args, kwargs):
        results.append(bound(params, grams))
    handle = optimizer.register_step_post_hook(after)
    try:
        stats = fn()
    finally:
        handle.remove()
    if len(results) != 1:
        raise RuntimeError('Expected a single optimizer step')
    return dict(stats, **results[0])


@contextmanager
def driver():
    """Bind only this process's run. No edits to the sealed primary driver."""
    manifest, read, begin, step = train.manifest, train.read_moments, train.begin, train.native_step
    history = active = cache = None

    def configure(tag, n, arm, plan, deps):
        if (tag, n, arm) != (TAG, BUDGET, ARM):
            raise ValueError('Projected supplement is limited to CRG 256k')
        cfg = manifest(tag, n, arm, plan, deps)
        cfg['sources']['experiments/depth_reuse/projected.py'] = train.sha(__file__)
        return dict(cfg, update='per_projection_per_depth')

    def restore(*args):
        nonlocal history
        history = read(*args)
        return history

    def initialize(learner, rows, arm, moments):
        nonlocal history
        history = moments
        return begin(learner, rows, 'ours', moments)

    def advance(learner, rows, trainer):
        nonlocal history, active, cache
        if learner.stage == 1:
            return step(learner, rows, trainer)
        if learner.stage != active:
            cache = setup(learner.layers, history)
            if (len(cache[0]) != 48 or set(map(id, cache[0])) != set(map(id, learner.params))):
                raise ValueError('Wrong Q/V adapter set')
            active = learner.stage
            history = None
        return guarded_step(learner.opt, *cache, lambda: step(learner, rows, trainer))

    with (patch.object(train, 'REUSE', (*train.REUSE, ARM)),
          patch.object(train, 'manifest', configure),
          patch.object(train, 'begin', initialize),
          patch.object(train, 'read_moments', restore),
          patch.object(train, 'native_step', advance)):
        yield


def run(tag, arm, budget=BUDGET, pause=0, inspect=False, observe=False):
    if (tag, arm, budget) != (TAG, ARM, BUDGET) or (observe and (pause or inspect)):
        raise ValueError('Wrong protocol or conflicting switches')
    root = Path(os.environ['DEPTH_REUSE_ROOT'])
    guard.protocol_guard(root, 'train', tag, arm)
    if observe:
        from . import response
        return response.run(tag, arm, budget, follow=True)
    guard.protect(root/tag/str(budget)/arm)
    with driver():
        train.run(tag, arm, budget, pause=pause, inspect=inspect)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('tag', choices=[TAG])
    cli.add_argument('arm', choices=[ARM])
    cli.add_argument('--budget', type=int, choices=[BUDGET], default=BUDGET)
    cli.add_argument('--pause', type=int, default=0)
    cli.add_argument('--inspect', action='store_true')
    cli.add_argument('--observe', action='store_true')
    run(**vars(cli.parse_args()))
