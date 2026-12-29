"""Fit two depth-dependent directions outside both DualGPM and the active InfLoRA span."""
import argparse
from contextlib import contextmanager
import os
from pathlib import Path
import time
from unittest.mock import patch

import torch

from looplora.depth_reuse import Proposal, solve
from looplora.inflora import Subspace
from . import guard, packed, train

TAGS = ('ouro-crg', 'ouro-trace')
ARM, BUDGET = 'orthogonal', 256000


@torch.no_grad()
def propose(gradient, history, memory, shared):
    """Use the usual local objective restricted to the residual input space."""
    if memory is None:
        raise ValueError('Missing historical subspace')
    a = shared.to(device=gradient.device, dtype=torch.float64)
    m = memory.vectors.to(a)
    width, stored = m.shape
    protected = stored if memory.mode == 'remove' else width - stored
    if a.ndim != 2 or a.size(1) != width or protected + len(a) > width:
        raise ValueError('Shared factor incompatible with available space')

    # InfLoRA has checked the rank and orthogonality of its stored FP32 rows.
    # Compute a complete QR instead of subtracting approximate projectors.
    if memory.mode == 'remove':
        q = torch.linalg.qr(torch.cat((m, a.T), dim=1), mode='complete').Q
        u, v = q[:, :protected], q[:, protected+len(a):]
    else:
        q = torch.linalg.qr(m, mode='complete').Q
        available, u = q[:, :stored], q[:, stored:]
        rotation = torch.linalg.qr(available.T @ a.T, mode='complete').Q
        v = available @ rotation[:, len(a):]

    proposal = solve(gradient, history, Subspace(v, 'remove'), 'ours')
    rows = proposal.directions.float().double()
    history_error = shared_error = 0.
    if rows.numel():
        history_error = float((rows @ u).norm(dim=-1).max())
        shared_error = float((rows @ a.T).norm(dim=-1).max())
        if not (history_error < 2.e-6 and shared_error < 2.e-6):
            raise ValueError('Extra directions overlap the protected or shared span')
    g = gradient.double()
    blocked = (g @ u).square().sum() / g.square().sum().clamp_min(1.e-30)
    stats = dict(proposal.metrics, protected_dim=protected, blocked_fraction=float(blocked),
                 residual_dim=v.size(1), residual_fraction=proposal.metrics['blocked_fraction'],
                 history_error=history_error, shared_error=shared_error)
    return Proposal(proposal.directions, proposal.step, proposal.gain, stats)


def begin(e, rows, arm, history):
    """Keep the native opening and use its actual shared factor on every layer."""
    if arm != ARM:
        raise ValueError('Unexpected training arm')
    if not e.stage:
        return e.begin(rows)
    if (not e.layers or history is None or history.keys() != e.layers.keys()
            or any(layer.subspace is None for layer in e.layers.values())):
        raise ValueError('Incomplete historical moments or subspaces')
    from experiments.inflora_scaling.engine import tensor_hash

    start = time.monotonic()
    device = next(iter(e.layers.values())).base.weight.device
    with torch.random.fork_rng(devices=[device] if device.type == 'cuda' else []):
        gradients = train.calibration.gradients(e, rows)
    gradient_seconds = time.monotonic()-start
    rec = e.begin(rows)
    stats, factors = {}, {}
    for key, layer in e.layers.items():
        shared = layer.input_factor
        proposal = propose(gradients.pop(key).to(shared.device), history[key], layer.subspace, shared)
        combined = train.combine(shared, proposal.directions)
        layer.input_factor = None
        layer.output_factor = None
        layer.start_task(combined)
        stats[key] = dict(**proposal.metrics, predicted_gain=proposal.gain)
        factors[key] = dict(memory=tensor_hash(layer.subspace.vectors),
                            input=tensor_hash(layer.input_factor[:, len(shared):]))
    rec.update(parameters=e._optimizer(), branch=stats, orthogonal_factors=factors,
               gradient_seconds=gradient_seconds, gradient_rows=len(rows), seconds=time.monotonic()-start)
    return rec


@contextmanager
def driver():
    """Bind only this process's run, preserving the primary driver's source."""
    manifest = train.manifest

    def configure(tag, n, arm, plan, deps):
        if tag not in TAGS or (n, arm) != (BUDGET, ARM):
            raise ValueError('Wrong orthogonal supplement protocol')
        cfg = manifest(tag, n, arm, plan, deps)
        cfg['sources']['experiments/depth_reuse/orthogonal.py'] = train.sha(__file__)
        return dict(cfg, direction_space=ARM)

    with (patch.object(train, 'REUSE', (*train.REUSE, ARM)),
          patch.object(train, 'manifest', configure),
          patch.object(train, 'begin', begin)):
        yield


def run(tag, arm, budget=BUDGET, pause=0, inspect=False, observe=False):
    if tag not in TAGS or (arm, budget) != (ARM, BUDGET) or (observe and (pause or inspect)):
        raise ValueError('Wrong protocol or conflicting switches')
    root = Path(os.environ['DEPTH_REUSE_ROOT'])
    runner = packed if tag == 'ouro-trace' else train
    guard.protocol_guard(root, 'packed' if runner is packed else 'train', tag, arm)
    if observe:
        from . import response
        return response.run(tag, arm, budget, follow=True)
    guard.protect(root/tag/str(budget)/arm)
    with driver():
        runner.run(tag, arm, budget, pause=pause, inspect=inspect)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('tag', choices=TAGS)
    cli.add_argument('arm', choices=[ARM])
    cli.add_argument('--budget', type=int, choices=[BUDGET], default=BUDGET)
    cli.add_argument('--pause', type=int, default=0)
    cli.add_argument('--inspect', action='store_true')
    cli.add_argument('--observe', action='store_true')
    run(**vars(cli.parse_args()))
