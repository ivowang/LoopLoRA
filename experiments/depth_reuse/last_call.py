"""Allow two additional protected-space directions only on the fourth Ouro call."""
import argparse
from contextlib import contextmanager
import os
from pathlib import Path
from unittest.mock import patch

import torch

from looplora.depth_reuse import Proposal, solve
from . import guard, packed, train

TAGS = ('ouro-crg', 'ouro-trace')
ARM, BUDGET = 'last-call', 256000


@torch.no_grad()
def propose(gradient, history, memory, mode):
    """Restrict the search while retaining the four-call ridge and row scaling."""
    if mode != ARM or gradient.ndim != 3 or gradient.size(0) != 4:
        raise ValueError('Expected last-call training with four calibration gradients')
    energy = gradient.double().square().sum((1, 2))
    total = energy.sum()
    if not torch.isfinite(total):
        raise ValueError('Nonfinite calibration gradient')
    fraction = float(energy[-1] / total) if total else 0.
    masked = torch.zeros_like(gradient)
    masked[-1].copy_(gradient[-1])
    proposal = solve(masked, history, memory, 'ours')
    if torch.count_nonzero(proposal.directions[:-1]):
        raise ValueError('Extra directions active before the fourth call')
    stats = dict(proposal.metrics, final_gradient_fraction=fraction)
    return Proposal(proposal.directions, proposal.step, proposal.gain, stats)


@contextmanager
def driver():
    """Keep the native task opening, calibration and training steps unchanged."""
    manifest = train.manifest

    def configure(tag, n, arm, plan, deps):
        if tag not in TAGS or (n, arm) != (BUDGET, ARM):
            raise ValueError('Wrong last-call protocol')
        cfg = manifest(tag, n, arm, plan, deps)
        cfg['sources']['experiments/depth_reuse/last_call.py'] = train.sha(__file__)
        return dict(cfg, extra_calls=[4])

    with (patch.object(train, 'REUSE', (*train.REUSE, ARM)),
          patch.object(train, 'manifest', configure),
          patch.object(train, 'solve', propose)):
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
