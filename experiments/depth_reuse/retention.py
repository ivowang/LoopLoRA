"""Bound native TRACE activation retention per microbatch with the original AdamW updates.

The locked engine still owns every split, CE, denominator, backward, clip and
optimizer step. A reference replay with a disabled optimizer checks every new
stage's first split update, then one in 250 split updates, before stepping.
"""
import argparse
from contextlib import nullcontext
import os
from pathlib import Path
from unittest.mock import patch

import torch

from experiments.loop_adam import train as native
from experiments.loop_correction.learn import retain_layers
from experiments.long_training_retention.catalog import sha
from . import train
from .guard import protocol_guard, protect

BUDGET = native.RETAIN


def guard(tag, arm, path):
    protocol_guard(Path(path), 'train', tag, arm)
    if (tag, arm) != ('ouro-trace', 'ours'):
        raise ValueError('Only the additional native TRACE replication can use per-microbatch retention')


def validate(events, source):
    tagged = False
    for row in events:
        if tagged or 'retain_source' in row or 'retain_check' in row:
            tagged = True
            if row.get('retain_source') != source or type(row.get('retain_check')) is not bool:
                raise ValueError('Unpinned or discontinuous retention policy')


def rng(device):
    cpu = [torch.get_rng_state()]
    return cpu + ([torch.cuda.get_rng_state(device)] if device.type == 'cuda' else [])


def reference(e, rows):
    # Replay never touches the Adam state. The real step clears these gradients.
    device = e.params[0].device
    devices = [device.index] if device.type == 'cuda' else []
    with torch.random.fork_rng(devices=devices), patch.object(e.opt, 'step', lambda: None):
        stats = native.native_step(e, rows, None)
        return stats, [p.grad.detach().clone() for p in e.params], rng(device)


class CheckedStep:
    def __init__(self, engine):
        self.engine = engine
        self.source = sha(__file__)
        self.stage = None
        self.splits = 0

    def __call__(self, e, rows, trainer):
        if trainer is not None:
            raise ValueError('Unexpected trainer')
        split = self.engine.microbatches
        parts = list(split(rows, e.cfg['micro_rows'], e.cfg['microbatch_tokens']))
        if len(parts) == 1:
            return dict(native.native_step(e, rows, None), retain_source=self.source, retain_check=False)
        if self.stage != e.stage:
            self.splits = 0
        checking = self.splits % 250 == 0
        if checking:
            stats, grads, state = reference(e, rows)
        original = e.opt.step
        calls = 0
        count = 0

        def checked():
            nonlocal calls
            if calls or count != len(parts):
                raise ValueError('Unexpected optimizer or microbatch count')
            if checking and not all(torch.equal(p.grad, g) for p, g in zip(e.params, grads, strict=True)):
                raise ValueError('Native replay gradient differs before optimizer step')
            calls += 1
            return None if checking else original()

        def microbatches(*args, **kwargs):
            nonlocal count
            for part in split(*args, **kwargs):
                if len(part) != len(parts[count]) or any(a is not b for a,b in
                        zip(part, parts[count], strict=True)):
                    raise ValueError('Microbatch order changed')
                count += 1
                tokens = len(part) * max(len(row.ids) for row in part)
                with retain_layers(e.backend.model.model.layers, tokens, BUDGET):
                    yield part

        with (patch.object(e.opt, 'step', checked),
              patch.object(native, 'retain_layers', lambda *_: nullcontext()),
              patch.object(self.engine, 'microbatches', microbatches)):
            actual = native.native_step(e, rows, None)
        if calls != 1 or count != actual['micro']:
            raise ValueError('Incomplete optimizer call')
        if checking and any(actual[k] != stats[k] for k in ('ce', 'tokens', 'micro', 'norm')):
            raise ValueError('Native replay statistics differ')
        if checking:
            if not all(torch.equal(x,y) for x,y in zip(rng(e.params[0].device),state,strict=True)):
                raise ValueError('Native replay RNG differs before optimizer step')
            with torch.no_grad():
                before = torch.nn.utils.parameters_to_vector(e.params)
            original()
            with torch.no_grad():
                actual['motion'] = float((torch.nn.utils.parameters_to_vector(e.params)-before).norm())
        self.splits += 1
        self.stage = e.stage
        return dict(actual, retain_source=self.source, retain_check=checking)


def run(tag, arm, budget, pause):
    from experiments.inflora_scaling import engine
    root = Path(os.environ['DEPTH_REUSE_ROOT'])
    guard(tag, arm, root)
    protect(root / tag / str(budget) / arm)
    step = CheckedStep(engine)
    journal = train.journal

    def checked_journal(path, tip):
        events = journal(path, tip)
        validate(events, step.source)
        return events

    with patch.object(train, 'native_step', step), patch.object(train, 'journal', checked_journal):
        train.run(tag, arm, budget, pause)


if __name__ == '__main__':
    arg = argparse.ArgumentParser(description=__doc__)
    arg.add_argument('tag', choices=['ouro-trace'])
    arg.add_argument('arm', choices=['ours'])
    arg.add_argument('--budget', type=int, default=256000, choices=[256000])
    arg.add_argument('--pause', type=int, default=0)
    run(**vars(arg.parse_args()))
