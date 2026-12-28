"""Checkpoint policy must leave the original native training step intact."""
from types import SimpleNamespace as NS
from unittest.mock import patch

import pytest
import torch

from experiments.depth_reuse import retention as r
from experiments.loop_adam import train as native
from looplora.training import microbatches


def fixture():
    layers = [NS(gradient_checkpointing=True) for _ in range(24)]
    p = torch.nn.Parameter(torch.tensor([1., -1.]))
    opt = torch.optim.AdamW([p], lr=1.e-4, weight_decay=0.)
    eng = NS(microbatches=microbatches)
    e = NS(cfg=dict(micro_rows=16,microbatch_tokens=8192), bank=None, params=[p], opt=opt, stage=3, backend=NS(model=NS(model=NS(layers=layers))))
    held = []

    def step(rows):
        opt.zero_grad(set_to_none=True)
        for group in eng.microbatches(rows, 16, 8192):
            held.append(sum(not layer.gradient_checkpointing for layer in layers))
            (p.pow(2).sum()/len(group)).backward()
        norm = torch.nn.utils.clip_grad_norm_(e.params, 1.)
        opt.step()
        return dict(ce=1., tokens=3, norm=float(norm), micro=len(held[-2:]))

    e.step = step
    rows = [NS(ids=range(length)) for length in (4000, 4000, 1000)]
    return e, rows, layers, eng, held


def test_reference_checked_before_first_update_and_one_optimizer_step():
    e, rows, layers, eng, held = fixture()
    ref, _, _, _, _ = fixture()
    reference = native.native_step(ref, rows, None)
    path = r.CheckedStep(eng)
    got = path(e, rows, None)
    assert {k:got[k] for k in reference} == reference
    assert held == [6, 6, r.BUDGET//8000, 24]
    assert got['retain_check'] and len(got['retain_source']) == 64
    assert e.opt.state[e.params[0]]['step'] == 1
    assert torch.equal(ref.params[0], e.params[0])
    for label in ['exp_avg','exp_avg_sq']:
        assert torch.equal(e.opt.state[e.params[0]][label], ref.opt.state[ref.params[0]][label])
    assert all(l.gradient_checkpointing for l in layers)
    assert eng.microbatches is microbatches
    assert not path(e, rows, None)['retain_check']
    assert len(held) == 6
    e.stage += 1
    assert path(e, rows, None)['retain_check']
    assert len(held) == 10
    assert e.opt.state[e.params[0]]['step'] == 3


def test_single_batch_keeps_original_policy_and_later_split_still_checked():
    e, rows, layers, eng, held = fixture()
    path = r.CheckedStep(eng)
    assert not path(e, rows[:2], None)['retain_check']
    assert held == [9]
    assert path(e, rows, None)['retain_check']
    assert held[1:] == [6,6,r.BUDGET//8000,24]


def test_reject_wrong_gradient_before_optimizer_update_and_restore():
    e, rows, layers, eng, held = fixture()
    status = e.params[0].detach().clone()
    orig = e.step

    def bad_step(group):
        if eng.microbatches is not microbatches:
            with torch.no_grad():
                e.params[0].grad = torch.zeros_like(status)
            hook = e.params[0].register_hook(lambda v: -v)
            try:
                return orig(group)
            finally:
                hook.remove()
        return orig(group)

    e.step = bad_step
    with pytest.raises(ValueError, match='gradient'):
        r.CheckedStep(eng)(e, rows, None)
    assert all(l.gradient_checkpointing for l in layers)
    assert not e.opt.state
    assert torch.equal(e.params[0], status)
    assert eng.microbatches is microbatches


def test_exception_restores_layer_retention_and_optimizer():
    e, rows, layers, eng, _ = fixture()
    previous = e.opt.step

    def crash(_):
        raise RuntimeError('simulated failure')

    with patch.object(e, 'step', crash):
        with pytest.raises(RuntimeError, match='simulated failure'):
            r.CheckedStep(eng)(e, rows, None)
    assert e.opt.step == previous
    assert eng.microbatches is microbatches
    assert all(l.gradient_checkpointing for l in layers)
    with pytest.raises(ValueError):
        r.CheckedStep(eng)(e, rows, object())


def test_invalid_cohort():
    for tag, arm, path in [('ouro-crg','ours','native'),('ouro-trace','lora','native'),
                           ('ouro-trace','ours','packed-version')]:
        with pytest.raises(ValueError):
            r.guard(tag, arm, path)


def test_retention_sources_allow_only_an_untagged_prefix_and_pinned_suffix():
    tag = dict(retain_source='x', retain_check=True)
    r.validate([{}, {}], 'x')
    r.validate([{}, tag, dict(tag, retain_check=False)], 'x')
    for rows in [[tag, {}], [dict(tag, retain_source='y')], [dict(tag, retain_check=1)],
                 [dict(retain_source='x')], [dict(retain_check=False)]]:
        with pytest.raises(ValueError):
            r.validate(rows, 'x')


def test_reject_unmatched_rng_before_update():
    e, rows, _, eng, _ = fixture()
    previous = e.step

    def with_rng(batch):
        if eng.microbatches is not microbatches:
            torch.rand(1)
        return previous(batch)

    e.step = with_rng
    with pytest.raises(ValueError, match='RNG'):
        r.CheckedStep(eng)(e, rows, None)
    assert not e.opt.state


def test_ce_mismatch_prevents_optimizer_step():
    e, rows, _, eng, _ = fixture()
    previous = e.step

    def wrong_ce(batch):
        stats = previous(batch)
        return dict(stats, ce=2.) if eng.microbatches is not microbatches else stats

    e.step = wrong_ce
    with pytest.raises(ValueError, match='statistics'):
        r.CheckedStep(eng)(e, rows, None)
    assert not e.opt.state
