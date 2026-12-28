"""Fixed slope caps and diagnostics are independent of the held-out samples."""
from contextlib import contextmanager

import pytest
import torch

from experiments.depth_reuse import forecast as f, locality as l


def proposals():
    g = torch.arange(24., dtype=torch.float32).reshape(4,3,2)
    a = torch.tensor([[[.25,.5]]] * 4)
    b = torch.tensor([[1.],[2.],[3.]])
    factors = {m:{'q':(a,-b*(i+1))} for i,m in enumerate(f.MODES)}
    raw = [float((g*(b@a)).sum())*i for i in (1,2,3)]
    stats = {m:{'q':dict(gain=raw[i]/2,energy=4.,response=.6,cost=1.)} for i,m in enumerate(f.MODES)}
    return dict(q=g),factors,stats,raw


def test_project_no_materialized_weight_update_and_common_fraction():
    g, inputs, stats, raw = proposals()
    assert l.slope(g,inputs) == dict(zip(f.MODES, raw))
    for cap in (.1,.5,2.):
        screen = l.scales(stats,cap)
        assert screen['fraction'] == pytest.approx((cap/max(raw))**2)
        assert max(screen['predicted'].values()) == pytest.approx(cap)
        assert screen['predicted']['ours'] == pytest.approx(cap/3)
    with pytest.raises(ValueError):
        l.slope({},inputs)
    with pytest.raises(ValueError):
        l.scales(stats,0.)


def test_false_calibration_predictions_rejected():
    g, inputs, stats, _ = proposals()
    stats['ours']['q']['gain'] *= 1.01
    with pytest.raises(ValueError):
        l.verify(stats,l.slope(g,inputs))


def test_correct_sign_symmetry_and_no_leakage(monkeypatch):
    g, inputs, stats, raw = proposals()
    state = dict(x=0.)
    calls = []

    @contextmanager
    def apply(_, updates):
        a,b = updates['q']
        state['x'] = -float((g['q']*(b@a)).sum())
        try:
            yield
        finally:
            state['x'] = 0.

    def value():
        x = state['x']
        return 10.-x*.25+.1*x**2

    def score(*_):
        return dict(new_ce=value(),old_ce=1.+state['x']**2)

    def construct(*_):
        calls.append('fixed')
        return inputs,stats

    def held(e, rows):
        calls.append('diagnose')
        return dict(q=g['q']*.25)

    monkeypatch.setattr(f,'proposals',construct)
    monkeypatch.setattr(f,'perturb',apply)
    monkeypatch.setattr(f,'gradients',held)
    monkeypatch.setattr(f,'score',score)
    monkeypatch.setattr(l,'current',lambda *_: value())
    out = l.compare(None,None,g,[['old'],['current']])
    assert calls==['fixed','diagnose']
    assert state['x']==0.
    assert len(out['results']) == 9
    for row in out['results']:
        assert row['held_prediction']==pytest.approx(.25*row['predicted'])
        assert row['symmetric']==pytest.approx(row['held_prediction'],abs=1.e-6)
        assert row['new_gain']<row['symmetric']
        assert row['old_gain']<0.
    assert out['baseline']['new_ce']==10.
