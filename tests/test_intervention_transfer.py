from importlib import import_module
from types import SimpleNamespace

import numpy as np
import pytest
import torch

PKG = "experiments.loop-interventions-seed11"


def toy_displacements():
    g = torch.Generator().manual_seed(234)
    techniques = {}
    # Different per-layer scales and different displacement ranks.
    for i, factors in enumerate(((4., .8, .2), (.3, 3., .9), (.5, .4, 3.))):
        block = {}
        for j, strength in enumerate(factors):
            a = torch.randn(2+i, 13, generator=g, dtype=torch.double)
            b = torch.randn(15, 2+i, generator=g, dtype=torch.double) * strength
            block[f"k{j}"] = a,b
        techniques[str(i)] = SimpleNamespace(delta=block)
    return techniques


def test_global_and_projection_matching_have_the_same_lower_budget_without_amplification():
    t = import_module(PKG+".transfer")
    cases = toy_displacements()
    table = t.budgets(cases)
    energy = np.array([[float((b @ a).square().sum()) for a,b in p.delta.values()] for p in cases.values()])
    target = energy.min(axis=0)
    for i, (arm,p) in enumerate(cases.items()):
        rows = table[arm]
        for kind in ["natural", "global", "layer"]:
            scale = rows[kind]["scale"]
            assert 0 < min(scale) <= max(scale) <= 1.0000000000001
            assert rows[kind]["energy"] == pytest.approx(energy[i].sum() if kind=="natural" else target.sum())
            actual, err = t.factors(p, scale, "cpu")
            assert 0 <= err < 1.e-6
            for (key, (a,b)), q in zip(p.delta.items(), scale):
                x,y = actual[key]
                assert x.dtype == y.dtype == torch.float32
                torch.testing.assert_close(y.double() @ x.double(), (b @ a)*q, rtol=1.e-6, atol=1.e-6)
            if kind == "layer":
                np.testing.assert_allclose(energy[i]*np.square(scale), target)
            else:
                assert np.ptp(scale) == 0
    cases["0"].delta["k0"][0].zero_()
    with pytest.raises(ValueError):
        t.budgets(cases)


def test_different_projection_order_is_rejected_and_marker_binds_all_checkpoints():
    t = import_module(PKG+".transfer")
    cases = toy_displacements()
    cases["1"].delta = dict(reversed(list(cases["1"].delta.items())))
    with pytest.raises(ValueError):
        t.budgets(cases)
    assert len(t.labels()) == 19 and len(set(t.labels())) == len(t.labels())


def test_transfer_reports_intervention_effects_paired_at_one_anchor():
    report = import_module(PKG+".transfer_report")
    source = {"raw":np.array([1.,2.,3.]), "zero":np.array([.2,.8]), "scale":np.eye(2)}
    pairs = SimpleNamespace(bench="trace", tasks=["old","new"], i=1)
    raw = {"kl":np.array([.1,.25,.25,2.,3.]), "nll":np.array([1.1,2.2,3.45,.15,.7])}
    zero = {"kl":np.zeros(5), "nll":np.concatenate([source["raw"],source["zero"]])}
    obs = report.metrics(raw, zero, 3)
    assert np.allclose(obs["L"], [.1,.25,.25]) and np.allclose(obs["G"], [.05,.1])
    assert np.allclose(obs["old_nll_change"], [.1,.2,.45])
    case = report.compare([pairs], [obs], [report.metrics(zero, zero, 3)])
    assert case["L"]["mean"] == pytest.approx(.2)
    assert case["G"]["mean"] == pytest.approx(.075)
    assert case["old_nll_change"]["mean"] == pytest.approx(.25)


def test_transfer_receipt_is_bound_to_six_trajectories_without_fisher_directions(tmp_path, monkeypatch):
    audit = import_module(PKG+".audit")
    study = import_module(PKG+".transfer")
    monkeypatch.setattr(audit.inp, "ROOT", tmp_path)
    pair = SimpleNamespace(model="ouro", bench="trace", arm=audit.inp.BASE, i=1, k=2)
    trajectories = {arm: arm+"-hash" for arm in audit.inp.ARMS}
    meta = dict(model=pair.model, trajectories=trajectories)
    tag = "without-fisher.natural"
    folder = audit.ev.directory(pair, "transfer")
    folder.mkdir(exist_ok=True, parents=True)
    path = folder/(tag+".json")
    audit.ev.store(path, meta | {"name":tag}, {"kl":np.zeros(2)}, seconds=1., peak=125)
    receipt, observed = audit.read_cell(pair, "transfer", tag, meta, {})
    assert receipt["identity"]["name"] == tag
    assert observed["kl"].sum() == 0
    with pytest.raises(ValueError):
        audit.read_cell(pair, "transfer", tag, meta | {"trajectories":{}}, {})
    with pytest.raises(ValueError):
        audit.ev.marker(meta, "joint")


def test_supplementary_scalars_share_the_verified_stage_and_require_all_arms():
    log = import_module(PKG+".tracking")
    audit = import_module(PKG+".schema")
    rows = [dict(i=1, arm=arm, mode=mode, G=.7, L=.5, energy=4.) for arm in audit.ARMS
            for mode in ("natural","global","layer")]
    point = log.transfer_values(1, rows)
    assert len(point) == 36 and point["layer_drift/ours-rank8"] == .5
    with pytest.raises(ValueError):
        log.transfer_values(1, rows[:-1])
