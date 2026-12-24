import math

import pytest
import torch

from experiments.shared_loop import fixed_inputs as fi
from experiments.shared_loop import local_sources as src


def factor(a, b):
    return torch.tensor([a], dtype=torch.double), torch.tensor([[b]], dtype=torch.double)


def evaluate_fixture(x,delta,*,sd):
    zero = x.new_zeros(1,x.shape[-1],dtype=torch.double)
    maps = tuple(sum((b @ a for a,b in g),zero) for g in (delta.host,delta.current,delta.previous))
    return src.energies(x,delta,sd=sd,maps=maps)


def test_sd_direction_decomposition_and_lag_use_the_same_token():
    x = torch.tensor([[[1., 3.], [3., 5.]], [[2., 8.], [6., 7.]]], dtype=torch.double)
    delta = fi.Delta((factor([1., 0.], -2.), factor([0., 1.], 3.)),
                     (factor([1., 0.], 1.),), (factor([0., 1.], -4.),))
    a, n = -2*x[..., 0], 3*x[..., 1]
    s = x[..., 0].clone()
    s[:, 1] -= 4*x[:, 0, 1]
    h = a+n
    direct = tuple(sum(b @ u for u,b in parts) for parts in (delta.host,delta.current,delta.previous))
    row = evaluate_fixture(x, delta, sd=True)
    old = fi.measure(x,direct,torch.ones(3,dtype=torch.double))
    src.compare(row,old)
    for key,q in (("E_amp",a),("E_new",n),("E_host",h),("E_shared",s),("E",h+s)):
        assert row[key] == pytest.approx(q.square().mean().item())
    assert row["C_amp_new"] == pytest.approx(2*(a*n).mean().item())
    assert row["shared_share"] == pytest.approx(s.square().sum()/(s.square()+h.square()).sum())
    assert row["new_share"] == pytest.approx(n.square().sum()/(a.square()+n.square()).sum())
    assert row["interaction"] == pytest.approx(2*(h*s).sum()/(s.square()+h.square()).sum())
    with pytest.raises(ValueError):
        src.compare(row,old | {"E":old["E"] + .02})


def test_empty_host_and_cancellation_are_not_signals():
    x = torch.ones(8,3,1)
    p, q = factor([1.],1.), factor([1.], -1.)
    zero = evaluate_fixture(x,fi.Delta((),(),()),sd=False)
    assert zero["E"] == 0 and zero["shared_share"] is None and zero["new_share"] is None
    single = evaluate_fixture(x,fi.Delta((),(p,),()),sd=False)
    assert single["shared_share"] == 1. and single["interaction"] == 0
    res = evaluate_fixture(x,fi.Delta((p,q),(),()),sd=True)
    assert res["shared_share"] is None and res["new_share"] == .5 and res["sd_interaction"] == -1.
    opp = evaluate_fixture(x,fi.Delta((p,),(q,),()),sd=False)
    assert opp["shared_share"] == .5 and opp["interaction"] == -1. and opp["E"] == 0.
    assert opp["new_share"] is None
    with pytest.raises(ValueError):
        evaluate_fixture(x,fi.Delta((p,),(),()),sd=True)


def test_each_task_uses_its_own_eight_prompts_and_no_future_rows():
    x = torch.arange(40).view(40,1,1,1).expand(-1,7,3,2)
    old,new = src.panels(x,3,6)
    assert list(old[:,2,0]) == list(range(16))
    assert list(new[:,0,1]) == list(range(16,24))
    for stage in (1,6):
        with pytest.raises(ValueError):
            src.panels(x,stage,0)
    with pytest.raises(ValueError):
        src.panels(x[:-1],3,0)


def test_median_pooled_and_undefined_fractions_use_distinct_denominators():
    x = torch.ones(8,3,1)
    p, q = factor([1.],1.), factor([1.], 4.)
    values = [evaluate_fixture(x,d,sd=False) for d in
              [fi.Delta((p,),(),()),fi.Delta((),(q,),()),fi.Delta((),(),())]]
    row = src.summarize(values)
    assert row["shared_share"] == .5 and row["pooled_shared_share"] == pytest.approx(16/17)
    assert row["n_shared_share"] == 2 and row["n_new_share"] == 0
    assert row["new_share"] is None and row["pooled_new_share"] is None
    another = src.summarize(values[:1])
    combined = src.aggregate([row,another])
    assert combined["shared_share"] == .25 and combined["n_shared_share"] == 2
    assert combined["pooled_shared_share"] == pytest.approx(8/17)
    assert math.isclose(combined["interaction"],0.)


def test_missing_stage_and_corrupt_weights_cannot_be_treated_as_zeros():
    with pytest.raises(ValueError):
        src.summarize([])
    with pytest.raises(ValueError):
        evaluate_fixture(torch.zeros(4,3,1), fi.Delta((factor([1.], float('nan')),),(),()),sd=False)
    with pytest.raises(ValueError):
        evaluate_fixture(torch.zeros(4,3), fi.Delta((),(),()),sd=False)


def test_canonical_dense_outputs_distinguish_exact_rotation_from_real_small_change():
    g = torch.Generator().manual_seed(1)
    a,b = torch.randn(5,7,generator=g)*.02, torch.randn(3,5,generator=g)*.02
    a[2:].zero_()
    b[:,2:].zero_()
    def snapshot(i,ids):
        return {"bank":{"p":{"updates":[]}}, "shared":{"count":i,"layers":{"p":{
            "a":a[ids], "b0":b[:,ids], "b1":torch.zeros_like(b)}}}}
    old,new = snapshot(1,[0,1,2,3,4]),snapshot(2,[1,0,2,3,4])
    x = torch.randn(8,4,7,generator=g).bfloat16()
    def evaluate():
        delta = fi.difference(old,new,"p","inflora")
        maps = fi.check_dense(old,new,"p","inflora",delta)
        return src.energies(x,delta,sd=False,maps=maps)
    row = evaluate()
    assert row["E_shared"] == 0 and row["shared_share"] is None
    new["shared"]["layers"]["p"]["b1"].add_(1.e-18)
    row = evaluate()
    assert 0 < row["E_shared"] < 1.e-32 and row["shared_share"] == 1


def test_old_panel_size_passes_and_undefined_share_are_part_of_evidence():
    x = torch.ones(16,3,1)
    delta = fi.Delta((),(),())
    row = evaluate_fixture(x,delta,sd=False)
    record = {k:str(row[k]) for k in ("E","E_host","E_shared","C_host_shared")}
    record.update(task="T",old_prompts="16",passes="3",host_fraction="")
    src.confirm_earlier(row,record,x,"T")
    for change in ({"old_prompts":"8"},{"passes":"4"},{"task":"X"},{"host_fraction":"0"}):
        with pytest.raises(ValueError):
            src.confirm_earlier(row,record | change,x,"T")


def test_multiple_frozen_sd_directions_only_last_one_is_new():
    def branch(i,c):
        a,b = factor([i],.1)
        return {"a":a,"b":b,"c":torch.tensor([c])}
    def snapshot(amps):
        directions = [branch(i+1,c) for i,c in enumerate(amps)]
        return {"bank":{"p":{"all":{"branches":directions}}},
                "shared":{"count":len(amps),"layers":{}}}
    old,new = snapshot([2.,3.]),snapshot([1.,5.,-2.])
    delta = fi.difference(old,new,"p","sd_lora")
    maps = fi.check_dense(old,new,"p","sd_lora",delta)
    row = src.energies(torch.ones(8,3,1),delta,sd=True,maps=maps)
    assert row["E_amp"] == pytest.approx(.3**2)
    assert row["E_new"] == pytest.approx(.6**2)
    assert row["C_amp_new"] == pytest.approx(-.36)
    assert row["shared_share"] == 0. and row["new_share"] == pytest.approx(.8)
