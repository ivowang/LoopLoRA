import pytest
import torch

from experiments.shared_loop import calibration as c


def test_underestimate_both_marginal_and_delta_by_same_factor_cancels():
    # Old activation only has a first component. All matrices map that component.
    x = torch.tensor([[[1.,0.],[2.,0.]]])
    w = torch.tensor([[1.,0.]],dtype=torch.float64)
    z = torch.zeros_like(w)
    hist = torch.tensor([1.25,.5,.25])
    old = c.fi.measure(x,(w,z,z),hist)
    change = c.fi.measure(x,(2*w,z,z),hist)
    r = c.ratios(old,change,4.)
    assert r["numerator"] == pytest.approx(.5)
    assert r["denominator"] == pytest.approx(.5)
    assert r["true_relative"] == pytest.approx(4.)
    assert r["joint_ratio"] == r["block_ratio"] == r["training_ratio"] == 1.
    assert r["training_log_error"] == 0.


def test_only_entry_marginals_go_in_the_denominator():
    x = torch.ones((1,3,1))
    w = torch.ones((1,1),dtype=torch.float64)
    z = torch.zeros_like(w)
    stats = torch.tensor([1.,2/3,2/3])
    old = c.fi.measure(x,(w,z,w),stats)
    r = c.ratios(old,old,1.8)
    assert r["true_relative"] == pytest.approx(9/5)
    assert r["block_ratio"] == pytest.approx(5/9)
    assert r["joint_ratio"] == pytest.approx(1.)
    assert r["training_ratio"] == pytest.approx(1.)
    with pytest.raises(ValueError):
        c.ratios(old,c.fi.measure(x,(z,z,z),stats),1.)
    with pytest.raises(ValueError):
        c.ratios(c.fi.measure(x,(z,z,z),stats),old,1.)


def test_switch_summary_takes_ratios_before_medians():
    records = [c.ratios(dict(U=1.,V=0.,block=d),dict(E=e,joint=f,block=f),e)
               for d,e,f in [(2.,1.,1.),(5.,2.,15.),(1.,3.,6.)]]
    row = c.summarize(records)
    assert row["joint_ratio"] == 1.5
    assert row["numerator"] == 2.
    assert row["denominator"] == 2.
    assert row["joint_ratio"] != row["numerator"]/row["denominator"]
    assert row["rho_training"] == pytest.approx(1.)
