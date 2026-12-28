import numpy as np
import pytest


def test_word_recovery_uses_equal_numbers_of_calls_and_all_coalitions():
    from experiments.loop_continuation.factorial import describe
    keys=np.arange(16)
    full=np.where(keys==15,1.,-1.)
    last_necessary=np.where((keys&8)>0,1.,-1.)
    a=describe(np.stack([full,last_necessary]),["a","b"],True)
    assert a["min1"]==a["min4"]==1 and a["min2"]==a["min3"]==0
    assert a["restored_8"]==1 and a["restored_7"]==0
    assert a["single_delta"]==.5
    assert a["phi_1"]==pytest.approx(.125) and a["phi_4"]==pytest.approx(.625)
    assert a["phi_delta"]==pytest.approx(.5) and a["nonmonotone"]==0
    assert a["single_lo"]==0 and a["single_hi"]==1
    assert describe(np.empty((0,16)),[],False)["single_delta"] is None
    with pytest.raises(ValueError):
        describe(np.ones((2,16)),["a","b"],True)


def test_nonmonotonic_cases_can_have_a_negative_contribution():
    from experiments.loop_continuation.factorial import describe
    keys=np.arange(16)
    ok=((keys%2==0)&(keys>0))|(keys==15)
    r=describe(np.where(ok,1,-1)[None,:],["a"],False)
    assert r["phi_1"]<0 and r["nonmonotone"]==1 and r["single_lo"] is None
    assert sum(r[f"phi_{j}"] for j in range(1,5))==pytest.approx(1.)


def test_all_and_only_comparable_errors_group_by_original_stage_and_batch():
    from experiments.loop_continuation.analysis import compact
    from experiments.loop_continuation.factorial import cases
    from test_continuation import mini_panel
    _,_,i,raw=mini_panel()
    raw["now_gap"][0,0]=-1
    d=compact(i,raw)
    a=cases(d,i)
    assert set(a)=={(8,0)}
    z=a[8,0]
    assert z["first"] and not z["final"] and z["pos"]==0 and z["pick"]
    np.testing.assert_array_equal(z["checks"],[-1,1,1,3])


def test_all_four_single_masks_and_each_control_are_ordered_by_actual_depth():
    import torch
    from types import SimpleNamespace
    from experiments.loop_continuation.exchange import Switch
    device=SimpleNamespace(step=1)
    layer=Switch(device,None,"q")
    a,b=torch.ones(1,1),torch.zeros(1,1)
    layer.select(a,b)
    for mask in range(16):
        layer.mask=mask
        for device.step in range(1,5):
            assert layer(a).item()==bool(mask&(1<<(device.step-1)))
