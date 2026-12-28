import numpy as np
import pytest


def test_equal_mass_ties_do_not_depend_on_the_order_or_size_of_tasks():
    from experiments.loop_continuation.tail import contributions
    tasks={1:np.array([10.,10.,-1.,-1.]),2:np.array([10.,0.])}
    for group in (tasks,dict(reversed(list(tasks.items())))):
        z=contributions(group)
        assert len(z)==2
        for j in (1,2):
            assert z[j]["mass"]==pytest.approx(.5)
            assert z[j]["contribution"]==pytest.approx(5.)
            assert z[j]["leave_out"]==pytest.approx(10.)


def test_tail_fraction_and_signed_parts_recover_full_mean():
    from experiments.loop_continuation.tail import contributions
    data={1:np.r_[4.,np.full(9,-3.)],2:np.array([-2.])}
    result=contributions(data)
    assert result[1]["mass"]==pytest.approx(.5)
    assert result[2]["mass"]==pytest.approx(.5)
    assert result[1]["contribution"]==pytest.approx(2.)
    assert result[2]["contribution"]==pytest.approx(-1.)
    assert result[2]["tail"]==pytest.approx(1.)
    assert result[1]["leave_out"]==pytest.approx(-2)
    assert result[2]["leave_out"]==pytest.approx(4.)


def test_single_history_has_no_leave_out_and_empty_vectors_are_invalid():
    from experiments.loop_continuation.tail import contributions
    assert contributions({3:np.array([1.])})[3]["leave_out"] is None
    with pytest.raises(ValueError):
        contributions({3:np.array([])})
    with pytest.raises(ValueError):
        contributions({3:np.array([np.nan])})
