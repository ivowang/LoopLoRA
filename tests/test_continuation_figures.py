import numpy as np
import pytest


def test_loss_groups_partition_all_terminal_losses_without_confusing_the_pick():
    from experiments.loop_continuation.figures import loss_groups
    x=dict(lost=20,covered=14,at_repair=11,return_c=5,at_pick=7)
    np.testing.assert_allclose(loss_groups(x),[25,30,15,30])
    with pytest.raises(ValueError):
        loss_groups(dict(x,covered=7))


def test_intervals_use_the_right_reference_and_no_imputed_sparse_score():
    from experiments.loop_continuation.figures import interval
    x=dict(status="ok",dll_on=.02,dll_on_lo=-.05,dll_on_hi=.08)
    assert interval(x,"dll_on",1000)==(20.,-50.,80.)
    assert interval(dict(x,status="sparse"),"dll_on",1000) is None


def test_risk_scale_uses_a_shared_unit_boundary_and_does_not_drop_negatives():
    from experiments.loop_continuation.figures import coordinate
    xs=np.array([-1.,.0,.5,1.,10.,50.])
    v=coordinate(xs)
    assert np.isfinite(v).all()
    assert (np.diff(v)>0).all() and v[0]==-v[3] and v[1]==0


def test_replacement_partitions_count_shared_restorations_once():
    from experiments.loop_continuation.figures import restore_groups
    v=dict(prefix_only=3,last_only=1,each_alone=4,neither=2,comparable=10)
    np.testing.assert_allclose(restore_groups(v),[30,40,10,20])
    with pytest.raises(ValueError):
        restore_groups(dict(v,comparable=11))


def test_single_switch_rates_overlap_but_minimum_sizes_partition():
    from experiments.loop_continuation.figures import switch_rates
    x=dict(restored_1=4,restored_2=3,restored_4=1,restored_8=7,
           min1=7,min2=1,min3=0,min4=2,n=10)
    singles,minimum=switch_rates(x)
    np.testing.assert_allclose(singles,[40,30,10,70])
    np.testing.assert_allclose(minimum,[70,10,0,20])
    for bad in (dict(x,restored_8=8),dict(x,min3=1),dict(x,n=0)):
        with pytest.raises(ValueError):
            switch_rates(bad)


def test_precision_scatter_checks_the_plotted_magnitudes_and_draws_every_position():
    from experiments.loop_continuation.figures import precision_values
    panels={1:{"delta":np.array([[1.,2.]]*3),"slope":np.array([[0.,2.]]*3)},
            2:{"delta":np.array([[-2.]]*3),"slope":np.array([[-2.]]*3)}}
    x,y=precision_values(panels,1,{"n":"3","rmse_ratio":1./3.})
    np.testing.assert_allclose(x,[1.,2.,-2.])
    np.testing.assert_allclose(y,[0.,2.,-2.])
    with pytest.raises(ValueError):
        precision_values(panels,2,{"n":"3","rmse_ratio":.1})

def test_full_vocabulary_panels_keep_ties_and_distinguish_empty_groups():
    from experiments.loop_continuation.figures import add_partition
    row = dict(n="10", correct="4", same="2", other="1", tie="3")
    assert add_partition(row) == (4, 2, 1, 3)
    assert add_partition({k:"0" for k in row}) == (0, 0, 0, 0)
    with pytest.raises(ValueError):
        add_partition(dict(row, same="5"))
    with pytest.raises(ValueError):
        add_partition(dict(row, other="-1", tie="5"))
