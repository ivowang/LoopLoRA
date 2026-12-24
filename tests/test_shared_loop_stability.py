import numpy as np
import pytest


def test_recovery_and_survival_are_not_net_forgetting():
    from experiments.shared_loop.stability import transitions
    # Two systems can have the same mean at the end while losing earlier correct examples.
    a = np.array([[1.,1.,1.,0.],[1.,0.,0.,0.],[1.,1.,0.,1.]])
    v = transitions(a, True)
    assert (v["initial_correct"],v["lost"],v["gained"],v["ever_lost"],v["recovered"],v["always"]) == (3,1,1,2,1,1)
    assert v["down"] == v["up"] == 25.
    assert v["net_loss"] == 0.
    c = transitions(np.array([[.1,.4],[.3,.2]]),False)
    assert c["down"] == pytest.approx(10.) and c["up"] == pytest.approx(10.) and c["lost"] is None
    with pytest.raises(ValueError):
        transitions(np.array([[1.,.1],[1.,.4]]),True)
    with pytest.raises(ValueError):
        transitions(np.array([[1.,float("nan")]]),False)


def test_leave_one_out_never_changes_the_last_stage_in_old_task_retention():
    from experiments.shared_loop.stability import omit
    rows = omit(["u","v","z"], [50.,30.,10.], [30.,40.,10.])
    assert rows == [dict(omit="u",F=25.,I=20.,L=-10.),dict(omit="v",F=20.,I=30.,L=20.),
                    dict(omit="z",F=35.,I=40.,L=5.)]
    with pytest.raises(ValueError):
        omit(["u","v","z"],[4.,2.,1.],[1.,1.,0.])
