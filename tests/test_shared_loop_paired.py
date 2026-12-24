import numpy as np
import pytest


def test_item_breakdown_uses_the_same_initially_correct_examples():
    from experiments.shared_loop.paired import retention
    x = np.array([[1.,0.],[1.,1.],[1.,0.],[0.,1.]])
    y = np.array([[1.,1.],[1.,1.],[0.,1.],[1.,0.]])
    v = retention(x,y)
    assert v == {"n":4, "common":2, "lost_treatment":1, "lost_control":0, "retained_both":1,
                 "lost_both":0, "only_treatment":0,"only_control":1,"both_at_end":1,
                 "final_gain":1,"final_loss":2}
    for err in (y[:-1], y + .1):
        with pytest.raises(ValueError):
            retention(x,err)


def test_joint_draws_preserve_forgetting_and_task_weighting():
    from experiments.shared_loop.paired import intervals
    order = ["X","Y","Z"]
    ids = [np.zeros(k,dtype=int) for k in (3,2,1)]
    a = {"X":np.array([[.2,.4]]*3), "Y":np.array([[.6,.3]]*2), "Z":np.array([[.8,.8]])}
    b = {"X":np.zeros((3,2)),"Y":np.zeros((2,2)),"Z":np.zeros((1,2))}
    results = intervals(order, {"a":a,"b":b}, ids, [("a","b")], draws=100)
    expected = {"F":50.,"I":160/3,"L":5.,"oldF":35.,"oldI":40.,"last":80.}
    for key,value in expected.items():
        assert results["a/b"][key] == pytest.approx([value]*3)
    bad = a | {"Z":np.array([[.2,.8]])}
    with pytest.raises(ValueError):
        intervals(order, {"a":bad,"b":b}, ids, [("a","b")], draws=100)
    a["X"][0,1] += .2
    results = intervals(order, {"a":a,"b":b}, ids, [("a","b")], draws=100)
    assert results["a/b"]["F"][0] == pytest.approx(100*(1.5+.2/3)/3)
    assert results["a/b"]["F"][1] == pytest.approx(results["a/b"]["F"][2])
