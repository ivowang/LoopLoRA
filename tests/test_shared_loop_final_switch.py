import numpy as np
import pytest

from experiments.shared_loop.final_switch import compare, pool


def test_common_set_is_measured_immediately_before_the_last_switch():
    a = np.array([[1,1],[1,1],[1,0],[1,0],[0,1],[1,0]])
    b = np.array([[1,1],[1,0],[1,1],[1,0],[1,1],[0,1]])
    count = compare(a,b,True)
    assert count["n"] == 6 and count["common"] == 4
    assert count["retained_both"] == count["lost_both"] == 1
    assert count["only_treatment"] == count["only_control"] == 1
    assert count["overlap_loss"] == pytest.approx(100/6)
    assert count["treatment_change"] == pytest.approx(-200/6)
    assert count["control_change"] == pytest.approx(-100/6)


def test_mixed_tasks_keep_binary_counts_separate_from_equal_task_score_changes():
    a = np.array([[.3,.2],[.9,.4],[.8,.9]])
    b = np.array([[.4,.2],[.9,.6],[1.,.3]])
    mixed = compare(a,b,False)
    assert mixed["common"] is None
    assert mixed["overlap_loss"] == pytest.approx(100*.4/3)
    binary = compare(np.array([[1,1]]),np.array([[1,0]]),True)
    result = pool([mixed,binary])
    assert result["old_items"] == 4 and result["binary_items"] == 1
    assert result["common"] == result["only_treatment"] == 1
    assert result["control_change"] == pytest.approx((-40 - 100)/2)
    with pytest.raises(ValueError):
        compare(a,b,True)
    with pytest.raises(ValueError):
        compare(a,b[:2],False)
    with pytest.raises(ValueError):
        compare(a,np.full_like(b,np.nan),False)
