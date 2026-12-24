from copy import deepcopy

import pytest


def test_all_forced_positions_kept_and_normal_stopping_reported_separately():
    from experiments.shared_loop.preflight_report import counts
    row = {"tokens":[1,2,3,4,5,6,7,8], "top":[[x] for x in range(1,9)], "gaps":[0.]*8}
    second = deepcopy(row)
    second["tokens"][4] = 9
    second["top"][4].append(9)
    second["gaps"][4] = 3.51
    c = counts([row,second],{2})
    assert (c["all_n"],c["all_hit"],c["after_eos"],c["through_eos_n"],c["through_eos_hit"]) == (16,15,12,4,4)
    assert c["all_max"] == 3.51 and c["through_eos_max"] == 0.
    assert counts([row,second],{9})["through_eos_n"] == 13
    with pytest.raises(ValueError):
        counts([row,dict(second,gaps=[1.])],{9})
