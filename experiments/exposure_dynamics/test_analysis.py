"""用已知逐题结果验证计数方向、分母和区间。"""

import pytest


def test_endpoint_splits_both_directions_and_overlapping_flags():
    from experiments.exposure_dynamics.analysis import endpoint

    # 即时、最终、混合、终点格式无效、触顶、频数。
    row = endpoint(
        [
            (1, 0, 1, 1, 1, 3),
            (0, 0, 1, 0, 0, 5),
            (1, 1, 0, 0, 0, 2),
            (0, 1, 0, 0, 0, 4),
            (1, 1, 1, 0, 0, 6),
            (0, 1, 1, 0, 0, 1),
            (1, 0, 0, 0, 1, 2),
            (0, 0, 0, 1, 0, 7),
        ]
    )
    assert (row["rows"], row["immediate"], row["final"], row["mixed"]) == (30, 13, 13, 15)
    assert (row["both"], row["lost"], row["gained"], row["neither"]) == (8, 5, 5, 12)
    assert (row["lost_invalid"], row["lost_length"], row["lost_invalid_length"]) == (3, 5, 3)
    assert (row["mixed_only_i1"], row["mixed_only_i0"]) == (3, 5)
    assert (row["serial_only_i1"], row["serial_only_i0"]) == (2, 4)
    assert (row["delta_i1"], row["delta_i0"], row["final_minus_mixed"]) == (-1, -1, -2)
    assert row["loss_pct"] == pytest.approx(500 / 13)


def test_shared_risk_separates_switches_from_entry_and_exit():
    from experiments.exposure_dynamics.analysis import matched

    # 左即时、左最终、右即时、右最终、频数。各方向的单边丢题只在交集内定义。
    row = matched(
        [
            (1, 1, 1, 0, 7),
            (1, 0, 1, 1, 4),
            (1, 0, 1, 0, 2),
            (1, 1, 1, 1, 7),
            (1, 0, 0, 0, 3),
            (1, 1, 0, 1, 8),
            (0, 1, 1, 0, 9),
            (0, 0, 1, 1, 4),
            (0, 0, 0, 1, 12),
        ]
    )
    assert (row["rows"], row["shared"], row["exited"], row["entered"]) == (56, 20, 11, 13)
    assert (row["left_risk"], row["right_risk"]) == (31, 33)
    assert (row["shared_left_only"], row["shared_right_only"], row["shared_both"]) == (4, 7, 2)
    assert (row["shared_left_lost"], row["shared_right_lost"]) == (6, 9)
    assert (row["exited_lost"], row["entered_lost"]) == (3, 9)
    assert (row["left_lost"], row["right_lost"]) == (9, 18)
    assert (row["shared_delta"], row["turnover_delta"], row["lost_delta"]) == (3, 6, 9)
    assert row["shared_delta_pp"] == 15


def test_zero_denominator_is_not_an_observed_zero():
    from experiments.exposure_dynamics.analysis import endpoint, matched, interval

    assert matched([(1, 0, 0, 1, 5)])["shared_delta_pp"] is None
    assert endpoint([(0, 1, 0, 0, 0, 2)])["loss_pct"] is None
    assert interval([(0, 0, 0)]) == (None, None)
    assert interval([(0, 0, 20)]) == (0, 0)


def test_interval_preserves_strata_and_question_weights():
    from experiments.exposure_dynamics.analysis import interval

    # 两个任务内部都没有变异。若混合重抽，区间会变宽。若任务等权，点值会变成零。
    assert interval([(3, 0, 3), (0, 1, 1), (0, 0, 0)]) == (50, 50)
    strata = [(1, 2, 7), (4, 2, 10)]
    lo, hi = interval(strata)
    assert lo < 0 < hi
    assert (lo, hi) == interval(strata)


def test_timing_distinguishes_first_miss_final_exit_and_two_endpoint_misses():
    from experiments.exposure_dynamics.analysis import timing

    # 已学完第 7 项。第 8 项后答错，第 9 项后恢复，第 10 项后又错。
    paths = {"1010": 5, "1000": 3, "1011": 2, "1111": 1, "0100": 6, "0000": 7, "0011": 4}
    summary, stages = timing(paths)
    assert (summary["lost"], summary["lost_after_recovery"]) == (8, 5)
    assert (summary["kept_after_recovery"], summary["always_correct"]) == (2, 1)
    assert (summary["neither"], summary["transient_only"], summary["never_correct"]) == (13, 6, 7)
    assert summary["gained"] == 4
    assert [r["first_miss_lost"] for r in stages] == [8, 0, 0]
    assert [r["last_exit_lost"] for r in stages] == [3, 0, 5]
    assert [r["lost_now"] for r in stages] == [10, 6, 5]
    assert [r["gained_now"] for r in stages] == [6, 11, 0]
    assert timing({"0": 8, "1": 2})[1] == []
