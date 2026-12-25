import numpy as np
import pytest


def scores(*rows):
    return 100 * np.array([list(map(int, row)) for row in rows])


def test_counts_preserve_both_directions_and_separate_spaced_from_consecutive_hits():
    from experiments.long_training_retention.crg_histories import counts

    # Both endpoints wrong, except if the string starts or ends in one.
    seq = scores("10000", "01000", "01010", "01100", "00000", "00001", "11111", "01110", "10001")
    m = scores("111110100")[0]
    out = counts(m, seq)
    assert (out["mixed"], out["acquired"], out["final"], out["ever"]) == (6, 3, 3, 8)
    assert (out["lost"], out["gained"], out["middle"], out["once"], out["spaced"], out["consecutive"]) == (
        1,
        1,
        4,
        1,
        1,
        2,
    )
    assert (out["mixed_only"], out["old"], out["later"], out["later_consecutive"], out["never"]) == (
        5,
        1,
        3,
        1,
        1,
    )
    assert (out["final_only"], out["ever_only"]) == (2, 3)


def test_last_task_has_no_loss_or_intervening_opportunities():
    from experiments.long_training_retention.crg_histories import counts

    out = counts(scores("011")[0], scores("1", "0", "1"))
    assert (out["lost"], out["gained"], out["middle"], out["never"], out["ever_only"]) == (0, 0, 0, 1, 1)


def test_joint_uses_the_same_questions_at_all_stages():
    from experiments.long_training_retention.crg_histories import joint

    m = scores("1111010")[0]
    a = scores("00", "01", "00", "10", "01", "00", "10")
    b = scores("00", "00", "10", "11", "00", "00", "01")
    out = joint(m, a, b)
    assert (out["neither"], out["inflora_only"], out["fisher_only"], out["both"]) == (2, 1, 1, 1)
    assert out["both_final_miss"] == 3
    assert out["both_without_mixed"] == 1
    with pytest.raises(ValueError):
        joint(m, a, b[:, :1])


@pytest.mark.parametrize("m,path", [([0], [[50]]), ([100], [[]]), ([0, 0], [[100]]), ([np.nan], [[0]])])
def test_reject_invalid_streams(m, path):
    from experiments.long_training_retention.crg_histories import counts

    with pytest.raises(ValueError):
        counts(np.array(m), np.array(path))


def test_rebuild_checks_order_counts_and_lengths():
    from experiments.long_training_retention.crg_histories import assemble

    a, p = scores("10", "01")
    rows = [dict(item=k, cluster=k, task="ab", score=val) for k, val in enumerate([0, 100])]
    assert np.array_equal(assemble("ab", [0, 1], a, p, [rows]), scores("100", "011"))
    with pytest.raises(ValueError):
        assemble("ab", [0, 1], a, p, [rows[::-1]])
    with pytest.raises(ValueError):
        assemble("ab", [0, 1], a, p, [rows[:1]])


def test_full_streams_recover_published_endpoint_and_best_across_stages():
    from experiments.long_training_retention.crg_histories import build

    detailed, common = build()
    assert len(detailed) == 90 and len(common) == 20
    entries = [
        x
        for x in detailed
        if x["tag"] == "inkling-crg" and x["budget"] == 256000 and x["method"] == "inflora"
    ]
    assert [sum(x[k] for x in entries) for k in ("mixed", "acquired", "final", "ever", "consecutive")] == [
        1354,
        1284,
        1277,
        1346,
        8,
    ]
    for row in common:
        assert sum(row[k] for k in ("both", "inflora_only", "fisher_only", "neither")) == row["mixed"]
        assert row["neither"] <= row["both_final_miss"]
