import pytest

from experiments.working_memory.breakdown import compact, contribution_rows, format_counts
from experiments.working_memory.report import control


@pytest.mark.parametrize("model,bench", [("ouro", "trace"), ("ouro", "crg"), ("inkling", "trace"),
                                         ("inkling", "crg")])
def test_old_task_comparison_is_an_exact_decomposition(model, bench):
    data, left = control(model, bench, "lora")
    _, right = control(model, bench, "inflora")
    a, b = [compact(data["order"], r["matrix"], r["metrics"]) for r in (left, right)]
    observations = contribution_rows(data["order"], a, b)
    assert len(observations) == len(data["order"])
    assert observations[-1]["subsequent"] == 0.
    for metric, key in (("final_delta", "average"), ("immediate_delta", "immediate")):
        assert sum(r[metric] for r in observations)/len(observations) == pytest.approx(
            100 * (left["metrics"][key] - right["metrics"][key]))
    assert sum(r["subsequent"] for r in observations[:-1])/(len(observations)-1) == pytest.approx(
        100 * (left["metrics"]["bwt"] - right["metrics"]["bwt"]))
    assert all(r["final_delta"] == pytest.approx(r["immediate_delta"] + r["subsequent"]) for r in observations)
    with pytest.raises(ValueError):
        compact(data["order"], left["matrix"], right["metrics"])


def test_crg_format_check_uses_counts_not_percent_rounding():
    row = {"a": {"correct": 4, "count": 10, "format_valid": 8},
           "b": {"correct": 1, "count": 10, "format_valid": 4}}
    assert format_counts(row) == {"count": 20, "correct": 5, "valid": 12}
    row["a"]["correct"] = 9
    with pytest.raises(ValueError):
        format_counts(row)


def test_old_tasks_and_final_task_account_for_the_endpoint_separately():
    from experiments.working_memory.breakdown import split_endpoint
    rows = [{"immediate_delta": -2., "subsequent": 1., "final_delta": -1.},
            {"immediate_delta": -4., "subsequent": 2., "final_delta": -2.},
            {"immediate_delta": 5., "subsequent": 0., "final_delta": 5.}]
    split = split_endpoint(rows)
    assert split["old_final"] == -1.5
    assert split["old_immediate"] == -3.
    assert split["old_bwt"] == 1.5
    assert split["new_final"] == 5.
    assert split["all_final"] == pytest.approx(2 / 3)
    assert (split["improved"], split["unchanged"], split["lower"]) == (0, 0, 2)
    with pytest.raises(ValueError):
        split_endpoint(list(reversed(rows)))


def test_completed_inkling_crg_joint_inflora_endpoint_is_not_the_bwt_gap():
    from experiments.working_memory.breakdown import split_endpoint, case
    data, r = control("inkling", "crg", "inflora")
    order = data["order"]
    matrix, stats, _ = case("inkling", "crg", "wm-inflora")
    treatment = compact(order, matrix, stats)
    baseline = compact(order, r["matrix"], r["metrics"])
    rows = contribution_rows(order, treatment, baseline)
    diff = split_endpoint(rows)
    assert diff["old_final"] == pytest.approx(-17 / 36)
    assert diff["old_immediate"] == pytest.approx(-26 / 36)
    assert diff["new_final"] == pytest.approx(33 / 4)
    assert diff["old_bwt"] == pytest.approx(.25)
    assert diff["all_final"] == pytest.approx(.4)
