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
