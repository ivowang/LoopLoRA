import pytest

from .test_report import fake
from .cohorts import partitions, cohort_rows


def data():
    rows = fake([0, 1, 0, 1])
    draws = [dict(x, sample=j, score=j < k) for x, k in zip(rows, [0, 1, 3, 8]) for j in range(8)]
    return {
        ("start", 4, "sample", "math"): draws,
        ("start", 4, "dev", "math"): rows,
        ("seq-sft-192", 4, "dev", "math"): fake([1, 1, 1, 0]),
        ("mixed-sft-192", 4, "dev", "math"): fake([0, 0, 1, 1]),
    }


def test_partition():
    p = data()
    strata = partitions(p["start", 4, "dev", "math"], p["start", 4, "sample", "math"])
    assert strata.tolist() == ["none", "variable", "variable", "all"]
    rows = cohort_rows(p)
    assert sum(x["n"] for x in rows) == 4 and len(rows) == 3
    v = next(x for x in rows if x["cohort"] == "variable")
    assert v["start_passes"] == 1 and v["seq_new"] == 1 and v["seq_lost"] == 0
    assert v["mixed_new"] == 1 and v["mixed_lost"] == 1 and v["seq_passes"] == 2
    assert v["gap"] == 50 and v["win"] == 1 and v["loss"] == 0


def test_partition_must_check_order():
    p = data()
    p["start", 4, "sample", "math"][0]["sample"] = 1
    with pytest.raises(ValueError):
        cohort_rows(p)
    p = data()
    p["start", 4, "dev", "math"].reverse()
    with pytest.raises(ValueError):
        cohort_rows(p)
    p = data()
    del p["mixed-sft-192", 4, "dev", "math"]
    assert cohort_rows(p) == []
