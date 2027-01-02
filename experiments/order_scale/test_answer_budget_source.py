from copy import deepcopy
import pytest
from . import answer_budget_source as src


def test_bad_joins_and_missing_scores():
    rows = [
        {
            "uid": i,
            "sample": 0,
            "score": i % 2 == 0,
            "status": "pass" if i % 2 == 0 else "wrong",
            "end": "stop",
            "n_tokens": 10,
        }
        for i in range(96)
    ]
    keys = list(range(96))
    assert src.join("math", rows, keys) == list("pw" * 48)
    bad = deepcopy(rows)
    bad[2]["status"] = "execution_failed"
    bad[2]["score"] = False
    with pytest.raises(ValueError):
        src.join("math", rows[::-1], keys)
    with pytest.raises(ValueError):
        src.join("math", bad, keys)
    with pytest.raises(ValueError):
        src.join("math", rows[:-1], keys[:-1])
    bad = deepcopy(rows)
    bad[2]["sample"] = 1
    with pytest.raises(ValueError):
        src.join("math", bad, keys)
    dup = [dict(r, uid=1) for r in rows]
    with pytest.raises(ValueError):
        src.join("math", dup, [1] * 96)
