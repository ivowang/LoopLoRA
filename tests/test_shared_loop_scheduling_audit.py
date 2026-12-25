"""Extra offline checks on the two aligned timing repeats, without a GPU."""
from types import SimpleNamespace

import pytest

from experiments.shared_loop import throughput as timing
from experiments.shared_loop import scheduling_audit as audit


def test_private_token_capture_is_bound_to_every_public_fingerprint():
    tokenizer = SimpleNamespace(decode=lambda ids, **kw: "".join(map(str, ids)))
    outputs = [SimpleNamespace(token_ids=(3, 4), finish_reason="length"),
               SimpleNamespace(token_ids=(0,), finish_reason="stop")]
    sample = timing.capture(tokenizer, outputs, [2, 2])
    assert sample["outputs"] == timing.fingerprints(tokenizer, outputs, [2, 2])
    assert audit.decode(sample, tokenizer) == ["34", "0"]
    sample["generated_ids"][0][0] = 7
    with pytest.raises(ValueError):
        audit.decode(sample, tokenizer)


def test_distinct_text_and_scoring_changes_are_paired_by_mode_and_repeat():
    # Each lettered task repeats its own two or one rows, not the whole panel.
    tasks = {"C-STANCE": [{"target": "A"}, {"target": "B"}], "ScienceQA": [{"target": "D"}]}
    first = ["A", "B", "A", "B", "D", "D"]
    other = ["A ", "B", "C", "B", "D: explanation", "D"]
    data = audit.scored_pairs(tasks, [first, first], [other, first], copies=2)
    assert [r["task"] for r in data] == list(tasks)
    assert data[0]["pairs"] == 8 and data[0]["unique_text"] == 1
    assert data[1]["pairs"] == 4 and data[1]["unique_score"] == 0
    assert data[0]["lower"] == 2 and data[0]["higher"] == 0
    total = audit.combine(data)
    assert total["pairs"] == 12
    assert total["text_changes"] == 3 and total["score_changes"] == 2
    assert total["text_pct"] == 25. and total["score_pct"] == pytest.approx(100*2/12)
    assert total["score_delta"] == -12.5  # equal task weighting despite unequal sizes
    assert total["unique"] == 3 and total["unique_score"] == 1
    with pytest.raises(ValueError):
        audit.scored_pairs(tasks, [first], [other, other], copies=2)
    with pytest.raises(ValueError):
        audit.scored_pairs(tasks, [first], [other[:-1]], copies=2)


def test_to_original_versus_same_mode_and_steps_per_window():
    modes = ["original", "pool", "task", "task", "pool", "original"]
    comparisons = list(audit.pairs(modes))
    assert ("original", "pool", [0, 5], [1, 4]) in comparisons
    assert ("original", "task", [0, 5], [2, 3]) in comparisons
    assert ("repeat", "original", [0], [5]) in comparisons
    assert ("repeat", "pool", [1], [4]) in comparisons
    assert len(comparisons) == 5
    with pytest.raises(ValueError):
        list(audit.pairs(modes[:-1]))
    groups = audit.bucket({"1": 1, "5": 2, "16": 3, "17": 4, "127": 5, "128": 6})
    assert sum(groups.values()) == 21 and groups["n_1_16"] == 6 and groups["n_128"] == 6
    with pytest.raises(ValueError):
        audit.bucket({"129":1})


def test_step_decomposition_reconstructs_wall_speed_and_is_not_device_time():
    a = dict(seconds=20., steps=2000, requests=1000)
    b = dict(seconds=10., steps=500, requests=1000)
    result = audit.decomposition(a, b)
    assert result["steps_ratio"] == 4.
    assert result["orig_ms"] == 10. and result["mode_ms"] == 20.
    assert result["speedup"] == 2.
    with pytest.raises(ValueError):
        audit.decomposition(a, b | {"requests":999})


def test_report_rejects_duplicate_arms_and_unexpected_raw_fields():
    rows = [dict(arm="lag"), dict(arm="lag-lora")]
    key = lambda row: row["arm"]
    assert set(audit.index(rows, key, 2)) == {"lag", "lag-lora"}
    with pytest.raises(ValueError):
        audit.index(rows + rows[:1], key, 2)
    with pytest.raises(ValueError):
        audit.index(rows[:1] * 2, key, 2)
    with pytest.raises(ValueError):
        audit.report.public_receipt({"profile": {}, "generated_ids": [[0]]}, "hash", [1.] * 32)


def test_equal_replays_can_still_score_copies_of_a_prompt_differently():
    tasks = {"C-STANCE": [{"target": "A"}, {"target": "B"}], "ScienceQA": [{"target": "D"}]}
    first = ["A", "B", "C", "B", "A", "B", "D", "D: yes", "D"]
    assert audit.combine(audit.scored_pairs(tasks, [first], [first], 3))["score_changes"] == 0
    result = audit.copy_differences(tasks, first, 3)
    assert result == [
        dict(task="C-STANCE", prompts=2, differing_text=1, differing_score=1),
        dict(task="ScienceQA", prompts=1, differing_text=1, differing_score=0),
    ]
    with pytest.raises(ValueError):
        audit.copy_differences(tasks, first[:-1], 3)
