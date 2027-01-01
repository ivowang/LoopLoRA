import pytest

from .comparisons import terminal, vs_start
from .outcomes import joint_counts, restore, check_effects, sources
from .test_comparisons import data
from .test_report import fake


def test_count_all_patterns_and_reconstruct_exact_contrasts():
    panels = data()
    counts = joint_counts(panels)
    assert len(counts) == 2 * 4 * 32
    assert sum(x["n"] for x in counts) == 16
    assert not any("uid" in x for x in counts)
    assert joint_counts(dict(reversed(panels.items()))) == counts
    decoded = restore([{k: str(v) for k, v in row.items()} for row in counts])
    check_effects(terminal(decoded), terminal(panels))
    check_effects(vs_start(decoded), vs_start(panels))
    wrong = terminal(panels)
    wrong[-1]["win"] += 1
    with pytest.raises(ValueError):
        check_effects(terminal(decoded), wrong)
    with pytest.raises(ValueError):
        check_effects(terminal(decoded), wrong[:-1])


def test_joint_counts_require_all_arms_matching_and_binary():
    p = data()
    del p["seq-rl-192", 4, "dev", "math"]
    with pytest.raises(ValueError):
        joint_counts(p)
    p = data()
    p["seq-rl-192", 4, "dev", "math"].reverse()
    with pytest.raises(ValueError):
        joint_counts(p)
    p = data()
    p["seq-sft-192", 4, "dev", "math"][0]["score"] = 0.5
    with pytest.raises(ValueError):
        joint_counts(p)


def test_no_duplicate_pattern_or_missing_cell():
    counts = joint_counts(data())
    for bad in (counts[:-1], [counts[1], *counts[1:]], [{**counts[0], "n": -1}, *counts[1:]]):
        with pytest.raises(ValueError):
            restore(bad)


def test_equal_score_can_mask_opposite_gains_and_retention():
    pairs = {
        "start": [1, 1, 1, 0, 0, 0],
        "seq-sft-192": [1, 0, 0, 1, 1, 0],
        "mixed-sft-192": [1, 1, 0, 0, 1, 0],
        "seq-rl-192": [1, 1, 1, 0, 0, 0],
        "mixed-rl-192": [1, 1, 1, 0, 0, 0],
    }
    panels = {(p, 4, "external", "math500"): fake(v) for p, v in pairs.items()}
    sft, rl = sources(joint_counts(panels))
    assert sft["objective"] == "sft" and sft["n"] == 6
    assert sft["seq_only_new"] == sft["mix_only_kept"] == 1
    assert sft["mix_only_new"] == sft["seq_only_kept"] == 0
    assert sft["both_new"] == sft["both_lost"] == 1
    assert sft["net"] == 0 and sft["different"] == 2
    assert rl["net"] == rl["different"] == 0
    assert rl["both_kept"] == rl["neither_new"] == 3
