import pytest
from .rule_sets import classify, summaries, coverage, masks, array_data


def test_id_overlap_and_multiplicity():
    known = [("a", "b"), ("x",), ("a", "b", "a")]
    ids, multisets = coverage(known)
    assert classify(["b", "a"], ids, multisets) == "same"
    assert classify(["a", "a", "b"], ids, multisets) == "same"
    assert classify(["a", "a"], ids, multisets) == "recombined"
    assert classify(["x", "b"], ids, multisets) == "recombined"
    assert classify(["a"], ids, multisets) == "alone"
    assert classify(["x", "y"], ids, multisets) == "some"
    assert classify(["y", "z"], ids, multisets) == "none"
    assert classify(["x"], ids, multisets) == "same"
    for bad in ([], [""], "a", ["x", None]):
        with pytest.raises(ValueError):
            classify(bad, ids, multisets)


def test_count_split_and_caps():
    labels = [("a",), ("a", "b"), ("c", "a"), ("x", "c")]
    groups = masks(labels, coverage([("a",), ("a", "b"), ("c",)]))
    assert groups["one"] == [0]
    assert groups["multi"] == [1, 2, 3]
    assert groups["multi_same"] == [1]
    assert groups["multi_recombined"] == [2]
    assert groups["multi_some"] == [3]
    assert "multi_none" not in groups

    def row(flags, end, loose):
        return dict(score=all(flags), end=end, loose=all(loose), flags=flags, loose_flags=loose)

    outputs = [
        row([1], "length", [1]),
        row([0, 1], "stop", [1, 1]),
        row([1, 1], "length", [1, 1]),
        row([0, 0], "stop", [0, 1]),
    ]
    values = array_data(outputs, labels, True)
    data = summaries(values, groups["multi"])
    assert data["n"] == 3 and data["success"] == 1 and data["nontruncated_pass"] == 0
    assert data["loose"] == 2 and data["partial"] == 1 and data["none_pass"] == 1
    assert data["constraints_passed"] == 3 and data["constraints"] == 6
    with pytest.raises(ValueError):
        array_data(outputs[::-1], labels, True)
    with pytest.raises(ValueError):
        array_data([dict(outputs[0], score=False)], labels[:1], True)
    dev = array_data([dict(score=False, end="stop", fraction=0.5)], [("a", "b")], False)
    assert summaries(dev, [0])["partial"] == 1
    with pytest.raises(ValueError):
        array_data([dict(score=False, end="stop", fraction=1.0)], [("a", "b")], False)


def test_partitions_and_sensitivity_check():
    from .publish_rules import partition, effect_cell

    data = [
        dict(
            group=q,
            n=n,
            success=x,
            partial=n - x,
            none_pass=0,
            truncated=1,
            nontruncated_pass=x - 1,
            constraints=n * 2,
            constraints_passed=n + x,
            loose=x,
        )
        for q, n, x in (("one", 4, 2), ("multi", 5, 3))
    ]
    both = {k: sum(x[k] for x in data) for k in data[0] if k != "group"}
    partition(both, data)
    with pytest.raises(ValueError):
        partition(dict(both, success=4), data)
    with pytest.raises(ValueError):
        partition(dict(both, partial=5), data)
    a, b = [dict(n=10, success=v) for v in (6, 5)]
    gap = dict(n=10, first=60.0, second=50.0, diff=10.0, low=-10.0, high=30.0, win=3, loss=2, tie=5)
    assert effect_cell(a, b, "success", gap) == "+10.00 [−10.00, +30.00]"
    with pytest.raises(ValueError):
        effect_cell(a, b, "success", dict(gap, n=9))
    with pytest.raises(ValueError):
        effect_cell(a, b, "success", dict(gap, win=2, loss=3))


def test_two_distinct_ids_only():
    rows = [("A", "A"), ("B", "A"), ("C", "C", "B"), ("A", "C"), ("A",)]
    groups = masks(rows, coverage([("A", "B"), ("C",)]))
    assert groups["pair_seen"] == [1]
    assert groups["pair_new"] == [3]
    assert groups["multi_recombined"] == [0, 2, 3]

def test_only_exact_multiset_counts_as_same():
    labels=[("a","b"),("b","c"),("a","a"),("a","c"),("a","b","a")]
    ref=coverage([("a","b","d"),("a","c")])
    groups=masks(labels,ref)
    assert groups["pair_seen"]==[3] and groups["pair_new"]==[0,1]
    assert groups["proper_subset"]==[0]
    assert groups["never_together"]==[1,2,4]
    assert groups["pair_embedded"]==[0] and groups["pair_separate"]==[1]
