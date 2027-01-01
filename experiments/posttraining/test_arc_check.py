import numpy as np
import pytest

from .arc_check import rotate, flagged, measures, original_changes, time_changes


def raw():
    return dict(
        id="r1",
        question="Choose a colour",
        choices={"label": ["1", "2", "3", "4"], "text": ["red", "blue", "green", "yellow"]},
        answerKey="2",
    )


def test_right_shift_maps_gold_and_preserves_original_case():
    a = raw()
    for r in range(4):
        v = rotate(a, r)
        assert v["choices"]["label"] == ["1", "2", "3", "4"]
        assert v["choices"]["text"][(1 + r) % 4] == "blue"
        assert v["answerKey"] == str((1 + r) % 4 + 1)
    assert a == raw()
    for r in (-1, 4):
        with pytest.raises(ValueError):
            rotate(a, r)
    a["choices"]["label"][0] = "2"
    with pytest.raises(ValueError):
        rotate(a, 2)


def test_flagged_order_references():
    assert not flagged(raw())
    for text in ("All of the above", "B and C", "The former", "no other options", "choices A-D"):
        v = raw()
        v["choices"]["text"][1] = text
        assert flagged(v)
        assert v["choices"]["text"][1] == text


def test_four_choices_are_aggregated_before_pairing():
    # The second prediction sticks to D. The last is consistently wrong after undoing the rotation.
    gold = [0, 2, 3]
    v = measures(gold, [[0, 1, 2, 3], [3, 3, 3, 3], [0, 1, 2, 3]])
    assert np.array_equal(v["accuracy"], [1, 0.25, 0])
    assert np.array_equal(v["original"], [1, 0, 0])
    assert np.array_equal(v["invariant"], [1, 0, 1])
    assert np.array_equal(v["always_correct"], [1, 0, 0])
    assert np.array_equal(v["choose_D"], [0.25, 1, 0.25])
    assert np.allclose(v["wrong_D"], [0, 1, 1 / 3])
    for bad in ([], [[0, 1, 2]], [[1, 2, 3, 4]], [[1, 2, 3, 0.5]]):
        with pytest.raises(ValueError):
            measures([0], bad)


def test_transient_effects_are_paired_by_original_item():
    old = {"answer": [0, 2], "predicted": [[0, 1, 2, 3], [2, 3, 0, 1]], "uid": ["a", "b"]}
    after = {**old, "predicted": [[3, 3, 3, 3], [2, 3, 0, 1]]}
    rows = time_changes(old, after)
    score = next(x for x in rows if x["metric"] == "accuracy")
    assert score["n"] == 2 and score["diff"] == -37.5 and score["loss"] == 1
    with pytest.raises(ValueError):
        time_changes(old, dict(after, uid=["b", "a"]))


def test_original_recovery_count_includes_wrong_to_wrong():
    gold = [0, 2, 3, 2]
    changes = original_changes(gold, [0, 1, 3, 3], [3, 3, 3, 2], [0, 1, 3, 2])
    assert changes["changed"] == 3 and changes["to_D"] == 2 and changes["from_D"] == 1
    assert changes["lost"] == changes["lost_to_D"] == changes["recovered"] == 1
    assert changes["reverted"] == 2 and changes["gained"] == changes["wrong_changed"] == 1


def test_exclusions_do_not_move_control_predictions():
    from .arc_check import observations

    a = [dict(uid=k, truth=dict(answer=n)) for n, k in enumerate(["u", "v", "w"])]
    variants = [a, a[::2], a[::2], a[::2]]
    preds = [[0, 1, 2], [1, 3], [2, 0], [3, 1]]
    view = observations(variants, [0, 2], [True, False], preds, "screened")
    assert view == dict(uid=["w"], answer=[2], predicted=[[2, 3, 0, 1]])
    variants[1].reverse()
    with pytest.raises(ValueError):
        observations(variants, [0, 2], [True, False], preds, "all")


def test_bound_receipt_and_legal_tokens(tmp_path):
    from .arc_check import load_checked
    from .common import digest, write

    path = tmp_path / "temp.json"
    variants = [[dict(allow=[11, 12, 13, 14])] * n for n in (297, 293, 293, 293)]
    record = dict(settings={"test": "one"}, tokens=[[14] * len(v) for v in variants], seconds=1.5)
    write(path, dict(data=record, sha=digest(record)))
    assert load_checked(path, record["settings"], variants)[0][0] == [3] * 297
    with pytest.raises(ValueError):
        load_checked(path, {"test": "changed"}, variants)
    record["tokens"][0][0] = 99
    write(path, dict(data=record, sha=digest(record)))
    with pytest.raises(ValueError):
        load_checked(path, record["settings"], variants)
    record["tokens"][0].pop()
    write(path, dict(data=record, sha=digest(record)))
    with pytest.raises(ValueError):
        load_checked(path, record["settings"], variants)
