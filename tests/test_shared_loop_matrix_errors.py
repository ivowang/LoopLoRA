"""The CRG matrix decomposition uses the official parser and the original task denominators."""
import pytest

from experiments.shared_loop import matrix_errors as me


def _example(key, matrix, answer):
    return dict(id=key, metadata=dict(matrix=matrix, n=2), target=answer)


def test_correct_reproduction_does_not_count_as_copy_error():
    same = _example("a", [[0, 1], [1, 0]], "0 1\n1 0")
    rec = me.evaluate("binary_matrix", same, " [[0,1],[1,0]]  ")
    assert rec["correct"] and not rec["copy_error"]
    assert rec["correct_cells"] == rec["cells"] == 4
    assert not rec["far_cells"]


def test_incorrect_copy_and_invalid_have_distinct_counts():
    changed = _example("b", [[0, 1], [1, 1]], "0 1\n1 2")
    rec = me.evaluate("binary_matrix", changed, "0 1\n1 1")
    assert rec["copy_error"] and not rec["correct"]
    assert rec["correct_cells"] == 3 and rec["far_cells"] == 1 and rec["correct_far"] == 0
    invalid = me.evaluate("binary_matrix", changed, "0 1\n1")
    assert invalid["invalid"] and not invalid["copy_error"]
    assert invalid["correct_cells"] == 0 and invalid["cells"] == 4
    assert invalid["far_cells"] == 1 and invalid["correct_far"] == 0
    other = me.evaluate("binary_matrix", changed, "0 2\n1 1")
    assert other["other_error"] == 1 and other["copy_error"] == 0
    with pytest.raises(ValueError):
        me.evaluate("binary_matrix", changed | {"target":"0 1\n1 1"}, changed["target"])


def test_rotation_and_selected_cohort_use_the_same_ids():
    changed = _example("b", [[0, 1], [2, 3]], "2 0\n3 1")
    changed["metadata"]["num_rotations"] = 1
    exact = me.evaluate("rotate_matrix", changed, "2 0\n3 1")
    wrong = me.evaluate("rotate_matrix", changed | {"id": "a"}, "0 1\n2 3")
    assert not exact["far_cells"] and wrong["copy_error"]
    merged = me.aggregate([exact, wrong], {"a"})
    assert (merged["n"], merged["correct"], merged["copy_error"]) == (1, 0, 1)
    assert merged["cell_pct"] == 0.
    with pytest.raises(ValueError):
        me.aggregate([exact, wrong], {"a", "c"})
    with pytest.raises(ValueError):
        me.aggregate([exact, wrong, wrong])
