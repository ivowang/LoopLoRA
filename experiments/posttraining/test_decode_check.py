import pytest

from .decode_check import labels


def test_same_tasks_and_origins_only():
    rows = [{"uid": "a", "choice": 0, "score": True}, {"uid": "b", "choice": 2, "score": False}]
    swapped = [rows[0], {**rows[1], "choice": 3}]
    assert labels(rows, swapped) == [0, 2]
    with pytest.raises(ValueError):
        labels(rows, list(reversed(swapped)))
    with pytest.raises(ValueError):
        labels(rows, rows[:1])
