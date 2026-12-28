"""Lock the split and coverage of the frozen continuation study."""
import pytest


def test_pairs():
    from experiments.loop_continuation.generate import pairs, validate
    panel = pairs()
    assert len(panel) == 54
    assert set(panel) == {(k, i) for i in range(1, 10) for k in range(i, 11)}
    assert {i for k, i in panel if k == 10} == set(range(1, 10))
    validate(panel)
    for bad in (panel[:-1], panel + [panel[0]], [(10, 10)] + panel[1:]):
        with pytest.raises(ValueError):
            validate(bad)


def test_counts():
    from experiments.loop_continuation.generate import counts
    rows = {(1, 1): [1, 0, 1], (10, 1): [0, 1, 0]}
    assert counts(rows, n_tasks=1) == (2, 1)
    with pytest.raises(ValueError):
        counts({**rows, (10, 1): [0]}, n_tasks=1)
