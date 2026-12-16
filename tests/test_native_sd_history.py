from importlib import import_module

import pytest
import torch

audit = import_module("experiments.trace-native-ce-seed11.sd_history")


def branch(a, b, amplitude):
    return {"a": torch.tensor(a, dtype=torch.float64), "b": torch.tensor(b, dtype=torch.float64),
            "c": torch.tensor(amplitude, dtype=torch.float64)}


def test_cross_terms_and_last_task_exclusion():
    parts = [branch([[1, 0], [0, 1]], [[0.6, 0.8]], 1),
             branch([[0, 1], [1, 0]], [[1, 0]], -1),
             branch([[1, 0], [0, 1]], [[1, 0]], 100)]
    dense = torch.stack([(x["b"] @ x["a"]).flatten() for x in parts])
    gram = audit.gram(parts)
    torch.testing.assert_close(gram, dense @ dense.T)
    # Two identical projections. The newest task has a large amplitude but is excluded.
    stats = audit.history(2 * gram, [2, 1], [1, -1, 100])
    old, new = 2 * dense[0] + dense[1], dense[0] - dense[1]
    assert stats["norm_before"] == pytest.approx(float(old.norm()) * 2**0.5)
    assert stats["norm_after"] == pytest.approx(float(new.norm()) * 2**0.5)
    assert stats["cosine"] == pytest.approx(float((old @ new) / (old.norm() * new.norm())))


def test_amplitudes_may_change_but_directions_must_be_identical():
    old = branch([[1, 0]], [[1]], 1)
    updated = branch([[1, 0]], [[1]], 0.25)
    current = branch([[0, 1]], [[1]], -1)
    audit.check([old], [updated, current], [0.25, -1], 1)
    with pytest.raises(ValueError, match="direction"):
        audit.check([old], [branch([[0, 1]], [[1]], 0.25), current], [0.25, -1], 1)
    with pytest.raises(ValueError, match="amplitude"):
        audit.check([old], [updated, current], [1, -1], 1)
    with pytest.raises(ValueError, match="unit"):
        audit.check([old], [updated, branch([[0, 2]], [[1]], -1)], [0.25, -1], 1)
