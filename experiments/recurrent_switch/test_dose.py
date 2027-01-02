import numpy as np
import pytest

pytest.importorskip("matplotlib")
from . import MASKS, TASKS, BUDGETS
from .dose import trajectories, diagram


def rows():
    return [
        dict(
            task=task,
            budget=str(b),
            metric="answer_logp",
            **{"m" + m: -i * 0.03 for i, m in enumerate(MASKS)},
        )
        for task in TASKS
        for b in BUDGETS
    ]


def test_mask_order():
    data = rows()
    t = trajectories(data, "answer_logp")
    assert t.shape == (4, 3, 16) and np.allclose(t[..., 0], 0)
    assert np.allclose(t[..., 12], -0.36) and np.allclose(t[..., 3], -0.09)
    assert diagram(data, "answer_logp").startswith(b"\x89PNG")
    for bad in (data[:-1], data + data[:1]):
        with pytest.raises(ValueError):
            trajectories(bad, "answer_logp")
