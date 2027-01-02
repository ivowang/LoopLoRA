import numpy as np
import pytest

pytest.importorskip("matplotlib")
from . import letter_figures as lf
from . import letter_calibration as lc


def test_direction_and_aggregate_counts():
    left = np.array([[0, 1, 0], [1, 0, 0]])
    right = np.array([[1, 0, 0], [1, 0, 1]])
    assert lf.counts(left, right) == (1, 2, -1)
    with pytest.raises(ValueError):
        lf.counts(left, right[::-1, 1:])
    with pytest.raises(ValueError):
        lf.counts(left, right + 1)


def test_forecast_uses_topic_errors_and_keeps_individual_seeds():
    rows = [
        dict(
            model=m,
            orders=str(n),
            objective=o,
            seed=str(s),
            topic_rmse=str(3 * i + 0.1 * j),
            pooled_rmse="100",
        )
        for n in (6, 8)
        for o in lc.OBJECTIVES
        for i, m in enumerate(lc.MODELS)
        for j, s in enumerate((*lc.SEEDS, "all"))
    ]
    x = lf.predict_grid(rows)
    assert x.shape == (2, 2, 4, 4)
    assert x[0, 0, 1, 2] == 3.2
    with pytest.raises(ValueError):
        lf.predict_grid(rows[:-1])
    with pytest.raises(ValueError):
        lf.predict_grid(rows + [rows[0]])
