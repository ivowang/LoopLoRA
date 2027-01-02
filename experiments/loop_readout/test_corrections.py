import numpy as np
import pytest
from .corrections import cohorts, rows, validate, CLASSES


def test_weighted_and_conditional_decomposition():
    g = np.tile(np.arange(10), (32, 1))
    a = np.stack([g.copy(), g.copy()])
    b = a.copy()
    a[0, :, 0:4] = 9
    b[0, :, 2:6] = 9
    b[0, :, 3] = 8
    a[1, :, 3] = 8
    b[1, :, 8] = 7
    v = cohorts(a, b, g)
    r = rows(v)
    validate(r)
    assert len(r) == len(CLASSES) and r[0]["n"] == 64
    assert r[0]["gap"] == -50 and r[0]["change"] == -10
    assert r[1]["gap"] == 0 and r[2]["gap"] == -100
    assert r[3]["gap"] == 25
    with pytest.raises(ValueError):
        validate([dict(r[0], gap=2), *r[1:]])
    with pytest.raises(ValueError):
        cohorts(a, b[:, :-1], g)


def test_empty_group_is_missing():
    g = np.tile(np.arange(10), (16, 1))
    x = np.stack([g, g])
    r = rows(cohorts(x, x, g))
    validate(r)
    assert r[0]["n"] == 0 and r[0]["gap"] == ""
