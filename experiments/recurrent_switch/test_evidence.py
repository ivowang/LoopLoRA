import numpy as np
import pytest

from .evidence import paths, expand, readout, table_check, moments


def test_paths():
    rng = np.random.default_rng(101)
    a = rng.integers(0, 2, (256, 16))
    a[4] = a[3]
    rows = paths(a)
    assert len(rows) <= 255
    assert np.array_equal(expand(rows).sum(0), a.sum(0))
    with pytest.raises(ValueError):
        expand(rows[1:])
    with pytest.raises(ValueError):
        expand([dict(rows[0], bits="2" * 16), *rows[1:]])


def test_table():
    z = np.arange(16)[None, :] + np.arange(256)[:, None]
    effects, row = readout(z, dict(task="t", budget=16, metric="z"))
    assert effects["early_late"] == 9
    assert row["m0000"] == 127.5
    table_check(effects, row)
    with pytest.raises(ValueError):
        table_check(dict(effects, shapley1=1), row)
    with pytest.raises(ValueError):
        table_check(effects, dict(row, m1111=0))


def test_joint():
    d = dict(
        n_answer=np.ones(256),
        answer_logp=np.ones((256, 16)) * -0.1,
        target_logp=np.ones((256, 16)) * -0.1,
        eos_logp=np.ones((256, 16)) * -0.1,
    )
    f = dict(
        correct=np.ones((256, 16), bool),
        format_valid=np.ones((256, 16), bool),
        stop=np.ones((256, 16), bool),
    )
    k = moments(d, f)
    assert k["success_pct"].mean() == 100
    assert k["answer_logp"].mean() == pytest.approx(-0.1)
