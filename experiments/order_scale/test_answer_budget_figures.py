import numpy as np
import pytest

pytest.importorskip("matplotlib")
from . import answer_budget_figures as f
from . import answer_budget as a


@pytest.fixture(scope="module")
def tables():
    x = np.random.default_rng(1250)
    data = {k: x.choice(list("pqqsrtwWiIT"), (18, n)) for k, n in a.SUITES.items()}
    return a.compute(data, False)


def test_budget_identity(tables):
    effects = f.components(tables["contrasts"])
    assert effects.shape == (2, len(f.ORDER), 5, 3)
    assert np.allclose(effects[:, :, -1, 2], 0.0)
    with pytest.raises(ValueError):
        f.components(tables["contrasts"] + tables["contrasts"])


def test_cause_total_score_and_denominator(tables):
    rows = tables["contrasts"]
    x = f.causes(rows)
    assert x.shape == (2, len(f.ORDER), 5, 2)
    assert np.array_equal(x[:, :, :4].sum(2), x[:, :, 4])
    edited = [
        dict(r, count=999) if (r["measure"] == "cap_win" and r["left"] == "MCI") else r
        for r in rows
    ]
    with pytest.raises(ValueError):
        f.causes(edited)
    with pytest.raises(ValueError):
        f.causes([r for r in rows if r["measure"] != "final"])
