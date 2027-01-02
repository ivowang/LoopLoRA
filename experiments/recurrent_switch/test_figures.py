import numpy as np
import pytest

pytest.importorskip("matplotlib")
from . import BUDGETS, TASKS, MASKS
from .figures import locations, vectors, plots


def sample():
    tab, means = [], []
    z = np.random.default_rng(123)
    for task in TASKS:
        for n in BUDGETS:
            for key in ("success_pct", "answer_logp"):
                q = z.uniform(0, 100, 16) if key == "success_pct" else -z.random(16)
                spec = dict(metric=key, budget=str(n), task=task)
                means.append(dict(spec, **{"m" + k: str(x) for x, k in zip(q, MASKS)}))
                from .effects import contrasts

                u = contrasts(q[None, :])
                tab.append(
                    dict(
                        spec,
                        early_late_lo=u["early_late"] - 0.02,
                        early_late_hi=u["early_late"] + 0.02,
                        **u,
                    )
                )
    return tab, means


def test_direction_and_shape():
    tab, means = sample()
    f, t = locations(tab, means)
    assert f.shape == (12, 8) and t.shape == (12, 3)
    assert np.allclose(t[:, 0], f[:, 1] - f[:, 6])
    assert np.all(t[:, 1] < t[:, 2])
    left, right = vectors(tab)
    assert left.shape == right.shape == (12, 5)
    assert np.allclose(left[:, 4], f[:, -1] - f[:, 0])
    assert np.allclose(left[:, :4].sum(-1), left[:, 4])
    with pytest.raises(ValueError):
        locations(tab[1:], means)
    with pytest.raises(ValueError):
        vectors(tab + tab[:1])
    tab[0]["early_late"] += 0.2
    with pytest.raises(ValueError):
        locations(tab, means)


def test_two_renders():
    a, b = sample()
    x = plots(a, b)
    assert list(x) == ["equal-count", "per-loop"]
    assert all(v.startswith(b"\x89PNG") for v in x.values())
