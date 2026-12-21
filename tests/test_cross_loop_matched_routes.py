from importlib import import_module

import numpy as np
import pytest

m = import_module("experiments.cross-loop-prediction-seed11.matched_routes")


def test_non_shared_amplitudes_follow_each_rules_four_held_out_folds():
    rec = {
        a: [{"fold": f, "alpha": (j + 1) * 1e-5 * (1 + f)} for f in range(4)] for j, a in enumerate(m.r.RULES)
    }
    x = m.scales(rec)
    assert x.shape == (2, 4) and x[0, 2] == 3 * 1e-5 and x[1, 3] == 8 * 1e-5
    for bad in (rec["paired"][::-1], rec["paired"][:-1], [{"fold": 0, "alpha": 0}, *rec["paired"][1:]]):
        with pytest.raises(ValueError):
            m.scales(rec | {"paired": bad})


def test_every_question_matches_ordinary_held_response_and_original_denominators():
    ref = {"kl": np.ones((2, 13)) * 0.01, "gain": np.ones((2, 13)) * 0.002}
    counts = np.zeros((2, 4, 2, 4), dtype=np.int64)
    counts[..., 1] = 48
    counts[..., 3] = 98304
    obs = {**ref, "fixed_kl": ref["kl"] * 0.1, "fixed_gain": ref["gain"] * 0.2, "counts": counts}
    total = counts[..., 1::2].copy()
    m.validate(obs, ref, total)
    for bad in (
        {"kl": ref["kl"] + 1e-10},
        {"fixed_gain": np.full((2, 13), np.nan)},
        {"fixed_kl": -ref["kl"]},
        {"counts": counts * 2},
        {"counts": counts[:1]},
    ):
        with pytest.raises(ValueError):
            m.validate(obs | bad, ref, total)


def test_fixed_indices_recomputed_at_each_fold_specific_amplitude(monkeypatch):
    from contextlib import contextmanager
    from types import SimpleNamespace
    import torch

    gate = object()
    be = SimpleNamespace(
        model=SimpleNamespace(
            model=SimpleNamespace(layers=[SimpleNamespace(mlp=SimpleNamespace(gate=gate))])
        ),
        core_start=0,
        core_end=1,
    )
    ref = torch.tensor([[1.0]])
    block = SimpleNamespace(attention=torch.ones((1, 2)))
    batch = SimpleNamespace(
        groups=[(block, None, None, None)],
        old=SimpleNamespace(groups=[None]),
        hidden=lambda be, d: ref,
        metrics=lambda be, x, y: {"kl": np.array([0.001]), "nll": np.array([0.1])},
    )
    calls = []

    @contextmanager
    def hook(model, probe, alpha, depth, *args):
        calls.append((probe, alpha, len(args)))
        yield

    @contextmanager
    def trace(*args, **kw):
        yield [0]

    monkeypatch.setattr(m.r, "routing", trace)
    monkeypatch.setattr(m.r, "measured_write", hook)
    monkeypatch.setattr(m.ev, "inject", hook)
    obs = m.allocate(2)
    m.measure(be, batch, 3, ref, np.array([1]), np.array([0.1, 0.4]), ["p", "s"], 3, [0.05, 0.08], obs)
    assert calls == [("p", 0.05, 2), ("p", 0.05, 0), ("s", 0.08, 2), ("s", 0.08, 0)]
    assert np.isnan(obs["fixed_kl"][:, 0]).all()
    np.testing.assert_allclose(obs["fixed_gain"][:, 1], [0.3, 0.3])
