from importlib import import_module
from types import SimpleNamespace

import numpy as np
import pytest
import torch

PKG = "experiments.loop-interventions-seed11."


def test_transfer_saves_each_factor_including_historical_and_signed_terms():
    gen = import_module(PKG + "transfer_generate")
    assert len(gen.PLAN) == 21
    assert list(gen.PLAN)[:2] == ["zero", "without-fisher.natural"]
    assert list(gen.PLAN)[-2:] == ["repeat-without-fisher.natural", "repeat-zero"]
    g = torch.Generator().manual_seed(2)
    old = dict(a=torch.rand(8, 26, generator=g), b=torch.rand(12, 8, generator=g))
    before = {"q": {"all": {"branches": [old], "history": []}}}
    x, y = torch.rand(40, 26, generator=g), torch.randn(12, 40, generator=g)
    assert (y < 0).any()
    result, size = gen.extend(before, {"q": (x, y)})
    assert size == 6
    merged = gen.rp.checker.collapse(result["q"], size)["all"]["branches"][0]
    want = old["b"].double() @ old["a"].double() + y.double() @ x.double()
    torch.testing.assert_close(merged["b"].double() @ merged["a"].double(), want)
    assert len(before["q"]["all"]["branches"]) == 1
    assert torch.equal(merged["a"][8:], x) and torch.equal(merged["b"][:, 8:], y)
    for bad in ({}, {"q": (x[:-1], y[:, :-1])}, {"q": (x.double(), y)}, {"q": (x, y[:, :-8])}):
        with pytest.raises(ValueError):
            gen.extend(before, bad)


def test_post_merge_drift_uses_deployed_rounded_anchor_and_candidate():
    gen = import_module(PKG + "transfer_generate")
    x = torch.ones((12, 10), dtype=torch.bfloat16)
    init = x.clone()
    init[0, 1] += 1
    current = x.clone()
    current[2, 3] += 2
    assert gen.energy(init, current).item() == pytest.approx(5)
    assert gen.energy(init, init).item() == 0
    with pytest.raises(ValueError):
        gen.energy(init, current.float())


def test_transfer_reporting_uses_same_anchor_and_loss_is_not_net_change():
    score = import_module(PKG + "transfer_scores")
    old = {"old": np.array([1.0, 0, 0.6]), "new": np.array([0.9, 0])}
    shifted = {"old": np.array([0.0, 1, 0.7]), "new": np.array([0.6, 1.0])}
    row = score.effects(old, shifted)
    np.testing.assert_allclose(row["old"], [-100, 100, 10])
    np.testing.assert_allclose(row["new"], [-30, 100])
    np.testing.assert_allclose(row["loss"], [100, 0, 0])
    with pytest.raises(ValueError):
        score.effects(old, shifted | {"old": np.array([0.0])})


def test_transfer_pairing_preserves_switch_weights_and_gain_side():
    score = import_module(PKG + "transfer_scores")
    cells = [
        SimpleNamespace(bench="trace", tasks=["a", "b"]),
        SimpleNamespace(bench="trace", tasks=["b", "c"]),
    ]
    x = [
        dict(old=np.ones(5) * 10, new=np.ones(12) * 2, loss=np.zeros(5)),
        dict(old=np.ones(12) * -2, new=np.ones(5) * 20, loss=np.ones(12) * 2),
    ]
    y = [{k: np.zeros_like(v) for k, v in obs.items()} for obs in x]
    paired = score.pair(cells, x, y)
    assert paired["old"]["mean"] == 4 and paired["new"]["mean"] == 11 and paired["loss"]["mean"] == 1


@pytest.mark.parametrize("kind", ("ouro", "inkling"))
def test_measured_reads_q_and_v_not_k_or_routing_rows(tmp_path, kind):
    save_file = pytest.importorskip("safetensors.torch").save_file
    gen = import_module(PKG + "transfer_generate")
    old = {}
    weights = {}
    packed = torch.full((6, 12), 9.0, dtype=torch.bfloat16)
    for q in (True, False):
        tag = "q_proj" if q else "v_proj"
        name = (
            f"model.layers.0.self_attn.{tag}.weight"
            if kind == "ouro"
            else (f"model.llm.layers.0.attn.{'wq_du' if q else 'wv_dv'}.weight")
        )
        weights[name] = torch.ones((1, 12), dtype=torch.bfloat16)
        old[f"core.0.{tag}"] = {"all": {"branches": [dict(a=torch.eye(12)[:8], b=torch.ones((1, 8)))]}}
        packed[0 if q else -1] = torch.tensor([2.0] * 8 + [1.0] * 4)
    worker = SimpleNamespace()
    if kind == "ouro":
        projection = SimpleNamespace(weight=packed)
        attn = SimpleNamespace(qkv_proj=projection, q_size=1, kv_size=1)
        layer = SimpleNamespace(self_attn=attn)
    else:
        attn = SimpleNamespace(qkvr=SimpleNamespace(weight=packed), split_sizes=[1] * 6)
        layer = SimpleNamespace(attn=attn)
    worker.model = SimpleNamespace(layers=[layer])
    path = tmp_path / "test.safetensors"
    save_file(weights, str(path))
    before = gen.rp.checker.REPLAY.deployed(worker, backbone=kind, weights=path, bank=old)
    digest, actual = gen.measured(worker, backbone=kind, weights=path, old=old)
    assert digest == before and actual == [0.0, 0.0]
    packed[0, 0] += 1
    packed[-1, 4] -= 2
    changed, distances = gen.measured(worker, backbone=kind, weights=path, old=old)
    assert changed == before and distances == [1.0, 4.0]


def test_tracking_logs_all_six_sources_without_substitution():
    t = import_module(PKG + "tracking")
    rows = [
        dict(i="2", mode=k, arm=arm, old="1", new="-2", loss="4")
        for k in ("natural", "global", "layer")
        for arm in t.design.ARMS
    ]
    checks = [
        dict(i="2", mode=m, label=k, side=s, changed="1")
        for m in ("within", "between")
        for k in ("zero", t.design.BASE + ".natural")
        for s in ("old", "new")
    ]
    points = t.transfer_scores(2, rows, checks)
    assert len(points) == 56
    assert points["layer_new_pp/ours-rank8"] == -2 and points["transfer_checks/within"] == 4
    with pytest.raises(ValueError):
        t.transfer_scores(2, [rows[1], *rows[1:]], checks)
    with pytest.raises(ValueError):
        t.transfer_scores(2, rows, checks[1:])
