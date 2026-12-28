"""Unit tests for the four explicit Q/V calls, not a vLLM model download."""
from itertools import product
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from experiments.depth_mix import policy as p
from experiments.depth_mix import generate as gen
from experiments.loop_correction.deploy import Layout, Worker


def test_fixed_panel():
    binary = {"".join(s) for s in product("ON", repeat=4)}
    policies = binary | {"U25", "U50", "U75"}
    assert len(p.POLICIES) == 19 and set(p.POLICIES) == policies
    assert set(p.jobs()) == {(1, "NNNN")} | set(product(range(2, 11), policies))
    assert len(p.jobs()) == 172
    assert p.fractions("NNNO") == (1, 1, 1, 0)
    assert p.fractions("ONNN") == (0, 1, 1, 1)
    assert p.fractions("NOON") == (1, 0, 0, 1)
    assert p.fractions("U25") == (0.25,) * 4
    for label in policies - {"OOOO", "NNNN"}:
        m = p.uniform(label)
        assert set(p.fractions(m)) == {sum(p.fractions(label)) / 4}
    for label in ("NNO", "XNON", "OOOOO", "U0", "U33", "U100", ""):
        with pytest.raises(ValueError):
            p.fractions(label)
    assert p.stages(1) == (1, 1)
    assert p.stages(10) == (9, 10)
    with pytest.raises(ValueError):
        p.stages(0)


def fixture():
    torch.manual_seed(38)
    module = nn.Linear(3, 9, bias=False, dtype=torch.bfloat16)
    attn = nn.Identity()
    layout = Layout(0, attn, module, (3, 3, 3), "ouro")
    worker = Worker([layout], 4)
    def state():
        return {name: {"updates": [(torch.randn(2, 3), torch.randn(3, 2))]} for name in layout.name}
    old, new = state(), state()
    keys = tuple(worker.load(s, "inflora") for s in (old, new))
    return worker, (old, new), keys


def test_switch_exact_fp32_delta_only_and_shared_per_call():
    worker, states, keys = fixture()
    lay, = worker.layouts
    orig = lay.base.detach().clone()
    pair = gen.Adjacent(worker, states, keys)
    for label in list(p.POLICIES) + ["OOOO", "NNNN"]:
        folded = pair.apply(label)
        assert lay.module.weight is lay.base
        if label in ("OOOO", "NNNN"):
            assert folded == keys[int(label == "NNNN")]
        for d, f in enumerate(p.fractions(label)):
            lay.enter(None, (), {"current_ut": d})
            assert torch.equal(lay.module.weight[3:6], orig[3:6])
            for idx, name in zip([0, 2], lay.name):
                a, b = states[0][name]["updates"][0]
                c, e = states[1][name]["updates"][0]
                delta = (1-f) * (b @ a) + f * (e @ c)
                actual = lay.module.weight.chunk(3)[idx]
                assert torch.equal(actual, (orig.chunk(3)[idx].float() + delta).bfloat16())
        assert worker.check() == 1
        assert lay.module.weight is lay.layers[3]
        assert pair.verify(label, folded) is None
    assert torch.equal(lay.base, orig)


def test_reject_swapped_sources_misordered_loops_and_mutated_matrices():
    worker, states, keys = fixture()
    with pytest.raises(ValueError):
        gen.Adjacent(worker, states[::-1], keys)
    pair = gen.Adjacent(worker, states, keys)
    folded = pair.apply("NNNO")
    lay, = worker.layouts
    with pytest.raises(ValueError):
        lay.enter(None, (), {"current_ut": 1})
    for d in range(4):
        lay.enter(None, (), {"current_ut": d})
    assert worker.check() == 1
    assert pair.verify("NNNO", folded) is None
    lay.layers.reverse()
    lay.module.weight = lay.layers[3]
    with pytest.raises(ValueError, match="prescribed call order"):
        pair.verify("NNNO", folded)
    lay.layers.reverse()
    lay.module.weight = lay.layers[3]
    with torch.inference_mode():
        lay.layers[0][4, :].zero_()
    with pytest.raises(ValueError, match="K changed"):
        pair.verify("NNNO", folded)


def test_engine_excludes_stale_kv_and_non_eager():
    cfg = SimpleNamespace(cache_config=SimpleNamespace(enable_prefix_caching=False),
                          model_config=SimpleNamespace(enforce_eager=True))
    engine = SimpleNamespace(vllm_config=cfg, has_unfinished_requests=lambda: False)
    gen.idle(engine)
    cfg.cache_config.enable_prefix_caching = True
    with pytest.raises(ValueError):
        gen.idle(engine)
    cfg.cache_config.enable_prefix_caching = False
    cfg.model_config.enforce_eager = False
    with pytest.raises(ValueError):
        gen.idle(engine)
    cfg.model_config.enforce_eager = True
    engine.has_unfinished_requests = lambda: True
    with pytest.raises(ValueError):
        gen.idle(engine)


def test_exclusive_claim_without_skipping_wrong_identity(tmp_path):
    with gen.claim(tmp_path, "a") as run:
        assert run
        with gen.claim(tmp_path, "a") as second:
            assert not second
    # Crash before committing a job must not mark it done.
    with gen.claim(tmp_path, "a") as run:
        assert run
        gen.finish(tmp_path, "a", list(range(10)))
    with gen.claim(tmp_path, "a") as run:
        assert not run
    with pytest.raises(ValueError):
        with gen.claim(tmp_path, "b"):
            pass
