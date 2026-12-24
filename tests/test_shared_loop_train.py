from copy import deepcopy
from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from experiments.shared_loop.protocol import recipe
from experiments.shared_loop.train import Learner
from looplora.backends import Backend, Target
from looplora.training import Encoded


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.gradient_checkpointing = True
        self.q_proj = nn.Linear(24, 24, bias=False)
        self.v_proj = nn.Linear(24, 24, bias=False)

    def forward(self, x, current_ut):
        return x + .2 * (self.q_proj(x) + self.v_proj(x.cos())).tanh()


class Tiny(Backend):
    def __init__(self):
        torch.manual_seed(100)
        m = nn.Module()
        m.embed = nn.Embedding(56, 24)
        m.model = nn.Module()
        m.model.layers = nn.ModuleList([Block()])
        m.lm_head = nn.Linear(24, 56, bias=False)
        super().__init__(m, SimpleNamespace(pad_token_id=0))

    def targets(self):
        for name in ["q_proj", "v_proj"]:
            yield Target("core.0." + name, self.model.model.layers[0], name)

    def hidden(self, input_ids, attention_mask, depth):
        x = self.model.embed(input_ids)
        for i in range(depth):
            self.step = i + 1
            x = self.model.model.layers[0](x, current_ut=i)
        return x


def data(n):
    return [Encoded([i + n, 16, 7, 6+i, 4 + n] + [4 + n]*(i % 3), [4+n]*(1+i%3)) for i in range(7)]


@pytest.mark.parametrize("arm", ("lag", "lag-lora", "lag-sd-lora", "lag-inflora", "now2", "single",
                                 "protect-sd-lora", "native-lora", "lag-block", "lag-free"))
def test_resume_and_budget(arm):
    cfg = replace(recipe("ouro", "crg", arm, dev=True), device="cpu", effective_batch=4, micro_batch=2)
    m = Learner(Tiny(), cfg, arm)
    first = m.stage(data(0), data(0), 1, 10)
    assert first["updates"] == 2 and first["count"] == 1
    saved = deepcopy(m.export())
    second = m.stage(data(1), data(1), 2, 10)
    assert second["count"] == 2 and second["train_examples"] == 7
    if "free" not in arm and not arm.startswith("native"):
        assert second["history"]["penalty"] > 0
        assert second["gradient_probes"][0]["history_norm"] < 1.e-7
        assert second["gradient_probes"][1]["history_norm"] > 0
    if arm.endswith("sd-lora"):
        assert second["amplitudes"][0] != first["amplitudes"][0]
    if arm.endswith("inflora"):
        assert second["inflora"]["initialize_tokens"] == 4*sum(len(x.ids) for x in data(1))
    b = Learner(Tiny(), cfg, arm)
    b.restore(saved)
    repeated = b.stage(data(1), data(1), 2, 10)
    assert repeated["loss"] == second["loss"]
    from torch.utils._pytree import tree_flatten
    left, shape = tree_flatten(m.export())
    right, other = tree_flatten(b.export())
    assert shape == other
    for u, v in zip(left, right, strict=True):
        assert torch.equal(u, v) if torch.is_tensor(u) else u == v
    wrong_stage = Learner(Tiny(), cfg, arm)
    with pytest.raises(ValueError):
        wrong_stage.stage(data(1), data(1), 2, 10)



def test_fit_keeps_a_clean_backbone_and_checks_recompute_with_nonzero_factors():
    from experiments.shared_loop.fit import fit_one
    cfg = replace(recipe("ouro", "trace", "lag", dev=True), device="cpu")
    backend = Tiny()
    before = deepcopy(backend.model.state_dict())
    for arm in ("native-lora", "lag"):
        info = fit_one(backend, cfg, arm, data(0)[:2], steps=4, compare=True)
        assert info["replay"]["relative_gradient_error"] < 1e-5
        assert len(info["losses"]) == 5 and info["first_step_norm"] > 0
        torch.testing.assert_close(before, backend.model.state_dict(), rtol=0., atol=0.)
        assert not any(p.requires_grad for p in backend.model.parameters())


@pytest.mark.parametrize("arm", ["lag", "lag-lora", "lag-inflora", "lag-sd-lora"])
def test_two_real_boundaries_and_independent_replay(arm):
    from experiments.shared_loop.train import replay_boundary
    cfg = replace(recipe("ouro", "trace", arm, dev=True), device="cpu", effective_batch=4, micro_batch=2)
    learner = Learner(Tiny(), cfg, arm)
    learner.stage(data(0), data(0), 1, 8)
    for stage in (2, 3):
        previous = deepcopy(learner.export())
        samples = data(stage-1)
        stats = learner.stage(samples, samples, stage, 8)
        learner, verified = replay_boundary(learner, arm, previous, samples, samples, stage, 8, stats)
        assert verified["bitwise"] and verified["tensors"] > 0
