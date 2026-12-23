from types import SimpleNamespace

import pytest
import torch
from torch import nn

from experiments.working_memory.protocol import ARMS, recipe, reference
from experiments.working_memory.features import gather_keys, prefix, token_digest
from looplora.memory.runtime import TrainingHooks
from looplora.training import Encoded


@pytest.mark.parametrize("model,depth", [("inkling", 3), ("ouro", 4)])
@pytest.mark.parametrize("bench,stages", [("trace", 8), ("crg", 10)])
def test_recipes_follow_original_trajectories(model, depth, bench, stages):
    for arm in ARMS:
        cfg = recipe(model, bench, arm)
        cfg.validate()
        assert cfg.auxiliary_depth_weight == 0 and cfg.train_depth == depth and cfg.seed == 11
        assert cfg.eval_split == "test" and cfg.full_task_grid and cfg.eval_backend == "vllm"
        assert cfg.method == ("inflora" if arm == "wm-inflora" else "lora")
        assert cfg.rank == 8 and cfg.learning_rate == (.0005 if arm == "wm-inflora" else .0003)
        data, record = reference(model, bench, cfg.method)
        assert len(data["order"]) == stages
        assert sum(v["updates"] for v in record["training"].values()) == (2220 if bench == "trace" else 3000)
        pilot = recipe(model, bench, arm, dev=True)
        assert pilot.eval_split == "dev" and pilot.run_dir != cfg.run_dir
        assert pilot.stage_limit == 2 and pilot.eval_cap <= 12


def test_features_join_against_exact_tokens():
    sample = Encoded([7, 8, 9, 10], [9, 10])
    assert prefix(sample) == [7, 8]
    ids = [[7, 8], [11, 12, 13], [7, 8]]
    assert token_digest(ids) != token_digest(ids[::-1][:-1])
    keys = torch.randn(2, 3)
    store = {"tokens": token_digest(ids), "keys": keys[[0, 1, 0]]}
    assert torch.equal(gather_keys(ids, store), keys[[0, 1, 0]])
    with pytest.raises(ValueError):
        gather_keys([ids[1], *ids[:2]], store)


class Message(nn.Module):
    def forward(self, blocks, hidden, index):
        return blocks, hidden


def test_inkling_one_state_per_pass_and_preserved_blocks():
    model = SimpleNamespace(message_input=Message())
    hooks = TrainingHooks("inkling", model, 3)
    b = torch.tensor([[[1., 1., 1., 1.]]])
    ctrl = torch.cat([b, b * 0, b * 0], -1).squeeze(1).requires_grad_()
    blocks = torch.randn(1, 1, 2, 4)
    with hooks.bind(ctrl, torch.ones(1, 1, dtype=torch.bool)):
        for x in (b, 2 * b):
            outputs = [model.message_input(blocks, x, i) for i in range(12)]
            assert all(y[0] is blocks and y[1] is outputs[0][1] for y in outputs)
            torch.testing.assert_close(outputs[0][1], 2 * x)
    outputs[-1][1].sum().backward()
    assert ctrl.grad is not None
    hooks.remove()
    assert model.message_input(blocks, b, 0)[1] is b


def test_ouro_norm_never_adjusts_final_readout_and_never_carries_state():
    model = SimpleNamespace(norm=nn.Identity())
    hooks = TrainingHooks("ouro", model, 4)
    valid = torch.tensor([[False, True]])
    h = torch.ones(1, 2, 4)
    ctrl = torch.tensor([[1., 1., 1., 1.] + [0.] * 8])
    for _ in range(2):
        with hooks.bind(ctrl, valid):
            for d in range(4):
                out = model.norm(h)
                assert torch.equal(out[0, 0], h[0, 0])
                assert torch.equal(out[0, 1], h[0, 1] * (2 if d < 3 else 1))
    with pytest.raises(RuntimeError):
        with hooks.bind(ctrl, valid):
            model.norm(h)
    hooks.remove()

