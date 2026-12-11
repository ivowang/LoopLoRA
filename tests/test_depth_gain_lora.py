import pytest
import torch
from torch.nn import functional as F

from looplora.backends import load_backend
from looplora.run import Config
from looplora.training import AdapterBank, METHODS
from looplora.vllm_backend import copy_loop_factors, loop_correction_rank, projection_state


def make_bank(method):
    torch.manual_seed(17)
    backend = load_backend("toy", "cpu", torch.float32)
    return AdapterBank(backend, METHODS[method], train_depth=4, half_life=2)


def test_terminal_loss_trains_one_shared_table_and_commits_it_for_all_projections():
    bank = make_bank("depth_gain_lora")
    ids = torch.tensor([[1, 3, 4, 5]])
    mask = torch.ones_like(ids)
    before = bank.backend.hidden(ids, mask, depth=4)

    bank.start_task(2)
    parts = bank.parts()
    logits = parts[0].depth_logits
    assert logits.shape == (4,)
    assert all(part.depth_logits is logits for part in parts)
    assert sum(parameter.numel() for parameter in bank.backend.model.parameters() if parameter.requires_grad) == (
        4 + sum(part.branches[-1].a.numel() + part.branches[-1].b.numel() for part in parts)
    )
    torch.testing.assert_close(bank.backend.hidden(ids, mask, depth=4), before, rtol=0., atol=0.)

    with torch.no_grad():
        for part in parts:
            part.branches[-1].b.normal_(std=.1)
        logits.copy_(torch.tensor([-1., -.5, .5, 1.]))
    hidden = bank.backend.hidden(ids, mask, depth=4)
    loss = F.cross_entropy(bank.backend.project(hidden[0, :-1]), ids[0, 1:])
    gradient, = torch.autograd.grad(loss, logits)
    assert torch.isfinite(gradient).all() and gradient.abs().sum() > 1e-6

    bank.finish_task()
    state = bank.export()
    expected = 4 * logits.detach().softmax(dim=0)
    for part in parts:
        torch.testing.assert_close(part.branches[0].gains, expected)
        assert part.depth_logits is None
        assert all(not parameter.requires_grad for parameter in part.branches[0].parameters())

    restored = make_bank("depth_gain_lora")
    restored.restore(state)
    restored.start_task(2)
    torch.testing.assert_close(restored.backend.hidden(ids, mask, depth=4), hidden)
    for part in restored.parts():
        assert not part.branches[0].a.requires_grad and not part.branches[0].b.requires_grad
        torch.testing.assert_close(part.branches[0].gains, expected)


@pytest.mark.parametrize("name", ("depth_gain_lora", "shared_incremental_lora"))
def test_packed_inference_replays_the_sum_of_frozen_branches(name):
    bank = make_bank(name)
    layer = next(iter(bank.layers.values()))
    part = layer.parts["all"]
    for task in range(2):
        bank.start_task(2)
        with torch.no_grad():
            part.branches[-1].b.normal_()
            if part.depth_logits is not None:
                part.depth_logits.copy_(torch.tensor([-.6, -.4, .7, .9]).roll(task))
        bank.finish_task()

    base = layer.base.weight
    config = Config("data.json", "run", "order1", method=name, rank=2, depths=(4,))
    capacity = loop_correction_rank(config, tasks=8)
    assert capacity == 16
    shared, corrections = projection_state(base, {"all": part.export()}, METHODS[name], bank.basis, depth=4)
    down = torch.zeros(4, capacity, base.shape[1])
    up = torch.zeros(4, base.shape[0], capacity)
    copy_loop_factors(down, up, corrections)
    x = torch.randn(3, base.shape[1])
    for index in range(4):
        delta = sum(branch.gains[index] * (branch.b @ branch.a) for branch in part.branches)
        expected = F.linear(x, base + delta)
        actual = F.linear(x, shared) + F.linear(F.linear(x, down[index]), up[index])
        torch.testing.assert_close(actual, expected)
        torch.testing.assert_close(layer.base(x) + part(x, index + 1), actual)
    if name == "shared_incremental_lora":
        torch.testing.assert_close(up[0], up[-1], rtol=0., atol=0.)
    else:
        assert not torch.equal(up[0], up[-1])
    with pytest.raises(ValueError, match="loop"):
        part(x, 5)
