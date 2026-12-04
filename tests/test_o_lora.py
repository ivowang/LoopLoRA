import torch
from torch import nn
from torch.nn import functional as F

from looplora.adapters import AdaptedLinear, Basis
from looplora.o_lora import OLoRAAdapter


def make_adapter():
    return OLoRAAdapter(5, 3, Basis("static", 4), device="cpu")


def test_new_branch_starts_at_zero_and_updates_only_its_low_rank_factors():
    torch.manual_seed(7)
    adapter = make_adapter().eval()
    adapter.start_task(2)
    branch = adapter.branches[0]
    x = torch.randn(2, 5)

    assert branch.a.norm() > 0
    assert torch.count_nonzero(branch.b) == 0
    assert adapter.orthogonality_penalty().item() == 0
    torch.testing.assert_close(adapter(x, 1), torch.zeros(2, 3), rtol=0, atol=0)
    adapter(x, 4).sum().backward()
    assert set(name for name, value in adapter.named_parameters() if value.requires_grad) == {
        "branches.0.a", "branches.0.b",
    }
    assert torch.count_nonzero(branch.a.grad) == 0
    assert torch.count_nonzero(branch.b.grad) > 0


def test_penalty_is_the_sum_of_absolute_old_new_input_factor_products():
    torch.manual_seed(8)
    adapter = make_adapter()
    for _ in range(2):
        adapter.start_task(2)
        adapter.finish_task()
    adapter.start_task(2)
    *history, active = adapter.branches
    reference = sum((branch.a @ active.a.T).abs().sum() for branch in history)
    actual = adapter.orthogonality_penalty()
    torch.testing.assert_close(actual, reference)

    expected_gradient, = torch.autograd.grad(reference, active.a)
    actual.backward()
    torch.testing.assert_close(active.a.grad, expected_gradient)
    assert active.b.grad is None
    assert all(parameter.grad is None and not parameter.requires_grad
               for branch in history for parameter in branch.parameters())


def test_history_and_active_branch_share_one_dropout_mask_and_release_scaling():
    torch.manual_seed(9)
    adapter = make_adapter().train()
    for _ in range(2):
        adapter.start_task(2)
        with torch.no_grad():
            adapter.branches[-1].b.normal_()
        adapter.finish_task()
    adapter.start_task(2)
    with torch.no_grad():
        adapter.branches[-1].b.normal_()
    first, second, active = adapter.branches
    inputs = torch.randn(2, 3, 5)

    torch.manual_seed(11)
    masked = F.dropout(inputs, p=0.1)
    historical_a = torch.cat((first.a, second.a), dim=0)
    historical_b = torch.cat((first.b, second.b), dim=1)
    history = 16 * F.linear(F.linear(masked, historical_a), historical_b)
    current = 16 * F.linear(F.linear(masked, active.a), active.b)

    torch.manual_seed(11)
    torch.testing.assert_close(adapter(inputs, 4), history + current, rtol=0, atol=0)


def test_frozen_factors_restore_and_fold_the_same_static_update_at_every_depth():
    torch.manual_seed(12)
    basis = Basis("static", 4)
    base = nn.Linear(5, 3)
    layer = AdaptedLinear(base, basis, lambda: 4, part_type=OLoRAAdapter).eval()
    adapter = layer.parts["all"]
    for _ in range(2):
        layer.start_task(2)
        with torch.no_grad():
            branch = adapter.branches[-1]
            branch.b.normal_()
            learned = {name: value.clone() for name, value in branch.named_parameters()}
        layer.finish_task()
        for name, value in branch.named_parameters():
            torch.testing.assert_close(value, learned[name], rtol=0, atol=0)
            assert not value.requires_grad

    payload = adapter.export()
    restored = make_adapter().eval()
    rng_before_restore = torch.get_rng_state()
    restored.restore(payload)
    assert torch.equal(torch.get_rng_state(), rng_before_restore)
    assert all(not parameter.requires_grad for parameter in restored.parameters())
    expected_update = sum(16 * (branch.b @ branch.a) for branch in adapter.branches)
    torch.testing.assert_close(restored.dense_update(), expected_update)
    inputs = torch.randn(2, 5)
    for step in (1, 2, 4, 8):
        torch.testing.assert_close(restored(inputs, step), F.linear(inputs, expected_update))
    layer.set_folded(True)
    expected = F.linear(inputs, base.weight + expected_update, base.bias)
    torch.testing.assert_close(layer(inputs), expected)
    layer.set_folded(False)
    torch.testing.assert_close(layer(inputs), expected)

    restored.start_task(2)
    torch.testing.assert_close(restored(inputs, 4), F.linear(inputs, expected_update))
    with torch.no_grad():
        restored.branches[0].a.zero_()
    torch.testing.assert_close(payload["branches"][0]["a"], adapter.branches[0].a)
