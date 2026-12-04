import torch
from torch import nn
from torch.nn import functional as F

from looplora.adapters import Basis
from looplora.backends import load_backend
from looplora.sd_lora import SDLoRAAdapter
from looplora.training import AdapterBank, METHODS


def test_shared_zero_amplitude_is_noop_and_receives_both_projections_grads():
    torch.manual_seed(7)
    parts = nn.ModuleList([SDLoRAAdapter(4, 3, Basis("static", 4), device="cpu") for _ in range(2)])
    amplitude = nn.Parameter(torch.zeros(1))
    x = torch.randn(2, 4)
    gradients = []
    for part in parts:
        part.start_task(2, amplitude=amplitude)
        branch = part.branches[0]
        assert branch.c is amplitude
        direction = branch.b @ branch.a
        assert direction.norm() > 0
        gradients.append(F.linear(x, direction / direction.norm()).sum())
        torch.testing.assert_close(part(x, 1), torch.zeros(2, 3), atol=0, rtol=0)

    assert sum(parameter is amplitude for parameter in parts.parameters()) == 1
    sum(part(x, 4).sum() for part in parts).backward()
    torch.testing.assert_close(amplitude.grad[0], sum(gradients))


def test_normalized_direction_matches_dense_reference_and_gradients():
    torch.manual_seed(9)
    part = SDLoRAAdapter(5, 4, Basis("static", 4), device="cpu")
    amplitude = nn.Parameter(torch.zeros(1))
    part.start_task(2, amplitude=amplitude)
    branch = part.branches[0]
    x = torch.randn(3, 5)
    with torch.no_grad():
        amplitude.fill_(-0.7)
    direction = branch.b @ branch.a
    weight = amplitude[0] * direction / direction.norm()
    expected = F.linear(x, weight)
    actual = part(x, 8)
    torch.testing.assert_close(part.dense_update(), weight)
    torch.testing.assert_close(actual, expected)

    params = branch.a, branch.b, amplitude
    actual_grads = torch.autograd.grad(actual.square().sum(), params)
    expected_grads = torch.autograd.grad(expected.square().sum(), params)
    for actual_grad, expected_grad in zip(actual_grads, expected_grads, strict=True):
        torch.testing.assert_close(actual_grad, expected_grad)


def test_finish_fold_and_restore_preserve_direction_and_amplitude():
    torch.manual_seed(13)
    basis = Basis("static", 4)
    part = SDLoRAAdapter(4, 3, basis, device="cpu")
    amplitude = nn.Parameter(torch.zeros(1))
    part.start_task(2, amplitude=amplitude)
    with torch.no_grad():
        amplitude.fill_(1.5)
    x = torch.randn(3, 4)
    expected = part(x, 4).detach()
    part.finish_task()

    branch = part.branches[0]
    assert branch.c is amplitude and amplitude.item() == 1.5
    torch.testing.assert_close((branch.b @ branch.a).norm(), torch.ones(()))
    torch.testing.assert_close(part(x, 4), expected)
    part.set_folded(True)
    torch.testing.assert_close(part(x, 8), expected)
    restored = SDLoRAAdapter(4, 3, basis, device="cpu")
    payload = part.export()
    assert payload.keys() == {"branches", "statistics", "calibrations"}
    assert payload["branches"][0].keys() == {"a", "b", "c"}
    assert payload["statistics"].keys() == {"history", "moment", "constant", "latest", "own_grams", "own_refs"}
    assert all(value.dtype == torch.float64 for value in payload["statistics"].values())
    restored.restore(payload)
    torch.testing.assert_close(restored(x, 4), expected)

    restored.start_task(2, amplitude=nn.Parameter(torch.zeros(1)))
    old = restored.branches[0]
    assert not old.a.requires_grad and not old.b.requires_grad and old.c.requires_grad
    torch.testing.assert_close(restored(x, 4), expected)


def test_checkpoint_restores_the_shared_task_amplitude_across_projections():
    bank = AdapterBank(load_backend("toy", "cpu", torch.float32), METHODS["sd_lora"], 2, 2.)
    bank.start_task(2)
    first = bank.parts()[0].branches[0].c
    with torch.no_grad():
        first.fill_(0.3)
    assert all(part.branches[0].c is first for part in bank.parts())
    assert sum(p is first for p in bank.backend.model.parameters()) == 1
    bank.finish_task()

    restored = AdapterBank(load_backend("toy", "cpu", torch.float32), METHODS["sd_lora"], 2, 2.)
    restored.restore(bank.export())
    for original, replica in zip(bank.parts(), restored.parts(), strict=True):
        torch.testing.assert_close(replica.dense_update(), original.dense_update())
    restored.start_task(2)
    anchor, current = [branch.c for branch in restored.parts()[0].branches]
    assert anchor.requires_grad and current.requires_grad and current.item() == 0
    for part in restored.parts():
        old, new = part.branches
        assert old.c is anchor and new.c is current
        assert not old.a.requires_grad and not old.b.requires_grad
