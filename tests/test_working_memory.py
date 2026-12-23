import pytest
import torch

from looplora.memory.controller import (Budget, Controller, History, LoopMemory, make_keys, prompt_matrix,
                                     write_mask)


def test_key_uses_only_valid_positions_and_does_not_shift_model_rng():
    torch.manual_seed(55)
    u = torch.randn(2, 7, 13)
    rng = torch.random.get_rng_state()
    g = prompt_matrix(13, 4)
    assert torch.equal(torch.random.get_rng_state(), rng)
    mask = torch.tensor([[1, 1, 0, 0, 0, 0, 0], [1] * 7])
    keys = make_keys(u, mask, g)
    u[0, 2:] = 200.
    torch.testing.assert_close(keys, make_keys(u, mask, g))
    torch.testing.assert_close(keys[0], make_keys(u[:1, :2], mask[:1, :2], g)[0])
    torch.testing.assert_close(keys.norm(dim=-1), torch.ones(2))
    assert torch.equal(g, prompt_matrix(13, 4))


def test_causal_zero_start_gradient_and_reset():
    torch.manual_seed(5)
    controller = Controller(7, 4, 'cpu')
    k = torch.randn(2, 4)
    mask = write_mask(torch.tensor([3, 1]), torch.tensor([[1, 1, 1, 1], [1, 1, 0, 0]]))
    assert mask.tolist() == [[False, False, True, True], [True, True, False, False]]
    h = torch.randn(2, 4, 7)
    seq = LoopMemory(controller(k)[:, None, :], mask, 2)
    assert torch.equal(seq.write(h), h)
    y = seq.write(h * 2.)
    seq.check()
    y.sum().backward()
    grad = controller.weight.grad.reshape(3, 7, 4)
    assert grad[:2].norm(dim=(1, 2)).min() > 0 and grad[2].norm() == 0
    with pytest.raises(RuntimeError):
        seq.write(h)


def test_two_writes_equal_closed_form_and_flattened_generation():
    torch.manual_seed(6)
    ctrl = torch.randn(3, 15)
    mask = torch.tensor([[True, True], [False, True], [True, False]])
    h1 = torch.randn(3, 2, 5, requires_grad=True)
    h2 = torch.randn_like(h1)
    seq = LoopMemory(ctrl[:, None, :], mask, 2)
    first = seq.write(h1)
    y = seq.write(h2)
    assert torch.equal(y[~mask], h2[~mask])
    b, a, l = ctrl[:, None, :].chunk(3, dim=-1)
    rho = l.sigmoid()
    z1 = torch.nn.functional.normalize(h1, dim=-1) * 5**.5
    s2 = h2.square().mean(-1, keepdim=True).sqrt()
    expected = h2 + s2 * (b + a * (1 - rho) * (rho * z1 + h2 / s2))
    torch.testing.assert_close(y[mask], expected[mask])
    y.sum().backward()
    assert h1.grad[mask].abs().max() > 0 and h1.grad[~mask].abs().max() == 0
    flat = LoopMemory(ctrl.repeat_interleave(2, 0), mask.flatten(), 2)
    torch.testing.assert_close(first.flatten(0, 1), flat.write(h1.flatten(0, 1)))
    torch.testing.assert_close(y.flatten(0, 1), flat.write(h2.flatten(0, 1)))


def direct(matrix, data):
    return sum(((matrix.double() - old.double()) @ keys.double().T).square().mean() for old, keys in data)


@pytest.mark.parametrize("singular", [False, True])
def test_projection_is_nearest_feasible_and_history_is_exact(singular):
    torch.manual_seed(22)
    matrix = torch.randn(12, 6)
    history = History.zeros(matrix)
    assert Budget(history, .02).project_(matrix) == (0., 0.)
    data = []
    for step in range(8):
        k = torch.nn.functional.normalize(torch.randn(13 + step, 6), dim=1)
        if singular:
            k[:, -2:] = 0
        history.add(matrix, k)
        data.append((matrix.clone(), k))
        history = History(**history.export())
        budget = Budget(history, .02)
        same = matrix.clone()
        assert budget.project_(same)[0] == 0
        assert torch.equal(matrix, same)
        orig = matrix + .5 * torch.randn_like(matrix)
        projected = orig.clone()
        tau, post = budget.project_(projected)
        assert tau > 0
        assert abs(post - .02) < 2e-7
        assert direct(projected, data).sqrt() <= .02000001
        torch.testing.assert_close(direct(projected, data), history.risk(projected), atol=1e-12, rtol=1e-10)
        # Lagrange multiplier of the Euclidean projection before fp32 rounding.
        normal = projected.double() @ history.C - history.S
        torch.testing.assert_close((orig - projected).double(), tau * normal, atol=5e-4, rtol=3e-4)
        if singular:
            torch.testing.assert_close(projected[:, -2:], orig[:, -2:])
        matrix = projected

