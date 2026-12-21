from importlib import import_module

import torch

pkg = "experiments.cross-loop-prediction-seed11"
p = import_module(pkg + ".probes")
m = import_module(pkg + ".mechanism")


def test_factorized_gradients_include_lag_and_current_cotangents():
    torch.manual_seed(7)
    z = torch.randn(4, 5, 3, 8, dtype=torch.double)
    r, reverse = torch.randn(2, 8, 8, dtype=torch.double)
    g = torch.randn(4, 5, 3, 12, dtype=torch.double)
    steps = torch.stack([p.taps(item, z[j - 1] if j else None) for j, item in enumerate(z)])
    joint = g.flatten(0, 2).T @ steps.flatten(0, 2)
    for arm in m.PRIMARY:
        v = z[1:] - z[:-1] @ r.T
        if arm == "all":
            v = z
        if arm == "state":
            v = z[1:]
        if arm == "diff":
            v = z[1:] - z[:-1]
        if arm == "current":
            v = z[1:] - (z[1:] @ reverse.T) @ r.T
        b = torch.zeros(12, 8, dtype=z.dtype, requires_grad=True)
        actual = torch.autograd.grad((v @ b.T * g[-len(v) :]).sum(), b)[0]
        torch.testing.assert_close(actual, p.combine(arm, joint, r, reverse))


def test_gradcheck_causal_dependence_on_a_b_previous_and_solve():
    torch.manual_seed(41)
    a = torch.randn(2, 3, dtype=torch.double, requires_grad=True)
    b = torch.randn(4, 2, dtype=torch.double, requires_grad=True)
    states = torch.randn(3, 2, 3, dtype=torch.double, requires_grad=True)
    ref = torch.randn(2, 5, 3, dtype=torch.double)

    def f(a, b, x):
        u, v = ref @ a.T
        r = m.solve(u.T @ u, v.T @ u)
        last = None
        total = torch.zeros(2, 4, dtype=a.dtype)
        for y in x:
            y, last = m.action(y, total, (a, b, r, False), last, 0.7)
            total = y.tanh()
        return total

    assert torch.autograd.gradcheck(f, (a, b, states))
