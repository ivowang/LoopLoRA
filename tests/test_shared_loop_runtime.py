import copy
from types import SimpleNamespace

import pytest
import torch
from torch import nn
from torch.nn import functional as F

from looplora.backends import Target
from looplora.shared_loop.runtime import Branch, Hooks, Moments


class Block(nn.Module):
    def __init__(self, h, checkpoint):
        super().__init__()
        self.gradient_checkpointing = checkpoint
        self.q_proj = nn.Linear(h, h, bias=False)
        self.v_proj = nn.Linear(h, h, bias=False)

    def forward(self, x, **kw):
        q = self.q_proj(x)
        v = self.v_proj(x.sin() + 0.3)
        return (q + v.cos()).tanh()


class Mini:
    def __init__(self, checkpoint, ink):
        self.model = nn.Module()
        self.model.model = nn.Module()
        self.core_start, self.core_end = (1, 3) if ink else (0, 2)
        self.model.model.layers = nn.ModuleList([Block(6, checkpoint) for _ in range(3 if ink else 2)])
        self.model.requires_grad_(False)
        self.ink = ink

    def targets(self):
        for i in range(self.core_start, self.core_end):
            for proj in ("q_proj", "v_proj"):
                yield Target(f"core.{i}.{proj}", self.model.model.layers[i], proj)

    def __call__(self, x, depth):
        for step in range(depth):
            kv = {"cache_offset": (2 * step if step else 0)} if self.ink else {"current_ut": step}
            for i in range(self.core_start, self.core_end):
                x = self.model.model.layers[i](x, **kv)
        return x


def direct(model, x, layers, depth, detach=False):
    prev, stream = {}, {name: [] for name in layers}
    for _ in range(depth):
        for i in range(model.core_start, model.core_end):
            block = model.model.model.layers[i]
            outputs = []
            for suffix, t in (("q_proj", x), ("v_proj", x.sin() + 0.3)):
                name = f"core.{i}.{suffix}"
                stream[name].append(t.detach())
                p = layers[name]
                z = t @ p.a.T
                y = F.linear(t, getattr(block, suffix).weight) + z @ p.b0.T
                if name in prev:
                    y = y + prev[name] @ p.b1.T
                prev[name] = z.detach() if detach else z
                outputs.append(y)
            x = (outputs[0] + outputs[1].cos()).tanh()
    return x, stream


@pytest.mark.parametrize("ink,depth", [(False, 4), (True, 3)])
@pytest.mark.parametrize("checkpoint", [False, True])
def test_loop_gradients_and_no_stale_state(ink, depth, checkpoint):
    torch.manual_seed(0)
    model = Mini(checkpoint, ink)
    hooks = Hooks(model, "inkling" if ink else "ouro", depth, "lag", seed=42)
    x = torch.randn(2, 7, 6, requires_grad=True)
    mask = torch.ones(2, 7, dtype=torch.long)
    mask[0, 4:] = 0
    # First call is an exact identity and the second call must start empty.
    y0, _ = direct(model, x, hooks.layers, depth)
    with hooks.bind(mask):
        torch.testing.assert_close(model(x, depth), y0)
    for p in hooks.layers.values():
        nn.init.normal_(p.b0, std=.16)
        nn.init.normal_(p.b1, std=.18)
    y, stream = direct(model, x, hooks.layers, depth)
    params = [x, *hooks.parameters()]
    reference = torch.autograd.grad(y.square().sum(), params)
    wrong = torch.autograd.grad(direct(model, x, hooks.layers, depth, True)[0].square().sum(), params)
    assert any((u-v).abs().max() > 1e-3 for u, v in zip(reference, wrong))
    with hooks.bind(mask):
        actual = model(x, depth)
    torch.testing.assert_close(actual, y)
    gradients = torch.autograd.grad(actual.square().sum(), params)
    for a, b in zip(gradients, reference, strict=True):
        torch.testing.assert_close(a, b, atol=3e-6, rtol=1e-4)
    collector = Moments(depth)
    with torch.no_grad(), hooks.bind(mask, collector):
        model(x, depth)
    stats = collector.finish()
    assert collector.count == 2
    for name, values in stream.items():
        a = torch.stack(values, dim=0).double()
        b = torch.cat([torch.zeros_like(a[:1]), a[:-1]])
        energy = torch.stack([(a*a).mean(-1), (a*b).mean(-1), (b*b).mean(-1)], -1)
        ref = ((energy * mask[None, :, :, None]).sum(2) / mask.sum(1)[None, :, None]).mean((0, 1))
        torch.testing.assert_close(stats[name], ref.float())
    old = hooks.export()
    hooks.restore(old)
    with hooks.bind(mask):
        torch.testing.assert_close(model(x, depth), y)
    hooks.remove()
    assert model.model.model.layers[model.core_start].gradient_checkpointing == checkpoint


def test_branch_lag_and_current_control():
    x = torch.randn(12, 7)
    past = torch.randn(12, 5)
    lag = Branch(7, 9, 5, "lag", 44, "cpu").double()
    now = Branch(7, 9, 5, "now2", 44, "cpu").double()
    for branch in [lag, now]:
        nn.init.normal_(branch.b0)
        nn.init.normal_(branch.b1)
    x, past = x.double(), past.double()
    for b in (lag, now):
        delta, state = b(x, None)
        torch.testing.assert_close(delta, x @ b.a.T @ b.b0.T)
        torch.testing.assert_close(state, x @ b.a.T)
        delta2, _ = b(x, past)
        other = past if b is lag else b.transform(x) @ b.a.T
        torch.testing.assert_close(delta2, delta + other @ b.b1.T)
    torch.testing.assert_close(now.transform(x).square().sum(-1), x.square().sum(-1))
    assert not torch.equal(x, now.transform(x))
    torch.testing.assert_close(now.a, lag.a)


def test_one_count_per_stage_and_failure_on_partial_forward():
    model = Mini(False, False)
    hooks = Hooks(model, "ouro", 4, "lag", seed=11)
    mask = torch.ones(1, 3, dtype=torch.long)
    with pytest.raises(RuntimeError):
        with hooks.bind(mask):
            model(torch.randn(1, 3, 6), 2)
    with torch.no_grad():
        for i in [1, 2]:
            collector = Moments(4)
            with hooks.bind(mask, collector):
                model(torch.randn(1, 3, 6), 4)
            if i == 1:
                first = collector.finish()
            second = collector.finish()
            hooks.commit(second)
            assert hooks.count == i
    for name, values in hooks.moments.items():
        torch.testing.assert_close(values, (first[name] + second[name]) / 2)
    saved = copy.deepcopy(hooks.export())
    saved["layers"].pop(next(iter(hooks.layers)))
    with pytest.raises(ValueError):
        hooks.restore(saved)
    hooks.remove()


def test_degenerate_energy_and_corrupt_factors():
    m = Mini(False, False)
    hooks = Hooks(m, "ouro", 4, "lag", seed=11)
    hooks.commit({k: torch.zeros(3) for k in hooks.layers})
    for bad in [torch.ones(5, 6, dtype=torch.float64), torch.full((5, 6), torch.nan)]:
        saved = hooks.export()
        saved["layers"]["core.0.q_proj"]["a"] = bad
        with pytest.raises(ValueError):
            hooks.restore(saved)
    hooks.remove()


def test_calibration_never_broadcasts_a_wrong_mask():
    m = Mini(False, False)
    hooks = Hooks(m, "ouro", 4, "lag", seed=11)
    for bad in (torch.ones(2, 1), torch.full((2, 4), 2)):
        with pytest.raises(ValueError), torch.no_grad(), hooks.bind(bad, Moments(4)):
            m(torch.randn(2, 4, 6), 4)
    hooks.remove()
