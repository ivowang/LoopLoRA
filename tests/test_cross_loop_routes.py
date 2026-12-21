from importlib import import_module
from types import SimpleNamespace

import torch
import pytest
import numpy as np
import torch.nn.functional as F

r = import_module("experiments.cross-loop-prediction-seed11.routes")


class Gate(torch.nn.Module):
    score_fn = staticmethod(torch.sigmoid)
    routed_scaling_factor = 1.5

    def forward(self, x):
        s = self.score_fn(x)
        ids = s.topk(2).indices
        y = s.gather(1, ids)
        return x, (y / (y.sum(-1, keepdim=True) + 1e-20)) * self.routed_scaling_factor, ids


def test_anchor_ids_preserved_but_weights_follow_new_logits():
    gate = Gate()
    a = torch.tensor([[1.0, 2.0, -3.0]])
    b = torch.tensor([[-2.0, 1.0, 5.0]])
    orig = gate(a)
    assert all(torch.equal(x, y) for x, y in zip(orig, r.fixed(gate, orig, orig[-1])))
    _, weight, ids = r.fixed(gate, gate(b), orig[-1])
    assert torch.equal(ids, orig[-1]) and not torch.equal(weight, orig[1])
    s = torch.sigmoid(b).gather(1, ids)
    torch.testing.assert_close(weight, 1.5 * s / s.sum(-1, keepdim=True))


def test_expert_sets_ignore_order_padding_and_last_target():
    ref = torch.tensor([[1, 2], [2, 3], [5, 6], [6, 7], [8, 9], [10, 11]])
    out = torch.tensor([[2, 1], [7, 3], [5, 9], [7, 6], [8, 1], [11, 4]])
    mask = r.positions(torch.tensor([[1, 1, 1], [1, 1, 0]]))
    assert mask.tolist() == [True, True, False, True, False, False]
    assert r.route_changes(ref, out, mask).tolist() == [1, 3]
    u = torch.zeros((2, 3, 4))
    v = F.pad(torch.ones(2, 3, 1), (3, 0))
    assert r.writes(u, v, mask).tolist() == [3, 12]


def test_gate_order_and_reference_length_are_checked():
    a, b = Gate(), Gate()
    x = torch.tensor([[1.0, 2.0, -3.0]])
    masks = [(0, torch.tensor([True]))]
    with r.routing([a, b], [a, b], masks) as ref:
        a(x)
        b(x)
    with r.routing([a, b], [a, b], masks, ref, "lock"):
        assert torch.equal(a(x.flip(1))[2], ref[0])
        b(x)
    c = torch.zeros((2, 4), dtype=torch.long)
    with r.routing([a, b], [a, b], masks, ref, "live", c):
        a(x.flip(1))
        b(x)
    assert c.tolist() == [[1, 2, 0, 0], [0, 0, 0, 0]]
    with pytest.raises(ValueError):
        with r.routing([a, b], [a, b], masks, ref, "live", c):
            b(x)
    with pytest.raises(ValueError):
        with r.routing([a, b], [a, b], masks, ref, "lock"):
            a(x)
    assert not a._forward_hooks and not b._forward_hooks


def test_only_actual_writes_in_active_rounds_count():
    a = torch.nn.Identity()
    state = SimpleNamespace(step=1)
    masks = [(0, torch.tensor([True, False])), (1, torch.tensor([True, True]))]
    c = torch.zeros((2, 4), dtype=torch.long)
    from contextlib import contextmanager
    from unittest.mock import patch

    @contextmanager
    def inject(*args):
        h = a.register_forward_hook(lambda m, x, y: y + 1)
        try:
            yield
        finally:
            h.remove()

    with (
        patch.object(r.ev.directions, "linears", return_value={"q": a}),
        patch.object(r.ev, "inject", inject),
    ):
        with r.measured_write(state, {}, 0.1, 3, masks, c):
            for _ in range(2):
                for d in (1, 2, 3):
                    state.step = d
                    a(torch.zeros(2, 4))
    assert np.array_equal(c.numpy(), [[0, 0, 8, 8], [0, 0, 16, 16]])
    assert not a._forward_hooks


def test_token_call_counts_are_checked_against_independent_footprints():
    task = np.repeat([0, 1, 2], 4)
    fold = np.tile(np.arange(4), 3)
    n = np.array([3, 4, 5, 6, 2, 3, 4, 5, 9, 8, 7, 6])
    events = np.array([[5, 9], [7, 8], [9, 7], [11, 6]])
    expected = np.stack([events * 48, events * 49152 * 2], axis=-1)
    assert np.array_equal(r.denominators(n, task, fold, 49152, 3), expected)
    with pytest.raises(ValueError):
        r.denominators(n, task, fold, 49152, 4)
