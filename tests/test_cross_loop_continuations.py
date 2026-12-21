from importlib import import_module
from types import SimpleNamespace

import pytest
import torch

pkg = "experiments.cross-loop-prediction-seed11."
audit = import_module(pkg + "continuations")
cache = import_module(pkg + "cache")


def test_reference_uses_same_prefix_and_frozen_autoregressive_continuation():
    raw = {"sequences": [[2, 3, 7, 6], [4, 7]], "n": [2, 1]}
    seen = []

    def step(xs):
        seen.append(tuple(xs))
        return xs[-1] + 1

    assert audit.fixed(raw, step) == [[2, 3, 4, 5, 6, 7], [4, 5, 6, 7, 8]]
    assert seen[:3] == [(2, 3), (2, 3, 4), (2, 3, 4, 5)]


def test_live_hooks_reject_wrong_projection_and_enforce_coverage():
    torch.manual_seed(17)
    branch = cache.Branch(12, 3, 3, "cpu", False)
    probe = {"x": (torch.randn(8, 12), torch.randn(3, 8), torch.randn(8, 8), False)}
    worker = SimpleNamespace(probes={"x": branch})
    cache.replace(worker, probe, 0.25)

    def call(broken=False):
        audit.start(worker, probe, 0.25)
        if broken:
            branch.r.neg_()
        for n in [7, 2]:
            for i in range(3):
                branch(i, torch.randn(n, 12).bfloat16(), torch.randn(n, 3).bfloat16())
        return audit.stop(worker, 9)

    assert call()["calls"] == 6
    with pytest.raises(ValueError):
        call(True)
    assert not branch._forward_hooks
    audit.start(worker, probe, 0.25)
    with pytest.raises(ValueError):
        audit.stop(worker, 7)
    assert not branch._forward_hooks
