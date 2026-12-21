from importlib import import_module
import pytest
import torch

v = import_module("experiments.cross-loop-prediction-seed11.inventory")


def test_probes_must_keep_same_unmixed_scale_and_first_write():
    a = torch.randn(8, 11)
    b = torch.randn(7, 8)
    norm = v.op.energy(a.double(), b.double())
    assert v.check_branch({"Q": (a, b, torch.zeros(8, 8), True)}, "all", ["Q"], norm) < 1e-8
    for wrong in [
        (a, b, torch.zeros(8, 8), False),
        (a, b * 2, torch.zeros(8, 8), True),
        (a, b, torch.eye(8), True),
    ]:
        with pytest.raises(ValueError):
            v.check_branch({"Q": wrong}, "all", ["Q"], norm)
    v.check_branch({"Q": (a / 2, b, torch.zeros(8, 8), False)}, "current", ["Q"], norm)
