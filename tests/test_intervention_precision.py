"""Regression tests for the optional same-question finite-step precision diagnostic."""

from importlib import import_module
from types import SimpleNamespace

import numpy as np
import pytest
import torch

BASE = "experiments.loop-interventions-seed11."


def test_counterfactual_endpoints_use_the_same_rounded_old_anchor():
    p = import_module(BASE + "precision")
    old = {"p": torch.tensor([[1.0, -1.0]], dtype=torch.bfloat16)}
    end = {"p": torch.tensor([[1.0, -0.5]], dtype=torch.bfloat16)}
    factors = {
        "p": (torch.tensor([[0.002, 0.502]], dtype=torch.float64), torch.ones(1, 1, dtype=torch.float64))
    }
    x, y, z = p.endpoints(old, end, factors)
    assert x["p"].dtype == y["p"].dtype == z["p"].dtype == torch.float32
    assert torch.equal(x["p"], old["p"].float()) and torch.equal(y["p"], end["p"].float())
    torch.testing.assert_close(z["p"], torch.tensor([[1.002, -0.498]]), rtol=0.0, atol=1e-7)
    assert old["p"].dtype == torch.bfloat16
    with pytest.raises(ValueError):
        p.endpoints(old, end, {})


def test_reconstructed_fold_is_compared_to_both_sources_by_projection():
    p = import_module(BASE + "precision")
    assert p.distance_check([1.0, 2.0], [1.0, 2.0], [1.0, 2.0]) == 0.0
    assert p.distance_check([1.0, 2.0], [1.0, 2.0], [1.0, 2.002]) == pytest.approx(0.001)
    for different in ([2.0, 1.0], [1.0], [1.0, np.nan]):
        with pytest.raises(ValueError):
            p.distance_check([1.0, 2.0], different, [1.0, 2.0])


def test_every_call_once_and_native_old_question_order():
    p = import_module(BASE + "precision")
    assert p.masks(3) == {"all": (1, 1, 1), "t1": (1, 0, 0), "t2": (0, 1, 0), "t3": (0, 0, 1)}
    a = [["id-A"], ["id-B"], ["id-C"], ["id-D"], ["id-E"]]
    assert p.select(a) == a[: p.COUNT]
    with pytest.raises(ValueError):
        p.select(a[: p.COUNT - 1])
