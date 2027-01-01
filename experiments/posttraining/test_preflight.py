import torch
import pytest

from .preflight import metrics


def test_ratio_uses_current_over_behavior():
    current = torch.tensor([-1.0])
    old = current - torch.log(torch.tensor(1.22))
    assert metrics(current=current, behavior=old)["clipped"] == 1.0


def test_nonfinite():
    with pytest.raises(FloatingPointError):
        metrics(torch.tensor([float("nan")]), torch.tensor([1.0]))
