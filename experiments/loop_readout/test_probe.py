import numpy as np
import pytest
import torch
from .probe import trace, score_batch, validate_result, approval, flattened
from .design import spec, offsets


class Norm:
    @staticmethod
    def apply(value, n):
        return value + n


class Toy:
    def __init__(self):
        self.device = "cpu"
        self.head = torch.eye(11, dtype=torch.bfloat16)
        self.norm = torch.arange(11, dtype=torch.bfloat16)

    def hidden(self, ids, sizes, depth):
        x = ids[:, None].to(torch.bfloat16) + torch.zeros((1, 11), dtype=torch.bfloat16)
        for _ in range(depth):
            x = Norm.apply(x, self.norm.clone() * 0)
            x = Norm.apply(x, self.norm)
        return x


def test_trace():
    p = Toy()
    ids = torch.tensor([10, 2, 3, 4])
    positions = torch.tensor([1, 3])
    original = Norm.apply
    outputs = trace(p, Norm, ids, [2, 2], positions)
    assert all(
        torch.equal(out, p.hidden(ids, [2, 2], d)[positions])
        for d, out in enumerate(outputs, 1)
    )
    assert original is Norm.apply

    class Fault(Toy):
        def hidden(self, *args):
            raise ValueError("fault")

    with pytest.raises(ValueError):
        trace(Fault(), Norm, ids, [2, 2], positions)
    assert original is Norm.apply


def test_score_batch():
    r = score_batch(Toy(), Norm, [[10, 2], [3, 4]], list(range(10)), True)
    assert r.shape == (4, 2, 10) and np.array_equal(r[:, 1, 1], np.array([5, 6, 7, 8]))
    assert r[3, 0, 7] == 30
    assert r[0, 1, 0] == 4
    dat = offsets([[4, 3, 2], [7, 8], [1]])
    assert [x.tolist() for x in flattened(*dat, [2, 0])] == [[1], [4, 3, 2]]


def test_result_validation(monkeypatch):
    z = np.zeros(spec("shift"), np.float32)
    z[..., 0] = 1
    validate_result("shift", z)
    for bad in [z[0], z[..., :9], z.astype(np.int32), z * float("nan")]:
        with pytest.raises(ValueError):
            validate_result("shift", bad)
    for g in ["", "0,1", "-1", "4"]:
        monkeypatch.setenv("CUDA_VISIBLE_DEVICES", g)
        with pytest.raises(ValueError):
            approval()
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "2")
    assert approval() == "2"
