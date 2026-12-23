import numpy as np
import pytest
import torch

from looplora.memory.vllm import RequestMemory


def test_mixed_prefill_reorder_decode_duplicates_and_padding():
    router = RequestMemory(3)
    router.configure([[1, 2, 3], [4, 5], [1, 2, 3]], torch.tensor([[1., 0., 0.], [2., 0., 0.], [1., 0., 0.]]))
    router.register("x", [1, 2, 3])
    router.register("y", [4, 5])
    router.register("z", [1, 2, 3])
    for ids, offsets, positions, delta in (
        (["x", "y"], [0, 2, 4], [0, 1, 0, 1, 0], [0., 0., 0., 2., 0.]),
        (["y", "z", "x"], [0, 1, 4, 6, 6], [2, 0, 1, 2, 2, 3], [2., 0., 0., 1., 1., 1.]),
        (["z"], [0, 1], [3], [1.]),
    ):
        router.prepare(ids, np.array(offsets))
        router.begin(torch.tensor(positions))
        for _ in range(2):
            h = torch.ones(len(positions), 1)
            torch.testing.assert_close(router.memory.write(h).flatten(), 1. + torch.tensor(delta))
        router.finish()
    stats = router.validate()
    assert stats["forwards"] == 3 and stats["requests"] == 3 and stats["active_tokens"] == 6


def test_router_rejects_wrong_prompt_unwritten_memory_and_inconsistent_duplicates():
    router = RequestMemory(4)
    with pytest.raises(ValueError):
        router.configure([[1], [1]], torch.tensor([[1., 0., 0.], [2., 0., 0.]]))
    router.configure([[1]], torch.tensor([[1., 0., 0.]]))
    with pytest.raises(ValueError):
        router.register("foo", [1, 2])
    router.register("bar", [1])
    with pytest.raises(RuntimeError):
        router.prepare(["missing"], np.array([0, 1]))
    router.prepare(["bar"], np.array([0, 1]))
    router.begin(torch.tensor([0]))
    with pytest.raises(RuntimeError):
        router.finish()



def test_duplicate_prompts_need_independent_active_boundaries():
    router = RequestMemory(2)
    router.configure([[1, 2], [1, 2]], torch.zeros(2, 3))
    router.register("one", [1, 2])
    router.register("two", [1, 2])
    router.prepare(["one", "two"], np.array([0, 2, 3]))
    router.begin(torch.tensor([1, 2, 0]))
    router.memory.write(torch.ones(3, 1))
    router.finish()
    with pytest.raises(RuntimeError):
        router.validate()
