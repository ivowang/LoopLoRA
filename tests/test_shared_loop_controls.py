import pytest
import torch

from experiments.shared_loop.controls import merged, replay_groups
from looplora.adapters import Basis
from looplora.training import METHODS
from looplora.vllm_backend import projection_state


@pytest.mark.parametrize("method", ["sd_lora", "shared_fisher_lora"])
def test_expected_fold_is_physical(method):
    weight = torch.randn(9, 8, dtype=torch.bfloat16)
    branches = []
    for _ in range(3):
        branch = {"a": torch.randn(2, 8), "b": torch.randn(9, 2)}
        if method == "sd_lora":
            branch["c"] = torch.randn(1)
        branches.append(branch)
    state = {"all": {"branches":branches, "history":[], "statistics":{}}}
    result = merged(weight, state, method)
    actual, _ = projection_state(weight, state, METHODS[method], Basis("static", 4), 4)
    assert torch.equal(result, actual)
    with pytest.raises(ValueError):
        merged(weight, state, "bad-host")


def test_controls_cover_each_stage_once():
    jobs = list(replay_groups())
    assert len(jobs) == 18
    for bench, size in [("trace", 8), ("crg", 10)]:
        for key in ("sd-lora", "final-fisher", "ours-rank8"):
            assert sorted(i for b, k, stages in jobs if (b, k) == (bench, key)
                          for i in stages) == list(range(1, size+1))
