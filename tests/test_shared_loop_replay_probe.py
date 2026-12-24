import pytest
import torch


def test_distinguishes_loss_and_group_gradient_changes():
    from experiments.shared_loop.replay_probe import changes
    state = {"loss":1., "grad":{"a":torch.tensor([1.,0.]), "b1":torch.tensor([.75])}}
    shifted = {"loss":1., "grad":{"a":torch.tensor([1.,.125]), "b1":torch.tensor([.75])}}
    result = changes(state, shifted)
    assert result["loss_delta"] == 0 and result["a"]["max_abs"] == .125
    assert result["a"]["changed"] == 1 and result["b1"]["changed"] == 0
    assert not result["equal"]
    assert changes(state, state)["equal"]
    with pytest.raises(ValueError):
        changes(state, {"loss":1., "grad":{}})
