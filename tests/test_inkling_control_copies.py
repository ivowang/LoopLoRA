from importlib import import_module

import pytest
import torch


measure = import_module("experiments.trace-native-ce-seed11.training_efficiency")


def test_control_copy_reuse_stops_for_in_place_writes():
    source = torch.tensor([1, 2])
    copies = measure.ControlCopies()

    def clone(tensor, device):
        return tensor.clone()

    first = copies.copy(source, "other_device", clone)
    assert copies.copy(source, "other_device", clone) is first
    assert copies.bytes_reused == source.numel() * source.element_size()

    first.zero_()
    second = copies.copy(source, "other_device", clone)
    assert second is not first
    assert torch.equal(source, second)

    source.add_(1)
    third = copies.copy(source, "other_device", clone)
    assert third is not second
    assert torch.equal(source, third)


def test_training_probe_measures_magnitude_of_repeat_differences():
    reference = [("q", torch.tensor([1.0, 2.0])), ("v", None)]
    candidate = [("q", torch.tensor([1.0, 3.0])), ("v", None)]

    difference = measure.tensor_difference(reference, candidate)

    assert difference == {"max_abs": 1.0, "relative_l2": pytest.approx(0.2**0.5), "differing_elements": 1}


def test_frozen_prelude_memo_is_scoped_to_one_sample_and_respects_mutations():
    class Layer(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.calls = 0

        def forward(self, hidden):
            self.calls += 1
            return hidden + 1

    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.layers = torch.nn.ModuleList([Layer(), Layer()])

        def forward(self, *, input_ids, attention_mask, use_cache):
            hidden = (input_ids.float() * attention_mask).requires_grad_(True)
            return self.layers[1](self.layers[0](hidden))

    model = Model().eval()
    inputs = torch.ones(1, 2, dtype=torch.long)
    mask = torch.ones_like(inputs)

    with measure.reuse_frozen_prelude(model, 1) as stats:
        first = model(input_ids=inputs, attention_mask=mask, use_cache=False)
        repeated = model(input_ids=inputs, attention_mask=mask, use_cache=False)
        default_cache = model(input_ids=inputs, attention_mask=mask, use_cache=None)
        inputs.add_(1)
        changed = model(input_ids=inputs, attention_mask=mask, use_cache=False)

    assert torch.equal(first, repeated)
    assert first.requires_grad and repeated.requires_grad
    assert torch.equal(first, default_cache)
    assert torch.equal(changed, first + 1)
    assert stats["cached_layer_calls"] == 1
    assert [layer.calls for layer in model.layers] == [3, 4]
    model(input_ids=inputs, attention_mask=mask, use_cache=False)
    assert [layer.calls for layer in model.layers] == [4, 5]
