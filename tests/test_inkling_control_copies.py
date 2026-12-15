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
