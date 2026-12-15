from importlib import import_module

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
