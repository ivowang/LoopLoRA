import pytest
import torch
from torch import nn
from torch.nn import functional as F

from looplora.backends import load_backend
from looplora.inflora import Subspace, activation_covariances, energy_threshold, input_basis, update_subspace
from looplora.inflora_layer import InfLoRALinear
from looplora.training import Encoded, pack_examples


@pytest.mark.parametrize("mode", ["remove", "retain"])
def test_inflora_input_basis_matches_projected_activation_svd(mode):
    axes = torch.eye(3, dtype=torch.float64)
    activations = torch.tensor([[10., 0.], [1., 0.], [0., 2.]], dtype=axes.dtype)
    indices = slice(0, 1) if mode == "remove" else slice(1, 3)
    memory = Subspace(axes[:, indices], mode)
    covariance = activations @ activations.T

    basis = input_basis(covariance, memory, rank=1)
    torch.testing.assert_close(basis.T @ basis, axes[:, 2:] @ axes[:, 2:].T)
    torch.testing.assert_close(basis @ basis.T, axes[:1, :1])


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_inflora_input_basis_caps_rank_to_supported_directions(dtype):
    direction = torch.tensor([0.6, 0.8, 0.], dtype=dtype)
    covariance = torch.outer(direction, direction)
    basis = input_basis(covariance, None, rank=3)

    assert basis.shape == (1, 3)
    torch.testing.assert_close(basis.T @ basis, covariance)
    assert input_basis(covariance, Subspace(direction[:, None], "remove"), rank=3).shape == (0, 3)
    exhausted = Subspace(direction.new_empty(3, 0), "retain")
    assert input_basis(covariance, exhausted, rank=3).shape == (0, 3)


def test_dualgpm_uses_trace_energy_and_stores_actual_complement():
    covariance = torch.diag(torch.tensor([8., 4., 2., 1.]))
    memory = update_subspace(covariance, None, threshold=0.9)

    assert memory.mode == "retain"
    torch.testing.assert_close(memory.vectors @ memory.vectors.T, torch.diag(torch.tensor([0., 0., 0., 1.])))


def test_dualgpm_preserves_weak_activation_modes_at_ouro_width():
    spectrum = torch.full((2048,), 1e-5)
    spectrum[0] = 1.
    covariance = torch.diag(spectrum)
    threshold = energy_threshold(8, 8)
    memory = update_subspace(covariance, None, threshold)

    assert memory.mode == "retain"
    assert memory.vectors.shape == (2048, 637)
    residual = spectrum.double() @ memory.vectors.double().square().sum(dim=1)
    assert float(residual / spectrum.double().sum()) <= 1 - threshold
    basis = input_basis(covariance, memory, rank=8)
    assert basis.shape == (8, 2048)
    assert basis.dtype == covariance.dtype
    torch.testing.assert_close(basis @ basis.T, torch.eye(8))


@pytest.mark.parametrize("mode", ["remove", "retain"])
def test_dualgpm_counts_energy_already_protected(mode):
    axes = torch.eye(4)
    covariance = torch.diag(torch.tensor([4., 3., 2., 1.]))
    vectors = axes[:, :2] if mode == "remove" else axes[:, 2:]

    memory = update_subspace(covariance, Subspace(vectors, mode), threshold=0.9)

    assert memory.mode == "retain"
    assert memory.vectors.shape == (4, 1)
    torch.testing.assert_close(memory.vectors @ memory.vectors.T, axes[:, 3:] @ axes[:, 3:].T)


def test_dualgpm_does_not_protect_zero_energy_directions():
    axes = torch.eye(4)
    prior = Subspace(axes[:, 2:], "retain")
    zero = update_subspace(torch.zeros(4, 4), prior, threshold=0.95)
    torch.testing.assert_close(zero.vectors @ zero.vectors.T, prior.vectors @ prior.vectors.T)

    covariance = torch.outer(axes[:, 2], axes[:, 2])
    updated = update_subspace(covariance, prior, threshold=0.95)
    assert updated.mode == "retain"
    torch.testing.assert_close(updated.vectors @ updated.vectors.T, axes[:, 3:] @ axes[:, 3:].T)


def test_inflora_threshold_uses_one_based_stage_with_release_schedule():
    assert energy_threshold(1, 8) == pytest.approx(0.95)
    assert energy_threshold(2, 8) == pytest.approx(0.95625)
    assert energy_threshold(8, 8) == pytest.approx(0.99375)
    with pytest.raises(ValueError, match="stage"):
        energy_threshold(0, 8)


def test_inflora_trains_only_output_factor_and_restores_committed_updates():
    base = nn.Linear(3, 2)
    layer = InfLoRALinear(base)
    inputs = torch.tensor([[1., -2., 0.3], [0.2, -1.5, 2.]])
    directions = torch.eye(base.in_features)[:2]
    initial = base(inputs)
    base_weight = base.weight.detach().clone()

    layer.start_task(directions)
    assert layer.active_rank == 2
    torch.testing.assert_close(layer(inputs), initial, atol=0, rtol=0)
    trainable = [parameter for parameter in layer.parameters() if parameter.requires_grad]
    assert len(trainable) == 1 and trainable[0].shape == (2, 2)
    optimizer = torch.optim.SGD(trainable, lr=0.1)
    layer(inputs).square().sum().backward()
    optimizer.step()

    expected = F.linear(inputs, base_weight + trainable[0].detach() @ directions, base.bias)
    torch.testing.assert_close(layer(inputs), expected)
    layer.finish_task()
    layer.subspace = Subspace(torch.eye(base.in_features)[:, :1], "remove")
    layer.set_folded(True)
    assert layer.active_rank == 0
    torch.testing.assert_close(layer(inputs), expected, atol=0, rtol=0)
    torch.testing.assert_close(layer.base.weight, base_weight, atol=0, rtol=0)

    restored = InfLoRALinear(nn.Linear(3, 2))
    restored.base.load_state_dict(base.state_dict())
    state = layer.export()
    restored.restore(state)
    restored.restore(state)
    assert restored.subspace.mode == "remove"
    torch.testing.assert_close(restored.subspace.vectors, layer.subspace.vectors)
    torch.testing.assert_close(restored(inputs), expected, atol=0, rtol=0)
    restored.start_task(torch.eye(3)[-1:])
    torch.testing.assert_close(restored(inputs), expected, atol=0, rtol=0)


def test_inflora_merges_bfloat16_from_immutable_base_and_fp32_updates():
    base = nn.Linear(2, 2, bias=False, dtype=torch.bfloat16)
    with torch.no_grad():
        base.weight.fill_(1.)
    layer = InfLoRALinear(base)
    for _ in range(2):
        layer.start_task(torch.tensor([[1., 0.]]))
        with torch.no_grad():
            trainable, = (parameter for parameter in layer.parameters() if parameter.requires_grad)
            trainable.fill_(0.0022)
        layer.finish_task()

    expected = torch.tensor([[1.0044, 1.], [1.0044, 1.]], dtype=base.weight.dtype)
    layer.restore(layer.export())
    torch.testing.assert_close(layer.merged_weight, expected, atol=0, rtol=0)
    torch.testing.assert_close(layer.base.weight, torch.ones_like(layer.base.weight), atol=0, rtol=0)


def test_inflora_collects_masked_projection_inputs_over_every_loop():
    backend = load_backend("toy", "cpu", torch.float32)
    layers = {}
    for target in backend.targets():
        layer = InfLoRALinear(getattr(target.parent, target.attribute))
        setattr(target.parent, target.attribute, layer)
        layers[target.name] = layer
    batch = pack_examples([Encoded([8, 9, 10], [10]), Encoded([11, 12], [12])],
                          backend.tokenizer.pad_token_id, "cpu")
    seen = {name: [] for name in layers}

    def save_inputs(name):
        def hook(_layer, args):
            seen[name].append(args[0].detach().clone())
        return hook

    handles = [layer.register_forward_pre_hook(save_inputs(name)) for name, layer in layers.items()]
    with torch.no_grad():
        backend.hidden(batch.ids, batch.attention, 4)
    for handle in handles:
        handle.remove()

    backend.model.train()
    covariance, count = activation_covariances(backend, layers, iter([batch]), depth=4)

    assert count == 4 * (3 + 2)
    assert backend.model.training
    for name, inputs in seen.items():
        assert len(inputs) == 4
        active = torch.cat([values[batch.attention.bool()] for values in inputs]).double()
        torch.testing.assert_close(covariance[name], active.T @ active)
    for name in layers:
        if name.endswith(".q_proj"):
            torch.testing.assert_close(covariance[name], covariance[name.replace(".q_proj", ".v_proj")])
