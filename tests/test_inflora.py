import pytest
import torch

from looplora.inflora import Subspace, energy_threshold, input_basis, update_subspace


@pytest.mark.parametrize("mode", ["remove", "retain"])
def test_input_basis_uses_both_sides_of_the_activation_projection(mode):
    axes = torch.eye(3)
    activations = torch.tensor([[10.0, 0.0], [1.0, 0.0], [0.0, 2.0]])
    covariance = activations @ activations.T
    vectors = axes[:, :1] if mode == "remove" else axes[:, 1:]

    basis = input_basis(covariance, Subspace(vectors, mode), rank=1)

    torch.testing.assert_close(basis.T @ basis, axes[:, 2:] @ axes[:, 2:].T)


def test_input_basis_caps_rank_and_omits_the_exhausted_span():
    direction = torch.tensor([0.6, 0.8, 0.0], dtype=torch.float64)
    covariance = torch.outer(direction, direction)

    basis = input_basis(covariance, None, rank=3)

    assert basis.shape == (1, 3)
    torch.testing.assert_close(basis @ basis.T, torch.eye(1, dtype=covariance.dtype))
    assert input_basis(covariance, Subspace(direction[:, None], "remove"), rank=3).shape == (0, 3)
    assert input_basis(covariance, Subspace(direction.new_empty(3, 0), "retain"), rank=3).shape == (0, 3)


def test_initial_memory_stores_the_actual_complement_when_it_is_smaller():
    covariance = torch.diag(torch.tensor([8.0, 4.0, 2.0, 1.0]))

    memory = update_subspace(covariance, None, threshold=0.9)

    assert memory.mode == "retain"
    torch.testing.assert_close(memory.vectors @ memory.vectors.T, torch.diag(torch.tensor([0.0, 0.0, 0.0, 1.0])))
    assert memory.vectors.untyped_storage().nbytes() == memory.vectors.numel() * memory.vectors.element_size()


@pytest.mark.parametrize("mode", ["remove", "retain"])
def test_update_keeps_the_old_span_and_counts_energy_already_protected(mode):
    axes = torch.eye(4)
    covariance = torch.diag(torch.tensor([4.0, 3.0, 2.0, 1.0]))
    vectors = axes[:, :2] if mode == "remove" else axes[:, 2:]

    memory = update_subspace(covariance, Subspace(vectors, mode), threshold=0.9)

    assert memory.mode == "retain"
    assert memory.vectors.shape == (4, 1)
    torch.testing.assert_close(memory.vectors @ memory.vectors.T, axes[:, 3:] @ axes[:, 3:].T)


def test_update_preserves_unseen_directions_in_retain_memory():
    axes = torch.eye(4)
    covariance = torch.outer(axes[:, 2], axes[:, 2])
    memory = Subspace(axes[:, 2:], "retain")

    updated = update_subspace(covariance, memory, threshold=0.95)

    assert updated.mode == "retain"
    torch.testing.assert_close(updated.vectors @ updated.vectors.T, axes[:, 3:] @ axes[:, 3:].T)


def test_zero_covariance_does_not_allocate_protected_directions():
    covariance = torch.zeros(3, 3)

    assert input_basis(covariance, None, rank=2).shape == (0, 3)
    memory = update_subspace(covariance, None, threshold=0.95)
    assert memory.mode == "remove"
    assert memory.vectors.shape == (3, 0)


def test_subspace_validates_finiteness_and_symmetrizes_the_covariance():
    covariance = torch.tensor([[3.0, 1.0], [-1.0, 1.0]])

    basis = input_basis(covariance, None, rank=1)

    torch.testing.assert_close(basis.T @ basis, torch.diag(torch.tensor([1.0, 0.0])))
    covariance[0, 0] = float("nan")
    with pytest.raises(ValueError, match="finite"):
        update_subspace(covariance, None, threshold=0.95)


def test_energy_schedule_starts_at_epsilon_with_runner_stage_one():
    assert energy_threshold(1, 8) == pytest.approx(0.95)
    assert energy_threshold(8, 8) == pytest.approx(0.99375)
    assert energy_threshold(2, 4, epsilon=0.98) == pytest.approx(0.985)
    with pytest.raises(ValueError, match="stage"):
        energy_threshold(0, 8)
