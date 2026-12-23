import pytest
import torch

from experiments.working_memory.diagnostics import coefficients, minimum_risk
from looplora.memory.controller import History


def test_additive_and_recurrent_coefficients_are_measured_in_control_coordinates():
    keys = torch.eye(2, dtype=torch.float64)
    matrix = torch.tensor([[1., 1.], [1., -1.], [0., 0.]], dtype=torch.float64)
    stats = coefficients(matrix, keys)
    assert stats["b_rms"] == 1.
    assert stats["a_rms"] == 1.
    assert stats["rho_offset_rms"] == 0.
    assert stats["current"] == .5
    assert stats["previous"] == .25
    assert stats["within_task_share"] == .5
    assert coefficients(matrix, keys[:1])["within_task_share"] == 0.


def test_minimum_risk_accounts_for_a_jointly_unreachable_control_history():
    weights = torch.zeros(3, 4)
    anchors = History.zeros(weights)
    keys = torch.tensor([[1., 0., 0., 0.]])
    assert minimum_risk(anchors) == 0.
    anchors.add(weights, keys)
    assert minimum_risk(anchors) == 0.
    anchors.add(weights+2, keys)
    assert minimum_risk(anchors) == pytest.approx(2.)
    disjoint = History.zeros(weights)
    disjoint.add(weights, keys)
    disjoint.add(weights+2, torch.tensor([[0., 1., 0., 0.]]))
    assert minimum_risk(disjoint) == pytest.approx(0., abs=1e-12)


def test_equal_task_energy_partition_separates_common_and_task_components():
    from experiments.working_memory.diagnostics import energy_partition
    matrix = torch.tensor([[1., 0.], [0., 1.], [7., 8.]])
    first = torch.tensor([[1., 0.], [1., 0.], [1., 0.]])
    second = torch.tensor([[0., 1.]])
    identical = energy_partition(matrix, [first, first])
    assert identical["common"] == pytest.approx(1.)
    distinct = energy_partition(matrix, [first, second])
    assert distinct["common"] == pytest.approx(.5)
    assert distinct["between"] == pytest.approx(.5)
    assert distinct["within"] == pytest.approx(0.)
    mixed = torch.tensor([[1., 0.], [-1., 0.]])
    assert energy_partition(matrix, [mixed, mixed])["within"] == pytest.approx(1.)
    with pytest.raises(ValueError):
        energy_partition(matrix*0, [first, second])
