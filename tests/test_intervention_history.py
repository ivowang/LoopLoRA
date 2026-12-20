"""Post-hoc checks on input factors and behavior at fixed energy."""
from importlib import import_module

import numpy as np
import pytest


def module():
    return import_module("experiments.loop-interventions-seed11.history")


def test_latest_and_all_history_project_onto_row_spaces_without_duplicate_energy():
    h = module()
    history = [np.array([[3., 1., 0.]]), np.array([[0., 4., 0.]])]
    latest, full = h.spaces(history, 1)
    assert latest.shape == (3, 1) and full.shape == (3, 2)
    assert np.allclose(full @ full.T, np.diag([1., 1., 0.]))
    assert np.allclose(latest @ latest.T, np.diag([0., 1., 0.]))
    assert np.allclose(full.T @ full, np.eye(2))
    assert np.allclose(h.spaces(history[-1:], 1)[0], latest)
    with pytest.raises(ValueError):
        h.spaces([history[0], history[0]], 1)
    with pytest.raises(ValueError):
        h.spaces(history, 2)


def test_budget_normalized_response_uses_squared_scales_and_checks_subspaces():
    h = module()
    raw = np.array([4., 9.])
    observed = np.array([[1., 3.], [4., 7.]])
    assert h.fractions(observed, raw, [0.5, 1.]) == pytest.approx([4.25/10, 7.75/10])
    for broken in ([[3., 2.], [4., 7.]], [[1., 5.], [4., 7.]], [[np.nan, 1.], [4., 7.]]):
        with pytest.raises(ValueError):
            h.fractions(broken, raw, [0.5, 1.])


def test_cross_group_comparisons_have_disjoint_groups_and_count_draws():
    h = module()
    rows = [dict(group='test', i=1, arm=a, v=v) for a, v in zip(h.ARMS, [1, 3, 2, 3, 2, 1])]
    assert h.counts(rows, 'v') == (5, 2, 1)
    assert h.counts(rows, 'v', ['o-lora']) == (1, 1, 0)
    assert h.counts(rows, 'v', ['o-lora'], ['inflora']) == (0, 1, 0)
    with pytest.raises(ValueError):
        h.counts(rows, 'v', ['inflora'])
    with pytest.raises(ValueError):
        h.counts(rows+[rows[-1]], 'v')
    with pytest.raises(ValueError):
        h.counts(rows[:-1], 'v')
    with pytest.raises(ValueError):
        h.counts(rows, 'v', ['o-lora', 'o-lora'])


def test_history_percentages_are_medians_within_method_and_not_across_mixed_scales():
    h = module()
    rows = [dict(group='test', i=i, arm=arm, history=str(x*scale))
            for arm, scale in [('o-lora', 0.00001), ('inflora', 0.01)]
            for i, x in enumerate((1., 2., 8.))]
    assert h.median_share(rows, 'o-lora') == '0.0020%'
    assert h.median_share(rows, 'inflora') == '2.0000%'
    with pytest.raises(ValueError):
        h.median_share(rows, 'missing')
