import numpy as np
import pytest

from experiments.long_training_retention import task_gaps as tg


def test_gaps_include_bonus_and_evaluation_drift_with_appropriate_signs():
    # M (mixed), A (acquired), P (rescored endpoint), S (original endpoint).
    data = np.array([[0.0, 100.0, 0.0, 100.0], [100.0, 100.0, 100.0, 100.0], [100.0, 0.0, 100.0, 100.0]])
    d = tg.pairs(data)
    np.testing.assert_array_equal(d[:, 0], [0.0, 0.0, 0.0])
    np.testing.assert_array_equal(d[:, 1], [-100.0, 0.0, 100.0])
    np.testing.assert_array_equal(d[:, 2], [100.0, 0.0, -100.0])
    np.testing.assert_array_equal(d[:, 3], [-100.0, 0.0, 0.0])
    np.testing.assert_allclose(d[:, 1] + d[:, 2], d[:, 0])
    np.testing.assert_allclose(d[:, 0] + d[:, 3], d[:, 4])
    np.testing.assert_allclose(d[:, 4], [-100.0, 0.0, 0.0])
    np.testing.assert_allclose(d[:, 5], [-200.0, 0.0, 200.0])
    np.testing.assert_allclose(
        tg.pairs(np.array([[90.0, 80.0, 50.0, 55.0]])), [[40.0, 10.0, 30.0, -5.0, 35.0, -20.0]]
    )
    with pytest.raises(ValueError):
        tg.pairs(data[:, :3])
    with pytest.raises(ValueError):
        tg.pairs(data + 1)


def test_offsets_report_opposing_directions_without_netting_them_out():
    assert tg.signs([12.0, -4.0, 0.0, -4.0]) == (3.0, 2.0)
    assert tg.signs([-1.0, -1.0]) == (0.0, 1.0)
    with pytest.raises(ValueError):
        tg.signs([])


def test_matched_fisher_controls_keep_both_directions_and_validate_cluster_order():
    # M, A, P, S, cluster, trim A, trim P, pre-stage mean.
    a = np.array([[0, 100, 0, 0, 0, 100, 0, 0], [100, 0, 0, 0, 1, 0, 100, 0]], dtype=float)
    b = np.array([[0, 100, 100, 100, 0, 100, 100, 0], [100, 100, 100, 100, 1, 100, 100, 0]], dtype=float)
    delta = tg.paired_branch_effect(b, a)
    assert delta.mean(0).tolist() == [50.0, -50.0, 100.0, -50.0, 0.0, 50.0, 0.0, 50.0]
    with pytest.raises(ValueError):
        tg.paired_branch_effect(b[::-1], a)
    b[0, 0] = 1
    with pytest.raises(ValueError):
        tg.paired_branch_effect(b, a)


def test_frozen_zero_requires_verification_before_expanding_to_binary_rows():
    from experiments.long_training_retention.fixed_pairs import first_readout

    ref = {"score": 0.0, "count": 2, "ids_sha256": "abc"}
    a = {"frozen_reference": {"scores": {"base_conversion": ref}}}
    assert first_readout(a, "base_conversion", ref).tolist() == [0.0, 0.0]
    with pytest.raises(ValueError):
        first_readout(a, "base_conversion", dict(ref, ids_sha256="other"))
    with pytest.raises(ValueError):
        first_readout({"frozen_scores": {"C-STANCE": dict(ref, score=0.01)}}, "C-STANCE", ref)
