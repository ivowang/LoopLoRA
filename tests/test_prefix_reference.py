import numpy as np
import pytest

from experiments.long_training_retention import prefix_reference as pr


def test_prefix_aware_differences_keep_signs_and_endpoint_identity():
    # Full mixed M, prefix mixed C, sequential acquired A, sequential final P.
    block = np.array([[0, 100, 0, 0], [100, 0, 100, 0], [0, 0, 0, 100]])
    expected = np.array([[-100, 100, 0, 0], [100, -100, 100, 100], [0, 0, -100, -100]])
    np.testing.assert_equal(pr.contrasts(block), expected)


def test_no_later_mixed_or_sequential_training_for_the_last_task():
    pr.contrasts(np.array([[0, 0, 100, 100], [100, 100, 0, 0]]), last=True)
    with pytest.raises(ValueError):
        pr.contrasts(np.array([[0, 100, 100, 100], [100, 0, 0, 0]]), last=True)
    with pytest.raises(ValueError):
        pr.contrasts(np.array([[100, 100, 100, 0]]), last=True)


@pytest.mark.parametrize("block", [np.array([[100, 0, 100]]), np.empty((0, 4)), np.array([[100, 0, 0, 50]])])
def test_bad_binary_controls_are_rejected(block):
    with pytest.raises(ValueError):
        pr.contrasts(block)
