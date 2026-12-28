"""Small explicit matrices as references for the two-sided gradient sketches."""
import pytest
import torch


@pytest.mark.parametrize("dtype,tol", [(torch.float32, 3e-5), (torch.float64, 1e-12)])
def test_project_matches_both_dense_products(dtype, tol):
    from experiments.loop_continuation.lowrank import project

    rng = torch.Generator().manual_seed(11)
    left, right, omega, psi = [
        torch.randn(3, 23, width, generator=rng, dtype=dtype) for width in (5, 5, 7, 11)
    ]
    right[0].zero_()
    dense = left @ right.mT
    y, x = project(left, right, omega, psi)
    torch.testing.assert_close(y, dense @ omega, atol=tol, rtol=tol)
    torch.testing.assert_close(x, dense.mT @ psi, atol=tol, rtol=tol)


@pytest.mark.parametrize("dtype,tol", [(torch.float32, 3e-5), (torch.float64, 1e-12)])
def test_compress_recovers_and_truncates_mixed_ranks(dtype, tol):
    from experiments.loop_continuation.lowrank import compress

    rng = torch.Generator().manual_seed(101)
    u, v, omega, psi = [
        torch.randn(4, 48, width, generator=rng, dtype=dtype) for width in (10, 10, 16, 32)
    ]
    u, v = torch.linalg.qr(u).Q, torch.linalg.qr(v).Q
    # Include an empty bucket and vary scale independently across projections.
    s = torch.tensor([
        [0.] * 10,
        [1e-8, 3e-9, 1e-9] + [0.] * 7,
        [1e8, 9e7, 7e7, 6e7, 4e7, 3e7, 2e7, 1e7, 0., 0.],
        [20., 15., 11., 9., 8., 6., 5., 3., 1., .2],
    ], dtype=dtype)
    dense = (u * s[:, None]) @ v.mT
    left, right = compress(dense @ omega, dense.mT @ psi, psi)
    assert left.shape == right.shape == (4, 48, 8)
    assert left.dtype == right.dtype == dtype
    assert left[0].count_nonzero() == right[0].count_nonzero() == 0
    expected = (u[..., :8] * s[:, None, :8]) @ v[..., :8].mT
    error = torch.linalg.matrix_norm(left @ right.mT - expected)
    assert torch.all(error <= tol * torch.linalg.matrix_norm(expected)), error


def test_compress_singular_probes_and_excess_capacity():
    from experiments.loop_continuation.lowrank import compress

    # Only the range supported by Y is identifiable. QR completion directions
    # would compete with the two genuine directions in the least-squares fit.
    dense = torch.zeros(4, 10, 10, dtype=torch.float64)
    dense[:, 2, 1], dense[:, 8, 9] = 3., -7.
    omega = dense.new_zeros(4, 10, 5)
    omega[:3, 1, 2:4], omega[:3, 9, 4] = 1., 1.
    psi = dense.new_zeros(4, 10, 7)
    psi[:, [0, 2], :2], psi[:, [1, 8], 2:5] = 1., 1.
    psi[1, 8].zero_()
    psi[2].zero_()
    left, right = compress(dense @ omega, dense.mT @ psi, psi, rank=6)
    assert left.shape == right.shape == (4, 10, 6)
    expected = dense.clone()
    expected[1, 8].zero_()
    expected[2:].zero_()
    torch.testing.assert_close(left @ right.mT, expected, atol=1e-12, rtol=1e-12)


def test_compress_truncates_the_dense_least_squares_approximation():
    from experiments.loop_continuation.lowrank import compress

    rng = torch.Generator().manual_seed(23)
    dense, omega, psi = [
        torch.randn(3, 27, width, generator=rng, dtype=torch.float64) for width in (27, 6, 13)
    ]
    y, x = dense @ omega, dense.mT @ psi
    left, right = compress(y, x, psi, rank=3)
    q = torch.linalg.qr(y).Q
    fitted = q @ torch.linalg.lstsq(psi.mT @ q, x.mT, driver="gels").solution
    u, s, vh = torch.linalg.svd(fitted)
    expected = (u[..., :3] * s[:, None, :3]) @ vh[:, :3]
    torch.testing.assert_close(left @ right.mT, expected, atol=1e-11, rtol=1e-11)


def test_negative_rank_cannot_silently_select_all_but_one_direction():
    from experiments.loop_continuation.lowrank import compress

    y = torch.zeros(1, 8, 3)
    psi = torch.zeros(1, 8, 5)
    with pytest.raises(ValueError, match="rank"):
        compress(y, psi, psi, rank=-1)
