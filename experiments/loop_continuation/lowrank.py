"""Batched two-sided sketches for the gradient of each Q/V projection."""
import torch


def project(L, R, omega, psi):
    """Return A @ omega and A.T @ psi for A = L @ R.T without forming A."""
    return L @ (R.mT @ omega), R @ (L.mT @ psi)


def compress(y, x, psi, rank=8):
    """Fit A from y = A @ omega and x = A.T @ psi, then truncate the fit.

    Both factors have shape [N, D, rank] and absorb sqrt(singular value).
    All decompositions are reduced QR on tall sketches or SVD on small cores.
    """
    if rank < 0:
        raise ValueError("rank must be nonnegative")

    # QR completes a basis even for empty or rank-deficient buckets. Keep only
    # directions supported by Y, with a relative threshold per small R factor.
    q, ry = torch.linalg.qr(y)
    u, s, _ = torch.linalg.svd(ry, full_matrices=False)
    cutoff = s[..., :1] * (max(ry.shape[-2:]) * torch.finfo(s.dtype).eps)
    basis = u * (s > cutoff).unsqueeze(-2)

    # Fit A = Q B using Psi.T @ Q @ B = X.T on that subspace. The
    # pseudoinverse also covers singular left probes and all-zero sketches.
    cross = (psi.mT @ q) @ basis
    bt = x @ (basis @ torch.linalg.pinv(cross)).mT
    v, rb = torch.linalg.qr(bt)

    # Q and V are isometries, so the best rank-r truncation of Q Rb.T V.T
    # only needs the singular vectors of Rb.T.
    u, s, vh = torch.linalg.svd(rb.mT, full_matrices=False)
    scale = s[..., :rank].sqrt().unsqueeze(-2)
    left = q @ (u[..., :rank] * scale)
    right = v @ (vh.mT[..., :rank] * scale)
    if rank > s.size(-1):
        padding = (0, rank - s.size(-1))
        left = torch.nn.functional.pad(left, padding)
        right = torch.nn.functional.pad(right, padding)
    return left, right
