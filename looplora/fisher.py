"""Model score gradients and a low-rank input-side Fisher sketch."""

import torch
from torch import Tensor
from torch.nn import functional as F


def _principal_rows(rows: Tensor, rank: int) -> Tensor:
    # For a short, wide matrix, left eigenvectors give the scaled right
    # singular vectors via a matrix multiplication with the original rows.
    rank = min(rank, *rows.shape[-2:])
    with torch.autocast(device_type=rows.device.type, enabled=False):
        _, left = torch.linalg.eigh(rows @ rows.transpose(-1, -2))
        return left[..., -rank:].flip(-1).transpose(-1, -2) @ rows


class RowSketch:
    def __init__(self, rank: int):
        self.rank = rank
        self.rows = None
        self.trace = None

    def add(self, rows: Tensor) -> None:
        trace = rows.square().sum(dim=(-2, -1))
        self.trace = trace if self.trace is None else self.trace + trace
        self.rows = rows if self.rows is None else torch.cat((self.rows, rows), dim=-2)
        if self.rows.shape[-2] >= 2 * self.rank:
            self.rows = _principal_rows(self.rows, self.rank)

    def snapshot(self, scale: float):
        rows = _principal_rows(self.rows, self.rank)
        lengths = torch.linalg.vector_norm(rows, dim=-1)
        basis = rows.transpose(-1, -2) / lengths.clamp_min(torch.finfo(rows.dtype).tiny).unsqueeze(-2)
        return basis.contiguous(), lengths.square() * scale, self.trace * scale


def score_gradients(bank, batch, probes, *, device, depth, generator):
    from looplora.training import _autocast, target_logits

    with torch.enable_grad(), bank.backend.calibration_context():
        with _autocast(bank, device):
            logits, gold = target_logits(bank.backend, batch, depth)
        count = gold.numel()
        if not count:
            return (), 0
        log_probs = F.log_softmax(logits.float(), dim=-1)
        sampled = torch.multinomial(log_probs.detach().exp(), 1, generator=generator)
        score = log_probs.gather(1, sampled).sum()
        return torch.autograd.grad(score, probes), count
