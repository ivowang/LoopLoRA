"""Input-side model Fisher sketches for loop-indexed spectral updates."""

import math
import time

import torch
from torch import Tensor
from torch.nn import functional as F


DEFAULT_READOUT_DEPTHS = (2, 4)


def validate_readout_depths(depths, train_depth):
    if (not isinstance(depths, (list, tuple)) or not depths
            or any(type(depth) is not int or not 1 <= depth <= train_depth for depth in depths)
            or list(depths) != sorted(set(depths))):
        raise ValueError("Fisher readout depths must be a nonempty increasing sequence of trained depths.")
    return tuple(depths)


def penalty(parts, *, diagonal=False) -> Tensor:
    """Sum the displacement penalty over projections and historical snapshots."""
    parts = list(parts)
    losses = []
    for part in parts:
        with torch.autocast(device_type=part._anchor.device.type, enabled=False):
            for after, snapshot in enumerate(part.history, start=1):
                columns = snapshot["basis"].float() * snapshot["values"].float().sqrt()
                effects = torch.stack([
                    part.update_on(block, step, after)
                    for step, block in enumerate(columns.split(part.in_features), start=1)
                ])
                if not diagonal:
                    effects = effects.sum(dim=0)
                losses.append(effects.square().sum())
    if losses:
        return torch.stack(losses).sum()
    return parts[0]._anchor.new_zeros(()) if parts else torch.zeros(())


def _principal_rows(rows: Tensor, rank: int) -> Tensor:
    # For a short, wide matrix, left eigenvectors give the scaled right
    # singular vectors via a matrix multiplication with the original rows.
    rank = min(rank, *rows.shape[-2:])
    with torch.autocast(device_type=rows.device.type, enabled=False):
        _, left = torch.linalg.eigh(rows @ rows.transpose(-1, -2))
        return left[..., -rank:].flip(-1).transpose(-1, -2) @ rows


class _RowSketch:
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


def _score_gradients(bank, batch, probes, *, device, depth, generator):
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


@torch.no_grad()
def calibrate_spectral(bank, examples, *, device, depth, seed, micro_batch, width, sketch_rank,
                       readout_depths=DEFAULT_READOUT_DEPTHS):
    """Store one token-normalized joint sketch with equal weight for each readout."""
    if depth != 4:
        raise ValueError("Spectral Fisher requires four training loops.")
    readout_depths = validate_readout_depths(readout_depths, depth)
    if not examples or min(micro_batch, width, sketch_rank) < 1:
        raise ValueError("Spectral Fisher requires examples and positive batch, probe and sketch sizes.")

    # training uses this module for its spectral regularizer.
    from looplora.training import pack_examples

    parts = list(bank.parts())
    if not parts or any(part.train_depth != depth for part in parts):
        raise ValueError("Spectral Fisher requires loop-indexed projections matching training depth.")
    bank.backend.model.eval()
    bank.set_folded(False)
    pad_id = bank.backend.tokenizer.pad_token_id
    generator = torch.Generator(device=device).manual_seed(seed)
    generators = dict.fromkeys(DEFAULT_READOUT_DEPTHS, generator)
    # Keep the original stream at depths 2 and 4, and the established stream at depth 3.
    for readout_depth, seed_bit in ((1, 30), (3, 31)):
        if readout_depth in readout_depths:
            generators[readout_depth] = torch.Generator(device=device).manual_seed(seed ^ (1 << seed_bit))
    tokens = dict.fromkeys(readout_depths, 0)
    groups = {}
    start = time.monotonic()
    for offset in range(0, len(examples), micro_batch):
        batch = pack_examples(examples[offset:offset + micro_batch], pad_id, device)
        for readout_depth in readout_depths:
            readout_generator = generators[readout_depth]
            try:
                for part in parts:
                    part.prepare_output_probe(width, generator=readout_generator)
                grads, count = _score_gradients(bank, batch, [part.probe for part in parts],
                                                 device=device, depth=readout_depth,
                                                 generator=readout_generator)
                if not count:
                    continue
                if not groups:
                    for index, grad in enumerate(grads):
                        key = (grad.shape, grad.device)
                        if key not in groups:
                            groups[key] = ([], _RowSketch(sketch_rank))
                        groups[key][0].append(index)
                for indices, sketch in groups.values():
                    # A row contains the same output probe's gradients at all loops.
                    rows = torch.stack([grads[index].float().transpose(0, 1).flatten(1) for index in indices])
                    sketch.add(rows)
                tokens[readout_depth] += count
            finally:
                for part in parts:
                    part.clear_probe()

    target_count = tokens[readout_depths[0]]
    if not target_count or any(count != target_count for count in tokens.values()):
        raise ValueError("Spectral Fisher requires matching nonempty targets at all readout depths.")
    scale = 1 / (len(readout_depths) * width * target_count)
    snapshots = []
    captured_trace_sum = 0.
    for indices, sketch in groups.values():
        bases, values, traces = sketch.snapshot(scale)
        captured_trace_sum += float(values.sum())
        for index, basis, weights, trace in zip(indices, bases, values, traces.tolist(), strict=True):
            snapshots.append((index, {"basis": basis, "values": weights, "trace": trace}))
    trace_sum = sum(snapshot["trace"] for _, snapshot in snapshots)
    if not math.isfinite(trace_sum) or not math.isfinite(captured_trace_sum):
        raise FloatingPointError("Nonfinite spectral Fisher sketch.")
    for index, snapshot in snapshots:
        parts[index].history.append(snapshot)
    return {"tokens": target_count, "tokens_by_depth": tokens, "trace_sum": trace_sum,
            "captured_trace_sum": captured_trace_sum,
            "rank": max(snapshot["values"].numel() for _, snapshot in snapshots),
            "seconds": time.monotonic() - start}
