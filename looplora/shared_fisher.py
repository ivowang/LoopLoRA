"""Multi-readout Fisher on the effective shared weights of a recurrent model."""

from collections import Counter
from math import isfinite
import time

import torch

from looplora.fisher import RowSketch, score_gradients


DEFAULT_SHARED_READOUTS = (2, 3, 4)
DEFAULT_SHARED_FISHER_RANK = 24


def validate_shared_readouts(readouts, depth):
    if (not isinstance(readouts, (list, tuple)) or not readouts
            or any(type(value) is not int or not 1 <= value <= depth for value in readouts)):
        raise ValueError("Shared Fisher requires readout depths within the trained unroll.")
    return tuple(readouts)


@torch.no_grad()
def calibrate_shared(bank, examples, *, device, depth, seed, micro_batch, width, sketch_rank, readout_depths):
    """Compress the gradients after their contributions have accumulated on the tied probe."""
    from looplora.training import pack_examples

    readouts = validate_shared_readouts(readout_depths, depth)
    if not examples or min(micro_batch, width, sketch_rank) < 1:
        raise ValueError("Shared Fisher requires examples and positive batch, probe and sketch sizes.")
    parts = bank.parts()
    if not parts:
        raise ValueError("Shared Fisher requires adapted projections.")
    for part in parts:
        if part._active or len(part.history) + 1 != len(part.branches):
            raise ValueError("Commit the new LoRA branch before calibrating its shared Fisher summary.")
    bank.backend.model.eval()
    bank.set_folded(False)
    pad_id = bank.backend.tokenizer.pad_token_id
    generators = [torch.Generator(device=device).manual_seed(seed + index) for index in range(len(readouts))]
    tokens = [0] * len(readouts)
    groups = {}
    started = time.monotonic()
    for offset in range(0, len(examples), micro_batch):
        batch = pack_examples(examples[offset:offset + micro_batch], pad_id, device)
        observations = []
        for index, (readout, generator) in enumerate(zip(readouts, generators, strict=True)):
            try:
                for part in parts:
                    part.prepare_output_probe(width, generator=generator)
                gradients, count = score_gradients(bank, batch, [part.probe for part in parts],
                                                     device=device, depth=readout, generator=generator)
            finally:
                for part in parts:
                    part.clear_probe()
            if count:
                observations.append(gradients)
                tokens[index] += count
        if not observations:
            continue
        if not groups:
            for index, gradient in enumerate(observations[0]):
                key = (gradient.shape, gradient.device)
                if key not in groups:
                    groups[key] = ([], RowSketch(sketch_rank))
                groups[key][0].append(index)
        for indices, sketch in groups.values():
            rows = torch.stack([torch.cat([gradients[index].float() for gradients in observations])
                                for index in indices])
            sketch.add(rows)

    if not tokens[0] or any(count != tokens[0] for count in tokens):
        raise ValueError("Shared Fisher requires matching nonempty targets at all readouts.")
    scale = 1 / (width * sum(tokens))
    summaries = [None] * len(parts)
    trace = captured = 0.
    for indices, sketch in groups.values():
        basis, values, traces = sketch.snapshot(scale)
        trace += float(traces.sum())
        captured += float(values.sum())
        for index, columns in zip(indices, basis * values.sqrt().unsqueeze(-2), strict=True):
            summaries[index] = columns.contiguous()
    if not isfinite(trace) or not isfinite(captured):
        raise FloatingPointError("Nonfinite shared Fisher summary.")
    for part, columns in zip(parts, summaries, strict=True):
        part.history.append(columns)
    passes = dict(sorted(Counter(readouts).items()))
    return {"tokens": tokens[0], "tokens_by_depth": {d: tokens[0] * count for d, count in passes.items()},
            "readout_passes": passes, "trace_sum": trace, "captured_trace_sum": captured,
            "rank": max(columns.shape[1] for columns in summaries), "seconds": time.monotonic() - started}
