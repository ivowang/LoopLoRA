"""Intervene only on the historical Fisher measurement of a finished task."""

from functools import partial
from math import isfinite
from time import monotonic
from unittest.mock import patch

import torch

from looplora import shared_fisher
from looplora.fisher import RowSketch, score_gradients
from looplora.lora import LoRAAdapter, SharedFisherLoRAAdapter
from looplora.training import _autocast, pack_examples, target_logits

ARMS = ("prediction-only", "final-local", "multi-local")


def readouts(arm, depth):
    if arm not in ARMS or depth not in (3, 4):
        raise ValueError("Expected one of the three rank-8 controls at native depth.")
    if arm == "final-local":
        return (depth,) * 6
    return tuple(d for d in range(2, depth + 1) for _ in range(6 // (depth - 1)))


def local_score(bank, batch, probes, *, device, depth, generator):
    """Keep every ordinary LoRA call. Differentiate a zero perturbation only at t=d."""
    full = SharedFisherLoRAAdapter.forward

    def forward(part, x, step):
        if not 1 <= step <= depth:
            raise ValueError("Invalid recurrent step during local calibration.")
        if step == depth:
            return full(part, x, step)
        return LoRAAdapter.forward(part, x, step)

    # Scope includes backward recomputation by the non-reentrant checkpoints.
    with patch.object(SharedFisherLoRAAdapter, "forward", forward):
        return score_gradients(bank, batch, probes, device=device, depth=depth, generator=generator)


@torch.no_grad()
def sample_marginal(bank, batch, depths, generators, device):
    """One independent draw from the mixture at each position of each observation."""
    total = None
    for depth in depths:
        with _autocast(bank, device):
            logits, _ = target_logits(bank.backend, batch, depth)
        probs = logits.float().softmax(-1)
        del logits
        if total is None:
            total = probs
        else:
            total.add_(probs)
        del probs
    mixture = total.div_(len(depths))
    samples = torch.cat([torch.multinomial(mixture, 1, generator=rng) for rng in generators], 1)
    return samples, mixture.gather(1, samples).mul_(len(depths))


@torch.no_grad()
def combined_probes(parts, generators, width):
    """Concatenate independent sign matrices to reuse one graph for six VJPs."""
    signs = [[] for _ in parts]
    for rng in generators:
        for part, group in zip(parts, signs, strict=True):
            part.prepare_output_probe(width, generator=rng)
            group.append(part.probe_outputs)
    for part, group in zip(parts, signs, strict=True):
        part.probe_outputs = torch.cat(group, dim=1)
        part.probe = part.probe.new_zeros((len(generators) * width, part.in_features), requires_grad=True)


def marginal_rows(bank, batch, depths, generators, device, width):
    """Differentiate log(sum_d p_d) by summing per-depth VJPs before squaring.

    Only one readout graph is held at once. A draw uses identical tokens and
    identical signs at all depths. Slice i of the i-th VJP selects its signs.
    """
    parts = bank.parts()
    rows = [part._anchor.new_zeros(len(generators) * width, part.in_features) for part in parts]
    try:
        combined_probes(parts, generators, width)
        probes = tuple(part.probe for part in parts)
        samples, total = sample_marginal(bank, batch, depths, generators, device)
        response = torch.zeros_like(total)
        for depth in depths:
            with torch.enable_grad(), bank.backend.calibration_context():
                with _autocast(bank, device):
                    logits, _ = target_logits(bank.backend, batch, depth)
                lp = logits.float().log_softmax(-1).gather(1, samples)
                del logits
                rho = lp.detach().exp() / total
                response.add_(rho)
                for i in range(len(generators)):
                    grad = torch.autograd.grad(lp[:, i], probes, grad_outputs=rho[:, i],
                                               retain_graph=i + 1 < len(generators))
                    span = slice(i * width, (i + 1) * width)
                    for row, g in zip(rows, grad, strict=True):
                        row[span].add_(g[span])
                    del grad
                del lp
        return rows, samples.shape[0], (response - 1).abs().amax()
    finally:
        for part in parts:
            part.clear_probe()


@torch.no_grad()
def marginal_fisher(bank, examples, *, device, depth, seed, micro_batch, width, sketch_rank, readout_depths):
    """Estimate the input-side second moment of the score of the mean prediction."""
    start = monotonic()
    parts = bank.parts()
    if (not parts or not examples or min(micro_batch, width, sketch_rank) < 1
            or any(part._active or part.probe is not None
                   or len(part.history) + 1 != len(part.branches) for part in parts)):
        raise ValueError("Expected a committed LoRA branch awaiting calibration and positive budgets.")
    depths = sorted(set(readout_depths))
    draws = len(readout_depths)
    bank.backend.model.eval()
    bank.set_folded(False)
    generators = [torch.Generator(device=device).manual_seed(seed + i) for i in range(draws)]
    groups = {}
    for i, part in enumerate(parts):
        key = (part.in_features, part._anchor.device)
        if key not in groups:
            groups[key] = ([], RowSketch(sketch_rank))
        groups[key][0].append(i)
    count, errors = 0, []
    for offset in range(0, len(examples), micro_batch):
        batch = pack_examples(examples[offset:offset+micro_batch], bank.backend.tokenizer.pad_token_id, device)
        rows, tokens, error = marginal_rows(bank, batch, depths, generators, device, width)
        errors.append(error)
        count += tokens
        for indices, sketch in groups.values():
            sketch.add(torch.stack([rows[i] for i in indices]))
    error = float(torch.stack(errors).amax())
    if not count or not 0 <= error < 1e-4:
        raise ValueError(f"Invalid posterior normalization or recomputed model probabilities: {error}.")
    columns = [None] * len(parts)
    trace = captured = 0.
    for indices, sketch in groups.values():
        basis, values, traces = sketch.snapshot(1 / (width * draws * count))
        trace += float(traces.sum())
        captured += float(values.sum())
        for i, c in zip(indices, basis * values.sqrt().unsqueeze(-2), strict=True):
            columns[i] = c.contiguous()
    if not isfinite(trace) or not isfinite(captured):
        raise FloatingPointError("Nonfinite marginal Fisher measurement.")
    for part, c in zip(parts, columns, strict=True):
        part.history.append(c)
    return {"tokens": count, "tokens_by_depth": {d: draws * count for d in depths},
            "readout_passes": {d: draws for d in depths}, "posterior_error": error,
            "trace_sum": trace, "captured_trace_sum": captured, "rank": max(c.shape[1] for c in columns),
            "seconds": monotonic() - start}


def calibrate(bank, examples, *, arm, **options):
    schedule = readouts(arm, options["depth"])
    if tuple(options["readout_depths"]) != schedule:
        raise ValueError("The depth set and observation budget must match the estimator.")
    if arm == "prediction-only":
        stats = marginal_fisher(bank, examples, **options)
    else:
        with patch.object(shared_fisher, "score_gradients", local_score):
            stats = shared_fisher.calibrate_shared(bank, examples, **options)
    return stats | {"estimator": arm, "draws": len(schedule), "score_tokens": len(schedule) * stats["tokens"]}


def intervention(arm):
    """One isolated training process per configuration, unmodified CE and evaluation."""
    from looplora import run

    return patch.object(run, "calibrate_shared", partial(calibrate, arm=arm))
