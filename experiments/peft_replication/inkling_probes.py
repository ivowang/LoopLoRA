"""Evaluate independent Fisher probes on copies of *one* example.

Only the simultaneous vector-Jacobian products change. The reference loop
retains one row per sketch update, the readout order and the six RNG streams.
"""
from collections import deque
from unittest.mock import patch
import torch
from torch.nn import functional as F
from looplora import shared_fisher
from looplora.lora import LoRAAdapter, SharedFisherLoRAAdapter
from looplora.training import target_logits
from .protocol import check


def observations(bank, batch, depth, generators, width):
    """A separate zero input perturbation for every probe and Q/V weight."""
    parts = bank.parts()
    size = len(generators)
    check(size > 0 and batch.ids.shape[0] == 1 and all(not p._active for p in parts),
          "Only one calibration example at a time")
    probes = {p: p._anchor.new_zeros(size, width, p.in_features, requires_grad=True) for p in parts}
    directions = {p: [] for p in parts}
    for generator in generators:
        for p in parts:
            signs = torch.randint(0, 2, (p.out_features, width), device=generator.device, generator=generator)
            directions[p].append(signs.to(p._anchor).mul_(2).sub_(1))
    before = [g.get_state() for g in generators]
    directions = {p: torch.stack(entries) for p, entries in directions.items()}

    def project(part, x, step):
        check(x.ndim == 3 and x.size(0) == size, "Unexpected Q/V input")
        y = LoRAAdapter.forward(part, x, step)
        tmp = torch.bmm(x, probes[part].to(x.dtype).transpose(1, 2))
        return y + torch.bmm(tmp, directions[part].to(x.dtype).transpose(1, 2))

    repeated = type(batch)(*(x.repeat(size, 1) for x in (batch.ids, batch.attention, batch.labels)))
    with torch.enable_grad(), bank.backend.calibration_context(), patch.object(SharedFisherLoRAAdapter, 'forward', project):
        logits, gold = target_logits(bank.backend, repeated, depth)
        check(gold.numel() > 0 and gold.numel() % size == 0, "Invalid target count")
        count = gold.numel() // size
        logp = F.log_softmax(logits.float(), dim=-1).view(size, count, -1)
        draws = [torch.multinomial(xs.detach().exp(), 1, generator=gen)
                 for xs, gen in zip(logp, generators, strict=True)]
        total = logp.gather(-1, torch.stack(draws)).sum()
        gradients = torch.autograd.grad(total, tuple(probes.values()))
    return [(before[i], g.get_state(), tuple(grad[i] for grad in gradients), count, draws[i])
            for i, g in enumerate(generators)]


def parallel(bank, examples, *, device, depth, seed, micro_batch, width, sketch_rank, readout_depths):
    """Feed ordered VJPs to the unmodified sketch and history code.

    Mirror the six generators, verify the state after every reference direction
    draw and advance the reference generators to their post-sampling states.
    Never combine two different examples in a forward or a sketch observation.
    """
    check(list(readout_depths) == [2, 2, 2, 3, 3, 3] and micro_batch == 1 and depth == 3 and
          width == 8 and sketch_rank == 24 and bank.backend.preserve_model_precision,
          "Unexpected Inkling calibration")
    streams = [torch.Generator(device=device).manual_seed(seed+i) for i in range(6)]
    queue = deque()
    calls, passes = 0, 0
    reference = shared_fisher.score_gradients

    def observe(bank, batch, probes, *, device, depth, generator):
        nonlocal calls, passes
        i = calls % 6
        calls += 1
        check(depth == readout_depths[i] and generator.initial_seed() == seed+i and
              batch.ids.size(0) == 1, "Fisher order changed")
        if not queue:
            copies = min(3-i%3, 2080//batch.ids.size(1))
            passes += 1
            if copies == 1:
                result = reference(bank, batch, probes, device=device, depth=depth, generator=generator)
                streams[i].set_state(generator.get_state())
                return result
            queue.extend(observations(bank, batch, depth, streams[i:i+copies], width))
        before, after, gradients, count, _ = queue.popleft()
        check(torch.equal(before, generator.get_state()), "Probe RNG mismatch")
        generator.set_state(after)
        return gradients, count

    with patch.object(shared_fisher, "score_gradients", observe):
        info = shared_fisher.calibrate_shared(bank, examples, device=device, depth=depth, seed=seed,
                                             micro_batch=micro_batch, width=width, sketch_rank=sketch_rank,
                                             readout_depths=readout_depths)
    check(calls == len(examples)*6 and not queue, "Missing Fisher observations")
    return dict(info, vjps=calls, forward_groups=passes)
