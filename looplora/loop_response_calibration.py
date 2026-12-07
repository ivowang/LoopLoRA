"""Two-sided gradient sketches for loop coefficient atoms and signed score cores."""

from contextlib import contextmanager
import math
import time

import torch
from torch.nn import functional as F


READOUT_DEPTHS = (2, 4)


def _parts_and_widths(bank, examples, depth, width, micro_batch, microbatch_tokens):
    if depth != READOUT_DEPTHS[-1]:
        raise ValueError("Loop response calibration requires four loops.")
    if not examples or min(width, micro_batch) < 1 or microbatch_tokens < 0:
        raise ValueError("Loop response calibration requires examples and positive batch and probe sizes.")
    parts = list(bank.parts())
    if not parts:
        raise ValueError("Loop response calibration requires target projections.")
    return parts, [min(width, part.out_features, part.in_features) for part in parts]


@contextmanager
def _calibration_mode(backend):
    modes = [(module, module.training) for module in backend.model.modules()]
    try:
        backend.model.eval()
        with backend.calibration_context():
            yield
    finally:
        for module, training in modes:
            module.training = training


@contextmanager
def _probes(parts, bases, *, core):
    started, probes = [], []
    try:
        for part, (left, right) in zip(parts, bases, strict=True):
            if core:
                probes.append(part.start_core_probe(left, right))
            else:
                probes.extend(part.start_range_probe(left, right))
            started.append(part)
        yield probes
    finally:
        for part in started:
            part.stop_probe()


def _batches(bank, examples, device, micro_batch, microbatch_tokens):
    from looplora.training import microbatches, pack_examples

    pad = bank.backend.tokenizer.pad_token_id
    for subset in microbatches(examples, micro_batch, microbatch_tokens):
        batch = pack_examples(subset, pad, device)
        targets = batch.labels[:, 1:]
        mask = targets != -100
        count = targets[mask].numel()
        if count:
            yield batch, mask, count


def _random_bases(parts, widths, generator):
    return [
        tuple(torch.randn((dimension, width), generator=generator, device=part._anchor.device,
                          dtype=torch.float32) / math.sqrt(dimension)
              for dimension in (part.out_features, part.in_features))
        for part, width in zip(parts, widths, strict=True)
    ]


def _empty_ranges(parts, widths, depth):
    return [
        tuple(part._anchor.new_zeros((depth, dimension, width), dtype=torch.float32)
              for dimension in (part.out_features, part.in_features))
        for part, width in zip(parts, widths, strict=True)
    ]


def _add_ranges(ranges, gradients, signs=None):
    for (left, right), output_probe, input_probe in zip(ranges, gradients[::2], gradients[1::2], strict=True):
        # The two probes measure U.T @ G and G @ V for each loop's full weight gradient G.
        if signs is None:
            left.add_(input_probe)
            right.add_(output_probe.transpose(1, 2))
        else:
            mixer = signs[:, None, :left.shape[-1]]
            left.addcmul_(input_probe, mixer)
            right.addcmul_(output_probe.transpose(1, 2), mixer)


def _orthogonal_range(sketch):
    width = sketch.shape[-1]
    columns = sketch.transpose(0, 1).flatten(1)
    if not torch.isfinite(columns).all():
        raise FloatingPointError("Loop response calibration produced nonfinite range gradients.")
    with torch.autocast(device_type=columns.device.type, enabled=False):
        basis, triangular = torch.linalg.qr(columns)
        if basis.shape[1] > width:
            rotation = torch.linalg.svd(triangular, full_matrices=False).U
            basis = basis @ rotation[:, :width]
        return basis.contiguous()


def _supervised_gradients(bank, batch, probes, device, depth, auxiliary_depth_weight):
    from looplora.training import _autocast, readout_losses

    with torch.enable_grad():
        with _autocast(bank, device):
            main, auxiliary = readout_losses(bank.backend, batch, depth, auxiliary_depth_weight)
            loss = main if auxiliary is None else main + auxiliary_depth_weight * auxiliary
        return torch.autograd.grad(loss, probes)


def _sampled_score(bank, state, mask, device, generator):
    from looplora.training import _autocast

    with _autocast(bank, device):
        logits = bank.backend.project(state[:, :-1][mask])
    log_probs = F.log_softmax(logits.float(), dim=-1)
    labels = torch.multinomial(log_probs.detach().exp(), 1, generator=generator)
    return log_probs.gather(1, labels).sum()


def _score_gradients(bank, batch, mask, probes, device, generator, *, scale=1.):
    from looplora.training import _autocast

    with torch.enable_grad():
        with _autocast(bank, device):
            states = bank.backend.hidden_at_depths(batch.ids, batch.attention, READOUT_DEPTHS)
        for depth, state in zip(READOUT_DEPTHS, states, strict=True):
            score = _sampled_score(bank, state, mask, device, generator) * scale
            gradients = torch.autograd.grad(score, probes, retain_graph=depth != READOUT_DEPTHS[-1])
            del score
            yield depth, gradients


def _paired_atoms(left, right, cores, rank):
    width = right.shape[1]
    # Right candidates see the energy across all loops, including opposite signs.
    rotation = torch.linalg.svd(cores.flatten(0, 1), full_matrices=False).Vh.T
    responses = (cores @ rotation).permute(2, 1, 0)
    complement = torch.eye(width, dtype=cores.dtype)
    candidates = torch.arange(width)
    left_atoms, right_atoms = [], []
    for _ in range(rank):
        projected = complement.T @ responses[candidates]
        best = int(torch.linalg.svdvals(projected)[:, 0].argmax())
        directions = torch.linalg.svd(projected[best], full_matrices=True).U
        rotated = complement @ directions
        left_atoms.append(rotated[:, 0])
        right_atoms.append(rotation[:, candidates[best]])
        complement = rotated[:, 1:]
        candidates = candidates[torch.arange(len(candidates)) != best]
    with torch.autocast(device_type=left.device.type, enabled=False):
        return (left @ torch.stack(left_atoms, dim=1).to(left),
                right @ torch.stack(right_atoms, dim=1).to(right))


@torch.no_grad()
def initialize_response_atoms(bank, examples, *, rank, width, device, depth, seed, micro_batch,
                              microbatch_tokens, auxiliary_depth_weight):
    """Choose paired unit atoms with the summed current-task supervised 2/4 gradient."""
    parts, widths = _parts_and_widths(bank, examples, depth, width, micro_batch, microbatch_tokens)
    if not 1 <= rank <= min(widths):
        raise ValueError("Loop response atom rank must fit every probe and projection.")
    if not math.isfinite(auxiliary_depth_weight) or auxiliary_depth_weight < 0:
        raise ValueError("The auxiliary depth weight must be finite and nonnegative.")
    started = time.monotonic()
    generator = torch.Generator(device=device).manual_seed(seed)
    ranges = _empty_ranges(parts, widths, depth)
    tokens = batches = 0
    with _calibration_mode(bank.backend):
        with _probes(parts, _random_bases(parts, widths, generator), core=False) as probes:
            for batch, _, count in _batches(bank, examples, device, micro_batch, microbatch_tokens):
                gradients = _supervised_gradients(bank, batch, probes, device, depth, auxiliary_depth_weight)
                _add_ranges(ranges, gradients)
                tokens += count
                batches += 1
        if not tokens:
            raise ValueError("Loop response calibration requires labeled target tokens.")
        bases = [tuple(_orthogonal_range(side) for side in pair) for pair in ranges]
        del ranges, probes, gradients
        with _probes(parts, bases, core=True) as probes:
            cores = [torch.zeros_like(probe) for probe in probes]
            for batch, _, _ in _batches(bank, examples, device, micro_batch, microbatch_tokens):
                gradients = _supervised_gradients(bank, batch, probes, device, depth, auxiliary_depth_weight)
                for summed, gradient in zip(cores, gradients, strict=True):
                    summed.add_(gradient)
    cores = [core.cpu().double().div_(tokens) for core in cores]
    if any(not torch.isfinite(core).all() for core in cores):
        raise FloatingPointError("Loop response calibration produced nonfinite core gradients.")
    atoms = [_paired_atoms(left, right, core, rank) for (left, right), core in zip(bases, cores, strict=True)]
    by_round = sum(core.square().sum(dim=(1, 2)) for core in cores)
    tied = sum(core.sum(dim=0).square().sum() for core in cores)
    ratio = float(tied / by_round.sum()) if by_round.any() else None
    return atoms, dict(tokens=tokens, batches=batches, width=width, rank=rank, seconds=time.monotonic() - started,
                       gradient_energy_by_round=by_round.tolist(), gradient_tied_to_diagonal=ratio)


@torch.no_grad()
def calibrate_response(bank, examples, *, width, device, depth, seed, micro_batch, microbatch_tokens):
    """Retain one signed model-score row per batch and depth in fixed two-sided bases."""
    parts, widths = _parts_and_widths(bank, examples, depth, width, micro_batch, microbatch_tokens)
    started = time.monotonic()
    draws = torch.Generator(device=device).manual_seed(seed)
    random_ranges = torch.Generator(device=device).manual_seed(seed + 1)
    ranges = _empty_ranges(parts, widths, depth)
    rows = [{d: [] for d in READOUT_DEPTHS} for _ in parts]
    tokens = batches = 0
    with _calibration_mode(bank.backend):
        for batch, mask, count in _batches(bank, examples, device, micro_batch, microbatch_tokens):
            # Each batch contributes a fresh random projection to the input and output ranges.
            random_bases = _random_bases(parts, widths, random_ranges)
            with _probes(parts, random_bases, core=False) as probes:
                for _, gradients in _score_gradients(bank, batch, mask, probes, device, draws):
                    signs = torch.randint(2, (depth, max(widths)), generator=random_ranges, device=device)
                    _add_ranges(ranges, gradients, signs.float().mul_(2).sub_(1))
            tokens += count
            batches += 1
        if not tokens:
            raise ValueError("Loop response calibration requires labeled target tokens.")
        bases = [tuple(_orthogonal_range(side) for side in pair) for pair in ranges]
        del ranges, probes, gradients, random_bases

        # Use independent teacher draws to measure the cores in the selected ranges.
        # Each row shares its draws across projections and rounds.
        draws.manual_seed(seed + 2)
        scale = tokens ** -.5
        with _probes(parts, bases, core=True) as probes:
            for batch, mask, _ in _batches(bank, examples, device, micro_batch, microbatch_tokens):
                for readout, gradients in _score_gradients(bank, batch, mask, probes, device, draws, scale=scale):
                    flat = torch.cat([gradient.flatten() for gradient in gradients]).cpu()
                    for record, row, gradient in zip(
                        rows, flat.split([gradient.numel() for gradient in gradients]), gradients, strict=True
                    ):
                        record[readout].append(row.view(gradient.shape))

    snapshots = [
        {"left": left.cpu(), "right": right.cpu(),
         "cores": {readout: torch.stack(scores) for readout, scores in record.items()}}
        for (left, right), record in zip(bases, rows, strict=True)
    ]
    tensors = [tensor for item in snapshots for tensor in (item["left"], item["right"], *item["cores"].values())]
    if any(not torch.isfinite(tensor).all() for tensor in tensors):
        raise FloatingPointError("Loop response calibration produced nonfinite snapshots.")
    snapshot_bytes = sum(tensor.numel() * tensor.element_size() for tensor in tensors)
    return snapshots, dict(tokens=tokens, tokens_by_depth=dict.fromkeys(READOUT_DEPTHS, tokens),
                           batches=batches, width=width, snapshot_bytes=snapshot_bytes,
                           seconds=time.monotonic() - started)
