"""Matched input-side memory at an archived state of shared-weight InfLoRA."""

import torch
from torch.nn import functional as F

from looplora.inflora import Subspace
from looplora.spectral_fisher import _score_gradients


def paired_probe_rows(gradient):
    """Return rows for the loop-diagonal and tied input Grams from one backward."""
    gradient = gradient.double()
    return gradient.flatten(0, 1), gradient.sum(dim=0)


@torch.no_grad()
def shared_readout_covariances(bank, examples, *, device, micro_batch, width, seed):
    """Accumulate the two history metrics with paired draws at depths 2 and 4."""
    from looplora.training import pack_examples

    if bank.method.adapter != "inflora" or not examples or min(width, micro_batch) < 1:
        raise ValueError("Expected static InfLoRA, examples, and positive probe and batch sizes.")
    bank.backend.model.eval()
    bank.set_folded(True)
    layers = bank.inflora_projections
    generator = torch.Generator(device=device).manual_seed(seed)
    sums = {name: tuple(layer.base.weight.new_zeros((layer.base.in_features,) * 2, dtype=torch.float64)
                        for _ in range(2)) for name, layer in layers.items()}
    probes = {}
    tokens = {2: 0, 4: 0}

    def add_probe(name):
        def hook(_layer, args, output):
            signs, weights = probes[name]
            x = args[0]
            index = bank.current_step() - 1
            return output + F.linear(F.linear(x, weights[index].to(x.dtype)), signs.to(x.dtype))
        return hook

    handles = [layer.register_forward_hook(add_probe(name)) for name, layer in layers.items()]
    try:
        for start in range(0, len(examples), micro_batch):
            batch = pack_examples(examples[start:start + micro_batch], bank.backend.tokenizer.pad_token_id, device)
            for depth in tokens:
                for name, layer in layers.items():
                    signs = torch.randint(0, 2, (layer.base.out_features, width), device=device, generator=generator)
                    signs = signs.float().mul_(2).sub_(1)
                    weights = layer.base.weight.new_zeros((depth, width, layer.base.in_features),
                                                          dtype=torch.float32, requires_grad=True)
                    probes[name] = signs, weights
                grads, count = _score_gradients(bank, batch, [probes[name][1] for name in layers],
                                                device=device, depth=depth, generator=generator)
                if not count:
                    continue
                for name, grad in zip(layers, grads, strict=True):
                    for gram, rows in zip(sums[name], paired_probe_rows(grad), strict=True):
                        gram.addmm_(rows.T, rows)
                tokens[depth] += count
    finally:
        for handle in handles:
            handle.remove()
        bank.set_folded(False)

    if not tokens[2] or tokens[2] != tokens[4]:
        raise ValueError("History calibration requires matching nonempty target tokens at both depths.")
    for pair in sums.values():
        for gram in pair:
            gram.div_(len(tokens) * width * tokens[2])
    return sums, tokens


def protected_dimension(memory):
    width, count = memory.vectors.shape
    return count if memory.mode == "remove" else width - count


def _eigenspace(cov, width):
    if cov.shape != (width, width) or not torch.isfinite(cov).all():
        raise ValueError("Expected a finite covariance in the history input coordinates.")
    cov = cov.double()
    values, vectors = torch.linalg.eigh(0.5 * (cov + cov.T))
    support = int((values > max(0., float(values[-1])) * 1e-8).sum())
    return vectors, support


def _memory(vectors, count):
    width = len(vectors)
    if count > width // 2:
        return Subspace(vectors[:, :width - count].contiguous(), "retain")
    return Subspace(vectors[:, -count:].contiguous(), "remove")


@torch.no_grad()
def select_matched_memories(original, activation, diag, tied, *, reserve):
    """Choose comparable protection ranks and preserve the archived control if supported."""
    width = original.vectors.shape[0]
    target = protected_dimension(original)
    diag_vectors, diag_support = _eigenspace(diag, width)
    tied_vectors, tied_support = _eigenspace(tied, width)
    count = min(target, diag_support, tied_support, width - reserve)
    if count < 1:
        raise ValueError("The paired history metrics have insufficient numerical support.")
    activation_memory = original
    if count < target:
        activation_vectors, activation_support = _eigenspace(activation, width)
        count = min(count, activation_support)
        if count < 1:
            raise ValueError("The activation covariance has insufficient numerical support.")
        activation_memory = _memory(activation_vectors, count)
    return {
        "activation": activation_memory, "diag": _memory(diag_vectors, count), "tied": _memory(tied_vectors, count),
    }, {"target": target, "protected": count, "diag_support": diag_support, "tied_support": tied_support}
