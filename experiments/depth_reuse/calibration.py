"""Per-reuse measurements on a committed Ouro model, with no trainable probes."""

import torch

from looplora.training import _autocast, microbatches, pack_examples, readout_losses


def moments(e, rows):
    """Return E[x xᵀ] per projection and reuse, averaging over nonpadding tokens."""
    return _collect(e, rows, backward=False)


def gradients(e, rows):
    """Return independent per-reuse weight gradients of the mean final answer CE."""
    return _collect(e, rows, backward=True)


@torch.inference_mode(False)
def _collect(e, rows, *, backward):
    backend, layers = e.backend, e.layers
    model = backend.model
    if e.depth != 4 or not layers or not rows or any(not row.ids for row in rows):
        raise ValueError("Expected four reuses, target projections and nonempty calibration rows")
    if any(p.requires_grad for p in model.parameters()) or any(
            getattr(layer, "input_factor", None) is not None for layer in layers.values()):
        raise ValueError("Calibration requires a committed, frozen model")
    if backward and any(not 0 < len(row.target_ids) < len(row.ids) for row in rows):
        raise ValueError("Each row needs a prompt and target tokens")
    count = sum(len(row.target_ids if backward else row.ids) for row in rows)
    device = next(model.parameters()).device
    sums = {}
    for name, layer in layers.items():
        width = layer.base.in_features
        height = layer.base.out_features if backward else width
        sums[name] = torch.zeros(e.depth, height, width, dtype=torch.float32, device=device)

    def observe(name):
        def forward(_layer, args, output):
            index = backend.step - 1
            if index != seen[name] or index >= e.depth:
                raise RuntimeError(f"Unexpected reuse {backend.step} of {name}")
            seen[name] += 1
            x = args[0].detach().flatten(0, 1)
            if not backward:
                x = x.index_select(0, valid).float()
                sums[name][index].addmm_(x.T, x)
                return

            # Start autograd at the first frozen outputs. Later outputs retain
            # their graph so earlier uses receive the entire recurrent adjoint.
            if not output.requires_grad:
                output.requires_grad_(True)

            def accumulate(dy):
                sums[name][index].addmm_(dy.flatten(0, 1).float().T, x.float())
                completed.add((name, index))

            output.register_hook(accumulate)
        return forward

    modes = [(m, m.training) for m in model.modules()]
    step, calls = backend.step, list(backend.calls)
    handles = []
    try:
        # Eval disables checkpoint replay, keeping one hook per actual use.
        model.eval()
        for name, layer in layers.items():
            handles.append(layer.register_forward_hook(observe(name)))
        # Bound saved activations for the uncheckpointed backward pass.
        for part in microbatches(rows, 4, 2048 if backward else 8192):
            batch = pack_examples(part, backend.tokenizer.pad_token_id, device)
            seen = dict.fromkeys(layers, 0)
            completed = set()
            with torch.set_grad_enabled(backward):
                with _autocast(e, device):
                    if backward:
                        loss, _ = readout_losses(backend, batch, e.depth, 0.)
                    else:
                        valid = batch.attention.flatten().nonzero(as_tuple=True)[0]
                        backend.hidden(batch.ids, batch.attention, e.depth)
                if any(n != e.depth for n in seen.values()):
                    raise RuntimeError("Missing projection reuse in forward")
                if backward:
                    (loss / count).backward()
                    if len(completed) != e.depth * len(layers):
                        raise RuntimeError("Missing projection reuse in backward")
    finally:
        for handle in handles:
            handle.remove()
        for module, training in modes:
            module.training = training
        backend.step, backend.calls[:] = step, calls

    if not torch.stack([torch.isfinite(value).all() for value in sums.values()]).all():
        raise FloatingPointError("Nonfinite calibration statistic")
    return {name: (value if backward else value.div_(count)).cpu() for name, value in sums.items()}
