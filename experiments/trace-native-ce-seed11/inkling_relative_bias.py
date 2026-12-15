"""Exact relative-bias indexing for uncached square Inkling attention."""

from contextlib import ExitStack, contextmanager
from unittest.mock import patch

import torch
import triton
import triton.language as tl


@triton.jit
def _shift(source, target, heads, length, columns, width, s0, s1, s2, s3,
           ADD_ZERO: tl.constexpr, TILE: tl.constexpr):
    row = tl.program_id(1)
    q = row % length
    h = (row // length) % heads
    b = (row // length) // heads
    x = tl.program_id(0) * TILE + tl.arange(0, TILE)
    y = q - x
    valid = (y >= 0) & (y < columns) & (x < width)
    value = tl.load(source + b * s0 + h * s1 + q * s2 + y * s3, mask=valid, other=0.)
    if ADD_ZERO:
        # gather_backward accumulates from positive zero, including for -0.
        bits = value.to(tl.int16, bitcast=True)
        value = tl.where(bits == -32768, 0, bits).to(tl.int16).to(tl.bfloat16, bitcast=True)
    tl.store(target + row * width + x, value, mask=x < width)


def shift(source, width, *, backward):
    b, heads, length, columns = source.shape
    if not source.is_cuda:
        q = torch.arange(length, device=source.device)[:, None]
        src = q - torch.arange(width, device=source.device)[None, :]
        gather = src.clamp(0, columns - 1).expand(b, heads, -1, -1)
        values = source.gather(-1, gather).masked_fill((src < 0) | (src >= columns), 0.)
        return values + 0. if backward else values
    if (source.dtype != torch.bfloat16 or min(source.shape) < 1 or b * heads * length > 65535
            or width > 2080 or columns > 2080 or source.numel() >= 2**31):
        raise ValueError("Unsupported native Inkling attention geometry.")
    output = source.new_empty(b, heads, length, width)
    tile = 256
    grid = triton.cdiv(width, tile), b * heads * length
    _shift[grid](source, output, heads, length, columns, width, *source.stride(), backward, tile)
    return output


class RelativeBias(torch.autograd.Function):
    @staticmethod
    def forward(ctx, table):
        ctx.extent = table.size(-1)
        return shift(table, table.size(-2), backward=False)

    @staticmethod
    def backward(ctx, grad):
        # At fixed query q each valid distance d has exactly one key, k = q - d.
        # All other entries in the reference scatter are masked zeros.
        return shift(grad, ctx.extent, backward=True)


@contextmanager
def bias_context(layers, modeling):
    """Limit the optimization to distances produced by the pinned cache-free model."""
    get_distance = modeling.get_relative_distance
    token = object()
    counts = {"optimized": 0, "fallback": 0}

    def mark(inputs_embeds, cache, is_sliding):
        result = get_distance(inputs_embeds, cache, is_sliding)
        if cache is None:
            result._native_square = token
        return result

    def wrap(layer):
        native = layer.forward

        def forward(hidden_states, relative_distance, position_ids):
            if getattr(relative_distance, "_native_square", None) is not token:
                counts["fallback"] += 1
                return native(hidden_states, relative_distance, position_ids)
            if relative_distance.shape != (hidden_states.size(1),) * 2:
                raise ValueError("Expected square relative distances.")
            states = layer.linear(hidden_states).view(*hidden_states.shape[:-1], layer.num_heads, -1)
            states = layer.norm(states, position_ids)
            logits = (states @ layer.proj).transpose(1, 2)
            if logits.size(-1) != layer.rel_extent:
                raise ValueError("The learned distance table has an unexpected extent.")
            counts["optimized"] += 1
            return RelativeBias.apply(logits)
        return forward

    with ExitStack() as stack:
        stack.enter_context(patch.object(modeling, "get_relative_distance", mark))
        for layer in layers:
            stack.enter_context(patch.object(layer, "forward", wrap(layer)))
        yield counts


@contextmanager
def optimized(backend, *, detach=True):
    from transformers.models.inkling2_loop import modeling_inkling2_loop as modeling

    model = backend.model
    layers = [layer.self_attn.relative_position_bias for layer in model.model.layers]
    if len(layers) != 24 or any(layer.rel_extent != 1024 or layer.num_heads != 24 for layer in layers):
        raise ValueError("Expected the pinned native Inkling relative position tables.")
    if not getattr(model, "_require_grads_hooks", None) or model.get_input_embeddings().weight.requires_grad:
        raise ValueError("Expected a frozen embedding with its original checkpointing hooks.")
    with bias_context(layers, modeling) as counts:
        if detach:
            model.disable_input_require_grads()
        try:
            yield counts
        finally:
            if detach:
                model.enable_input_require_grads()
