"""Forward-mode directional derivatives of native terminal logits on the reference branch."""

from contextlib import contextmanager, ExitStack
from importlib import import_module
from unittest.mock import patch

import numpy as np
import torch
from torch.autograd import forward_ad as fw
from torch.nn import functional as F

from looplora.inkling import InklingBackend
from .evaluate import linears, signed

SDPA = F.scaled_dot_product_attention


def dot4(x, y):
    if x.is_cuda and x.dtype == y.dtype == torch.bfloat16:
        z = torch.bmm(x.flatten(0, 1), y.flatten(0, 1), out_dtype=torch.float32)
        return z.unflatten(0, x.shape[:2])
    return x @ y


def sdpa(query, key, value, attn_mask=None, dropout_p=0., is_causal=False, *, scale=None, enable_gqa=False):
    """Preserve the selected SDPA kernel for the primal, expand softmax only for its JVP."""
    if dropout_p or query.ndim != 4:
        raise ValueError("Only deterministic 4D attention is supported.")
    q, dq = fw.unpack_dual(query)
    k, dk = fw.unpack_dual(key)
    v, dv = fw.unpack_dual(value)
    out = SDPA(q, k, v, attn_mask=attn_mask, dropout_p=0., is_causal=is_causal, scale=scale, enable_gqa=enable_gqa)
    if dq is None and dk is None and dv is None:
        return out
    if enable_gqa and k.size(1) != q.size(1):
        repeat = q.size(1)//k.size(1)
        k, dk, v, dv = (None if x is None else x.repeat_interleave(repeat, 1) for x in (k, dk, v, dv))
    scale = q.size(-1) ** -0.5 if scale is None else scale
    score = dot4(q, k.mT).mul_(scale)
    if is_causal:
        if attn_mask is not None:
            raise ValueError("Cannot combine causal and explicit masks.")
        attn_mask = torch.ones(q.size(-2), k.size(-2), device=q.device, dtype=torch.bool).tril_()
    if attn_mask is not None:
        if attn_mask.dtype == torch.bool:
            score.masked_fill_(~attn_mask, float("-inf"))
        else:
            score.add_(attn_mask)
    p = score.softmax(-1).nan_to_num_(nan=0.)
    del score
    da = torch.zeros_like(p) if dq is None else dot4(dq, k.mT)
    if dk is not None:
        da.add_(dot4(q, dk.mT))
    da.mul_(scale)
    da.sub_((p * da).sum(-1, keepdim=True)).mul_(p)
    dy = da @ v.to(da.dtype)
    if dv is not None:
        dy.add_(p @ dv.to(p.dtype))
    return fw.make_dual(out, dy.to(out.dtype))


def linear_rule(operation, x, *args, **kwargs):
    """For frozen expert weights or an index shift, apply the exact same map to the tangent."""
    u, v = fw.unpack_dual(x)
    out = operation(u, *args, **kwargs)
    if v is None:
        return out
    return fw.make_dual(out, operation(v, *args, **kwargs))


@contextmanager
def enable_rules(be):
    with ExitStack() as stack:
        if isinstance(be, InklingBackend):
            from transformers.integrations import moe
            bias = import_module("experiments.trace-native-ce-seed11.inkling_relative_bias")
            dense = moe._grouped_mm
            shift = bias.RelativeBias.apply
            stack.enter_context(patch.object(
                moe, "_grouped_mm", lambda input, weight, offs: linear_rule(dense, input, weight, offs)))
            stack.enter_context(patch.object(
                bias.RelativeBias, "apply", lambda x: linear_rule(shift, x)))
        else:
            stack.enter_context(patch.object(F, "scaled_dot_product_attention", sdpa))
        yield


@contextmanager
def inject(be, delta, steps, *, eps=None):
    """One coherent model-level perturbation across all layers in the requested calls."""
    layers = linears(be)
    if layers.keys() != delta.keys() or not steps:
        raise ValueError("Invalid direction manifest.")
    paths = []
    handles = []

    def perturb(key):
        history = []
        paths.append(history)

        def hook(_, args, out):
            step = be.step
            if step != len(history) % len(steps) + 1:
                raise ValueError("Incorrect tangent injection order.")
            history.append(step)
            strength = steps[step - 1]
            if not strength:
                return out
            if eps is not None:
                return out + (strength * eps) * F.linear(args[0], delta[key])
            x = fw.unpack_dual(args[0]).primal
            w = delta[key]
            added = F.linear(x.to(w.dtype), w).to(out.dtype) * strength
            y, dy = fw.unpack_dual(out)
            return fw.make_dual(y, added if dy is None else dy + added)
        return hook
    try:
        for key, layer in layers.items():
            handles.append(layer.register_forward_hook(perturb(key)))
        yield
        if (not paths[0] or len(paths[0]) % len(steps) or any(item != paths[0] for item in paths)):
            raise ValueError("Incomplete perturbation.")
    finally:
        for h in handles:
            h.remove()


@torch.no_grad()
def derivative(be, plan, reference, delta, steps):
    tangent = torch.empty_like(reference)
    primal = torch.empty_like(reference)
    with enable_rules(be), inject(be, delta, steps):
        for batch, i, j, dest in plan.groups:
            with fw.dual_level():
                value = be.hidden(batch.ids, batch.attention, len(steps))
                state, direction = fw.unpack_dual(value)
                if direction is None:
                    raise ValueError("Lost tangent inside the recurrent model.")
                primal[dest] = state[i, j]
                tangent[dest] = direction[i, j]
            del value, state, direction
    if not torch.equal(primal, reference):
        raise ValueError(f"JVP changed native states at {int((primal != reference).sum())} coordinates.")
    if not torch.isfinite(tangent).all():
        raise ValueError("Nonfinite JVP.")
    return tangent


def gram(logits, v):
    if logits.ndim != 2 or v.ndim != 3 or v.shape[::2] != logits.shape:
        raise ValueError("Expected [positions, calls, vocabulary] derivatives.")
    p = logits.double().softmax(-1)[:, None]
    z = v.double()
    centered = z - (z * p).sum(-1, keepdim=True)
    return (centered * p) @ centered.mT


@torch.no_grad()
def projected(be, h, v):
    with fw.dual_level():
        z, dz = fw.unpack_dual(be.project(fw.make_dual(h, v)))
    if dz is None:
        raise ValueError("Missing readout derivative.")
    return z, dz


@torch.no_grad()
def measure(be, plan, reference, tangents, chunk=64):
    if any(v.shape != reference.shape for v in tangents) or reference.shape[0] != plan.count:
        raise ValueError("Different answer tables.")
    blocks = []
    for i in range(0, plan.count, chunk):
        h = reference[i:i+chunk]
        vectors = []
        for v in tangents:
            logits, direction = projected(be, h, v[i:i+chunk])
            vectors.append(direction)
        blocks.append(gram(logits, torch.stack(vectors, 1)))
        del logits, vectors, direction
    values = torch.cat(blocks).cpu().numpy()
    offsets = np.cumsum([0, *plan.lengths[:-1]])
    sums = np.add.reduceat(values, offsets, axis=0)
    return torch.from_numpy(sums / np.array(plan.lengths)[:, None, None])


def validate(values):
    if values.ndim != 3 or values.size(1) != values.size(2) or values.size(1) not in (3, 4):
        raise ValueError("Expected one native-depth Gram per question.")
    k = values.detach().cpu().double()
    diag = k.diagonal(dim1=-2, dim2=-1).sum(1)
    if (not torch.isfinite(k).all() or not torch.allclose(k, k.mT, rtol=1e-11, atol=1e-12)
            or (torch.linalg.eigvalsh(k)[:, 0] < -1.e-11*diag.abs().clamp_min(1.)).any()):
        raise ValueError("Invalid terminal covariance Gram.")
    signs = torch.tensor(signed(k.size(1)), dtype=torch.float64)
    sign_average = ((signs @ k) * signs).sum(-1).mean(1)
    error = float(((sign_average-diag).abs()/diag.abs().clamp_min(1.e-14)).max())
    if error > 1.e-10:
        raise ValueError("Independent-sign expectation failed.")
    s = float(diag.mean())
    j = float(k.sum((1, 2)).mean())
    if s > 1e-12 and not -1e-10 < j/s < k.size(1) + 1e-10:
        raise ValueError("Impossible pooled cross-term ratio.")
    return dict(S=s, J=j, X=j-s, rho=j/s if s > 1e-12 else None, sign_error=error)
