"""Frozen rank-eight Q/V corrections on vLLM's flat token batch."""

from functools import partial
from math import isfinite

import torch
from torch import nn

from .mechanism import action


def require_fp32():
    if torch.get_float32_matmul_precision() != "highest" or torch.is_autocast_enabled():
        raise RuntimeError("Probe operations require full FP32 matmuls without autocast.")


class Branch(nn.Module):
    """One projection's previous pass, local to a single model forward.

    Native TP1 loops visit the same flat rows (including any graph padding)
    in the same order on every pass. Drop the last z before the scheduler can
    change the batch. Full CUDA graphs capture all passes and their temporary
    tensors together, with only the factors and gains updated between replays.
    """

    def __init__(self, inputs, outputs, depth, device, capture):
        super().__init__()
        self.depth, self.capture = depth, capture
        self.index, self.last = 0, None
        self.enabled, self.first = False, False
        for key, shape in (("a", (8, inputs)), ("b", (outputs, 8)), ("r", (8, 8)), ("gain", (2,))):
            self.register_buffer(
                key, torch.zeros(shape, device=device, dtype=torch.float32), persistent=False
            )

    def forward(self, index, x, out):
        if not self.capture and not self.enabled:
            return out
        if index != self.index or (index and len(x) != len(self.last)):
            raise RuntimeError("Unexpected loop order or flat token count.")
        # Graphs always include the first-pass branch, gated by gain[0].
        state = self.a, self.b, self.r, self.capture or self.first
        result, z = action(x, out, state, self.last, self.gain[0 if index == 0 else 1])
        self.index = (index + 1) % self.depth
        self.last = z if self.index else None
        return result


@torch.inference_mode()
def replace(worker, probe, alpha):
    """Validate every target before changing any graph-visible tensor."""
    if not isfinite(alpha) or (probe is None and alpha != 0.0):
        raise ValueError("Expected a finite scale and a probe for nonzero scales.")
    if probe is not None and probe.keys() != worker.probes.keys():
        raise ValueError("Probe and native Q/V targets differ.")
    for name, branch in worker.probes.items():
        if branch.index:
            raise RuntimeError("Incomplete forward at probe switch.")
        if probe is not None:
            a, b, r, first = probe[name]
            for src, dst in ((a, branch.a), (b, branch.b), (r, branch.r)):
                if (
                    src.shape != dst.shape
                    or src.dtype != torch.float32
                    or src.device.type != "cpu"
                    or not torch.isfinite(src).all()
                    or type(first) is not bool
                ):
                    raise ValueError(f"Invalid frozen FP32 factors for {name}.")
    for name, branch in worker.probes.items():
        branch.enabled = alpha != 0.0
        if not branch.enabled:
            for buf in branch.buffers():
                buf.zero_()
            branch.first = False
        else:
            a, b, r, branch.first = probe[name]
            branch.a.copy_(a)
            branch.b.copy_(b)
            branch.r.copy_(r)
            branch.gain[0] = alpha if branch.first else 0.0
            branch.gain[1] = alpha


class _Pair(nn.Module):
    def __init__(self, weight, q_size, v_size, depth, capture):
        super().__init__()
        self.q = Branch(weight.shape[1], q_size, depth, weight.device, capture)
        self.v = Branch(weight.shape[1], v_size, depth, weight.device, capture)

    def ouro_pass(self, attention, args, kwargs):
        self.index = kwargs["current_ut"]

    def ouro_qkv(self, projection, args, output):
        # The native call splits these views immediately before rotary.
        packed, _ = output
        q, _, v = packed.split((len(self.q.b), len(self.v.b), len(self.v.b)), dim=-1)
        q.copy_(self.q(self.index, args[0], q))
        v.copy_(self.v(self.index, args[0], v))

    def inkling_pass(self, attention, args, kwargs):
        # Local first-pass calls use a keyword. Full attention and later
        # passes pass the loop index as the seventh positional argument.
        self.index = kwargs["pass_idx"] if "pass_idx" in kwargs else args[6]

    def inkling_project(self, x_q, x_k, x_v, *, project):
        # Inkling directly reads qkvr.weight. The native helper chooses
        # fused or separate GEMMs and returns [q, rel, gate, sinks, k, v].
        outputs = project(x_q, x_k, x_v)
        outputs[0].copy_(self.q(self.index, x_q, outputs[0]))
        outputs[5].copy_(self.v(self.index, x_v, outputs[5]))
        return outputs


def install(worker, model):
    """Attach once before graph capture (Ouro) or on the eager worker (Inkling)."""
    require_fp32()
    if hasattr(worker, "probes"):
        raise RuntimeError("Probe already installed.")
    if model == "ouro":
        core, depth = range(len(worker.model.layers)), worker.model.total_ut_steps
    elif model == "inkling":
        core, depth = worker.text_config.loop_core_layers, worker.text_config.num_loop_passes
    else:
        raise ValueError(model)
    worker.probes = {}
    for i in core:
        layer = worker.model.layers[i]
        if model == "ouro":
            attn = layer.self_attn
            pair = _Pair(attn.qkv_proj.weight, attn.q_size, attn.kv_size, depth, True)
            attn.register_forward_pre_hook(pair.ouro_pass, with_kwargs=True)
            attn.qkv_proj.register_forward_hook(pair.ouro_qkv)
        else:
            attn = layer.attn
            pair = _Pair(attn.qkvr.weight, attn.split_sizes[0], attn.split_sizes[5], depth, False)
            attn.register_forward_pre_hook(pair.inkling_pass, with_kwargs=True)
            attn._project = partial(pair.inkling_project, project=attn._project)
        attn.probe = pair
        worker.probes[f"core.{i}.q_proj"] = pair.q
        worker.probes[f"core.{i}.v_proj"] = pair.v
