"""Ouro at fixed depth, with full gradients, FP32 masters and answer likelihoods."""

import math

import torch
import torch.nn.functional as F
from safetensors.torch import load_file, save_file

from looplora.backends import load_backend
from looplora.training import encode_pair, pack_examples, target_logits
from .common import ACTIVE, CONTEXT, DEPTHS, GATES, PARAMS, atomic, sha


def encoded(tokenizer, records):
    result = [encode_pair(tokenizer, r, CONTEXT) for r in records]
    if not result or any(x is None or len(x.ids) <= len(x.target_ids) for x in result):
        raise ValueError("Dropped example or empty prefix")
    return result


def load(depth, training=False):
    if depth not in (1, *DEPTHS) or torch.cuda.device_count() != 1:
        raise ValueError("Expose one assigned GPU and use a prespecified depth")
    backend = load_backend("ouro", "cuda", dtype=torch.bfloat16, checkpointing=training)
    model = backend.model
    if (model.config.total_ut_steps != 4 or len(model.model.layers) != 24
            or sum(p.numel() for p in model.parameters()) != PARAMS
            or any(p.dtype != torch.bfloat16 for p in model.parameters())):
        raise ValueError("Unexpected Ouro architecture, weight count or precision")
    model.config.total_ut_steps = model.model.total_ut_steps = depth
    # Only the independent exit gate lies outside the fixed-depth CE path.
    model.requires_grad_(training)
    model.train(training)
    return backend


@torch.no_grad()
def load_stage(backend, path):
    state = load_file(str(path), device="cpu")
    if any(v.dtype != torch.bfloat16 for v in state.values()):
        raise ValueError("Expected a whole BF16 model")
    backend.model.load_state_dict(state, strict=True)


@torch.no_grad()
def save_state(named, path):
    with atomic(path) as tmp:
        state = {k: v.detach().cpu().contiguous() for k, v in named.items()}
        save_file(state, str(tmp), metadata={"format": "pt"})
    return sha(path)


class FullSFT:
    """One optimizer step per 16 examples. Never round the continuing state to BF16."""

    def __init__(self, depth):
        self.depth = depth
        self.backend = load(depth, training=True)
        self.model = self.backend.model
        self.params = {k: v for k, v in self.model.named_parameters() if k not in GATES}
        self.inactive = {k: v for k, v in self.model.named_parameters() if k in GATES}
        if (set(self.inactive) != set(GATES) or sum(p.numel() for p in self.params.values()) != ACTIVE
                or not all(p.requires_grad for p in self.model.parameters())):
            raise ValueError("Unexpected trainable weights")
        self.master = {k: p.detach().float() for k, p in self.params.items()}
        self.optimizer = None

    @torch.no_grad()
    def restore(self, checkpoint):
        state = load_file(str(checkpoint), device="cpu")
        if state.keys() != self.master.keys():
            raise ValueError("Incomplete FP32 master checkpoint")
        for k, value in state.items():
            if value.dtype != torch.float32 or value.shape != self.master[k].shape:
                raise ValueError(f"Invalid master state for {k}")
            self.master[k].copy_(value)
        self.sync()

    @torch.no_grad()
    def sync(self):
        torch._foreach_copy_(list(self.params.values()), list(self.master.values()))

    def begin(self, rate):
        self.model.train()
        self.optimizer = torch.optim.AdamW(list(self.master.values()), lr=rate, weight_decay=0., fused=True)

    def end(self):
        self.optimizer = None
        self.model.eval()
        torch.cuda.empty_cache()

    def step(self, examples, micro=16, audit=False):
        if self.optimizer is None or not self.model.training or not 1 <= micro <= 16:
            raise ValueError("Expected a training phase with a valid microbatch")
        n = sum(len(e.target_ids) for e in examples)
        total = torch.zeros((), device="cuda")
        self.optimizer.zero_grad(set_to_none=True)
        for offset in range(0, len(examples), micro):
            batch = pack_examples(examples[offset:offset + micro], self.backend.tokenizer.pad_token_id, "cuda")
            logits, targets = target_logits(self.backend, batch, self.depth)
            loss = F.cross_entropy(logits.float(), targets, reduction="sum") / n
            total += loss.detach()
            loss.backward()
            del logits, targets, loss
            if any(p.grad is not None for p in self.inactive.values()):
                raise RuntimeError("Adaptive exit gate used during fixed-depth training")
            for name, p in self.params.items():
                if p.grad is None:
                    raise RuntimeError(f"Missing full-SFT gradient for {name}")
                master = self.master[name]
                if master.grad is None:
                    master.grad = p.grad.float()
                else:
                    master.grad.add_(p.grad)
                p.grad = None
        norm = torch.nn.utils.clip_grad_norm_(list(self.master.values()), 1., error_if_nonfinite=True)
        if not torch.isfinite(total):
            raise FloatingPointError("Nonfinite SFT loss")
        details = {}
        if audit:
            norms = torch.stack(torch._foreach_norm([p.grad for p in self.master.values()])).tolist()
            details["nonzero_gradients"] = sum(x > 0 for x in norms)
            details["gradient_tensors"] = len(norms)
            details["gradient_parameters"] = sum(p.grad.numel() for p in self.master.values())
            details["inactive"] = sorted(self.inactive)
            details["global_grad_after_clip"] = math.sqrt(sum(x*x for x in norms))
        self.optimizer.step()
        self.optimizer.zero_grad(set_to_none=True)
        self.sync()
        return float(total), float(norm), details

    @torch.no_grad()
    def check(self):
        norms = torch.stack(torch._foreach_norm(list(self.master.values())))
        if not torch.isfinite(norms).all():
            raise FloatingPointError("Nonfinite full-precision weights")
        return float(torch.linalg.vector_norm(norms))


@torch.inference_mode()
def teacher(backend, examples, depth, batch_size=16):
    """Per-example sums and counts in input order. Shift once, include EOS."""
    backend.model.eval()
    result = []
    for start in range(0, len(examples), batch_size):
        group = examples[start:start + batch_size]
        batch = pack_examples(group, backend.tokenizer.pad_token_id, "cuda")
        logits, targets = target_logits(backend, batch, depth)
        losses = F.cross_entropy(logits.float(), targets, reduction="none")
        sizes = [len(ex.target_ids) for ex in group]
        sums = torch.stack([v.double().sum() for v in losses.split(sizes)]).tolist()
        for nll, size in zip(sums, sizes, strict=True):
            if not math.isfinite(nll) or nll < 0:
                raise FloatingPointError("Nonfinite teacher-forced NLL")
            result.append((nll, size))
    return result
