"""TP1 eager execution. Temporary lag state lives only inside one packed model call."""
from functools import partial
import os
from unittest.mock import patch

import torch

from .runtime import Branch, validate_factors


def engine_for(cfg, tasks):
    from looplora.vllm_backend import VLLMBackend, VLLM_WORKER_ENV
    os.environ.update(VLLM_WORKER_ENV)
    if cfg.model == "ouro":
        import vllm
        with patch.object(vllm, "LLM", partial(vllm.LLM, enforce_eager=True)):
            return VLLMBackend(cfg, cfg.train_depth, tasks)
    if cfg.model == "inkling":
        from looplora.inkling_vllm import InklingVLLM
        return InklingVLLM(cfg, cfg.train_depth, tasks)
    raise ValueError(cfg.model)


class _Pair:
    def __init__(self, weight, q, v, depth, kind, seed, index, rank):
        self.depth, self.widths = depth, (q, v, v)
        self.layers = {f"core.{index}.{name}": Branch(
            weight.shape[1], width, rank, kind, seed * 1009 + 2*index + slot, weight.device
        ).requires_grad_(False).to(weight.dtype)
                       for slot, (name, width) in enumerate((("q_proj", q), ("v_proj", v)))}
        self.q, self.v = self.layers.values()
        self.index = 0
        self.calls = self.tokens = 0
        self.qz = self.vz = None
        self.pending = False

    def _start(self, index):
        if self.index != index or self.pending:
            raise RuntimeError(f"Unexpected loop index {index}, expected {self.index}.")
        self.pending = True

    def ouro_pass(self, attention, args, kwargs):
        self._start(kwargs["current_ut"] if "current_ut" in kwargs else args[2])

    def inkling_pass(self, attention, args, kwargs):
        self._start(kwargs["pass_idx"] if "pass_idx" in kwargs else args[6])

    def _add(self, xq, xv, q, v):
        if not self.pending or xq.shape[:-1] != xv.shape[:-1]:
            raise RuntimeError("Unaligned current Q/V token batch.")
        dq, self.qz = self.q.forward(xq, self.qz)
        dv, self.vz = self.v.forward(xv, self.vz)
        q.add_(dq)
        v.add_(dv)
        self.pending = False
        self.index = (self.index + 1) % self.depth
        if self.index == 0:
            self.calls += 1
            self.tokens += xq.numel() // xq.size(-1)
            self.qz = self.vz = None

    def ouro_qkv(self, module, args, output):
        q, _, v = output[0].split(self.widths, dim=-1)
        self._add(args[0], args[0], q, v)

    def inkling_project(self, x_q, x_k, x_v, *, project):
        # Inkling reads qkvr.weight directly. x_q and x_v need not agree.
        outputs = project(x_q, x_k, x_v)
        self._add(x_q, x_v, outputs[0], outputs[5])
        return outputs


class Worker:
    def __init__(self, worker, model, depth, kind, seed, rank):
        self.kind, self.seed, self.rank = kind, seed, rank
        self.pairs, self.layers = [], {}
        if kind == "single":
            return
        if model == "ouro":
            indices, d = range(len(worker.model.layers)), worker.model.total_ut_steps
        elif model == "inkling":
            indices, d = worker.text_config.loop_core_layers, worker.text_config.num_loop_passes
        else:
            raise ValueError(model)
        if d != depth:
            raise ValueError("Wrong native depth.")
        for i in indices:
            layer = worker.model.layers[i]
            if model == "ouro":
                attn = layer.self_attn
                pair = _Pair(attn.qkv_proj.weight, attn.q_size, attn.kv_size, d, kind, seed, i, rank)
                attn.register_forward_pre_hook(pair.ouro_pass, with_kwargs=True)
                attn.qkv_proj.register_forward_hook(pair.ouro_qkv)
            else:
                attn = layer.attn
                pair = _Pair(attn.qkvr.weight, attn.split_sizes[0], attn.split_sizes[5], d, kind, seed, i, rank)
                attn.register_forward_pre_hook(pair.inkling_pass, with_kwargs=True)
                attn._project = partial(pair.inkling_project, project=attn._project)
            self.pairs.append(pair)
            self.layers.update(pair.layers)

    @torch.inference_mode()
    def load(self, record):
        self.check(require=False)
        if (record["kind"], record["seed"], record["rank"]) != (self.kind, self.seed, self.rank):
            raise ValueError("Unexpected adapter configuration.")
        validate_factors(record["layers"], self.layers)
        for name, layer in self.layers.items():
            layer.load_state_dict(record["layers"][name], strict=True)
        for name, layer in self.layers.items():
            for k, v in layer.named_parameters():
                if not torch.equal(v.cpu(), record["layers"][name][k].cpu().to(v.dtype)):
                    raise ValueError(f"Worker projection mismatch at {name}/{k}.")

    def check(self, *, require=True):
        if not self.pairs:
            return {}
        if any(p.index or p.pending or p.qz is not None or p.vz is not None for p in self.pairs):
            raise RuntimeError("Unfinished Q/V cache before the next model call.")
        calls, tokens = self.pairs[0].calls, self.pairs[0].tokens
        if ((require and not calls) or any((p.calls, p.tokens) != (calls, tokens) for p in self.pairs)):
            raise RuntimeError("Missing, duplicated or unbalanced Q/V projection calls.")
        for p in self.pairs:
            p.calls = p.tokens = 0
        return dict(forwards=calls, tokens=tokens, projections=2*len(self.pairs))


def attach(engine, cfg, kind, rank):
    runner = engine.engine.llm_engine.model_executor.driver_worker.worker.model_runner
    return runner, Worker(runner.get_model(), cfg.model, cfg.train_depth, kind, cfg.seed, rank)
