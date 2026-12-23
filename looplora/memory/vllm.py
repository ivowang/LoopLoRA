"""Request-aware working memory for the pinned single-process vLLM engines."""

from collections import deque
from functools import partial
import os
from unittest.mock import patch

import numpy as np
import torch

from .controller import LoopMemory


class RequestMemory:
    """Resolve per-request controls after the runner has decided the physical token layout."""

    def __init__(self, depth):
        self.depth = depth
        self.pending = self.memory = None

    def configure(self, prompts, controls):
        if self.pending is not None or self.memory is not None:
            raise RuntimeError("Unfinished vLLM forward.")
        if len(prompts) != len(controls) or controls.ndim != 2 or not prompts:
            raise ValueError("Expected one vector for each prompt.")
        self.lookup = {}
        self.controls = controls
        self.lengths = torch.tensor(list(map(len, prompts)), device=controls.device)
        self.requests, self.registered = {}, {}
        self.count = len(prompts)
        self.forwards = self.consumed = 0
        self.active = torch.zeros((), device=controls.device, dtype=torch.int64)
        self.boundaries = torch.zeros(len(prompts), device=controls.device, dtype=torch.int32)
        for index, prompt in enumerate(prompts):
            slots = self.lookup.setdefault(tuple(prompt), deque())
            if slots and not torch.equal(controls[slots[0]], controls[index]):
                raise ValueError("Identical prompts require identical controls.")
            slots.append(index)

    def register(self, request, prompt):
        slots = self.lookup.get(tuple(prompt))
        if request in self.requests:
            if slots is not self.registered[request]:
                raise ValueError("Request ID reused with different token IDs.")
            return
        if not slots:
            raise ValueError("vLLM prompt tokens do not match the frozen keys.")
        self.registered[request] = slots
        self.requests[request] = slots.popleft()

    def prepare(self, requests, offsets):
        if self.pending is not None or self.memory is not None:
            raise RuntimeError("No forward following input scheduling.")
        if any(req not in self.requests for req in requests):
            raise RuntimeError("Unknown vLLM request.")
        starts = offsets[:len(requests) + 1]
        sizes = np.diff(starts)
        if len(sizes) != len(requests) or starts[0] != 0 or np.any(sizes < 1):
            raise ValueError("Invalid vLLM token layout.")
        rows = np.repeat([self.requests[r] for r in requests], sizes)
        self.pending = torch.from_numpy(rows).to(self.controls.device, non_blocking=True)

    def begin(self, positions):
        if self.pending is None or self.memory is not None or positions.ndim != 1:
            raise RuntimeError("No matching vLLM token layout.")
        rows, self.pending = self.pending, None
        n = len(rows)
        if n > len(positions):
            raise ValueError("Scheduled token count exceeds model input.")
        if n < len(positions):
            rows = torch.nn.functional.pad(rows, (0, len(positions) - n))
        last_prompt = self.lengths.index_select(0, rows) - 1
        active = positions >= last_prompt
        active[n:] = False
        self.boundaries.index_add_(0, rows, (active & (last_prompt == positions)).int())
        self.active.add_(active.sum())
        self.memory = LoopMemory(self.controls.index_select(0, rows), active, self.depth - 1)
        self.forwards += 1
        self.consumed += n
        self.sites = 0

    def finish(self):
        self.memory.check()
        self.memory = None

    def validate(self):
        active = int(self.active)
        reached = int((self.boundaries > 0).sum())
        if (self.memory is not None or self.pending is not None or len(self.requests) != self.count
                or active < self.count or reached != self.count):
            raise RuntimeError("Incomplete working memory dispatch.")
        return {"requests": len(self.requests), "reached": reached, "forwards": self.forwards, "active_tokens": active,
                "scheduled_tokens": self.consumed}


def _attach_ouro(runner, core, router):
    original = runner._prepare_inputs

    def prepare(*args, **kwargs):
        result = original(*args, **kwargs)
        ids = runner.input_batch.req_ids
        for rid in ids:
            if rid not in router.requests:
                router.register(rid, runner.requests[rid].prompt_token_ids)
        router.prepare(ids, runner.query_start_loc.np)
        return result

    def norm(_module, _args, output):
        router.sites += 1
        if router.sites == router.depth:
            return output
        hidden, residual = output
        return router.memory.write(hidden), residual

    runner._prepare_inputs = prepare
    core.norm.register_forward_hook(norm)


def _attach_inkling(runner, core, router):
    add_requests = runner.add_requests
    prepare_inputs = runner.prepare_inputs
    run_layer = core._run_layer

    def register(scheduler_output):
        result = add_requests(scheduler_output)
        for data in scheduler_output.scheduled_new_reqs:
            router.register(data.req_id, data.prompt_token_ids)
        return result

    def prepare(*args, **kwargs):
        batch = prepare_inputs(*args, **kwargs)
        router.prepare(batch.req_ids, batch.query_start_loc_np)
        return batch

    def layer(i, pass_idx, stack, num_blocks, inputs, bank, *args, **kwargs):
        # Each pass clones the previous pass's message bank. Only its final
        # partial corresponds to HF previous_hidden_states. Adjust it once.
        if pass_idx and i == core.loop_core.start:
            if bank.shape[0] != 2 or pass_idx != router.sites + 1:
                raise RuntimeError("Unexpected Inkling message bank or pass number.")
            bank[-1].copy_(router.memory.write(bank[-1]))
            router.sites += 1
        return run_layer(i, pass_idx, stack, num_blocks, inputs, bank, *args, **kwargs)

    runner.add_requests = register
    runner.prepare_inputs = prepare
    core._run_layer = layer


def attach(runner, name, depth):
    model = runner.get_model()
    router = RequestMemory(depth)

    def before(_module, args, kwargs):
        router.begin(kwargs["positions"])

    def after(_module, _args, _output):
        if router.sites != (depth if name == "ouro" else depth - 1):
            raise RuntimeError("Missing native loop boundary in vLLM.")
        router.finish()

    model.register_forward_pre_hook(before, with_kwargs=True)
    model.register_forward_hook(after)
    if name == "ouro":
        _attach_ouro(runner, model.model, router)
    elif name == "inkling":
        _attach_inkling(runner, model.model, router)
    else:
        raise ValueError("Unknown model.")
    return router


def build_engine(config, tasks):
    from looplora.vllm_backend import VLLMBackend, VLLM_WORKER_ENV
    os.environ.update(VLLM_WORKER_ENV)
    if config.model == "ouro":
        import vllm
        # Keep the historical backbone evaluator unchanged. This experiment needs
        # a Python control lookup on every step, so don't capture that work.
        with patch.object(vllm, "LLM", partial(vllm.LLM, enforce_eager=True)):
            engine = VLLMBackend(config, config.train_depth, tasks)
    else:
        from looplora.inkling_vllm import InklingVLLM
        engine = InklingVLLM(config, config.train_depth, tasks)
    runner = engine.engine.llm_engine.model_executor.driver_worker.worker.model_runner
    return engine, attach(runner, config.model, config.train_depth)

