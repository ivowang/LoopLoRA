"""Fixed-depth offline vLLM generation from the existing Ouro stage checkpoints."""

from functools import partial
from importlib.metadata import PackageNotFoundError, version
import os
import time

import torch
from torch import nn

from looplora.adapters import Basis
from looplora.backends import ouro_snapshot
from looplora.inflora_layer import InfLoRALinear
from looplora.inflora_residual import ResidualInfLoRALinear
from looplora.run import EVAL_TOKENS, event
from looplora.training import METHODS, make_adapter, prompt_ids


VLLM_VERSION = "0.18.0"
LOOP_ARCHITECTURE = "LoopLoRAOuroForCausalLM"
VLLM_WORKER_ENV = {
    "VLLM_ENABLE_V1_MULTIPROCESSING": "0",
    "VLLM_FLOAT32_MATMUL_PRECISION": "highest",
    "VLLM_BATCH_INVARIANT": "0",
}


def length_sorted_batches(inputs, batch_size):
    ordered = sorted(range(len(inputs)), key=lambda index: len(inputs[index]), reverse=True)
    for start in range(0, len(ordered), batch_size):
        yield ordered[start:start + batch_size]


def loop_correction_rank(config, tasks):
    method = METHODS[config.method]
    rank = {"inflora_residual": config.residual_rank, "spectral": config.rank,
            "loop_response": config.rank, "incremental_lora": config.rank}.get(method.adapter, 0)
    if method.adapter == "spectral" and method.spectral_routing == "fixed" and config.spectral_gamma == 1.:
        rank //= config.train_depth
    return rank * tasks


@torch.inference_mode()
def projection_state(weight, state, method, basis, depth):
    """Use the same fold as Transformers, with depth-indexed low-rank corrections."""
    out_features, in_features = weight.shape
    base = nn.Linear(in_features, out_features, bias=False, device="meta", dtype=weight.dtype)
    base.weight = nn.Parameter(weight, requires_grad=False)
    layer = make_adapter(base, method, basis, lambda: 1)
    if isinstance(layer, InfLoRALinear):
        layer.restore(state)
        shared = weight if layer.merged_weight is None else layer.merged_weight
        factors = ()
        if isinstance(layer, ResidualInfLoRALinear) and layer.history_input is not None:
            factors = tuple((layer.history_input, output) for output in layer.history_output)
    else:
        part = layer.parts["all"]
        if method.uses_shared_fisher:
            part.restore(state["all"], load_history=False)
        else:
            part.restore(state["all"])
        layer.set_folded(True)
        shared = weight if layer._merged_base is None else layer._merged_base
        factors = (part._folded or ()) if method.basis == "independent" else ()
    return shared, (factors + (None,) * depth)[:depth]


@torch.inference_mode()
def copy_loop_factors(inputs, outputs, corrections):
    for a, b, correction in zip(inputs, outputs, corrections, strict=True):
        if correction is not None:
            down, up = correction
            rank = down.shape[0]
            if rank > a.shape[0] or down.shape != (rank, a.shape[-1]) or up.shape != (b.shape[0], rank):
                raise ValueError("Checkpoint correction does not fit the vLLM loop projection.")
        a.zero_()
        b.zero_()
        if correction is not None:
            a[:rank].copy_(down)
            b[:, :rank].copy_(up)


@torch.inference_mode()
def _restore_worker(model, *, weights, bank, config, depth):
    from safetensors import safe_open

    method = METHODS[config.method]
    basis = Basis(method.basis, config.train_depth, config.half_life,
                  "zero" if method.adapter == "spectral" else config.continuation)
    layers = model.model.layers
    if model.model.total_ut_steps != depth:
        raise ValueError("Ouro worker runs at a different loop depth.")
    expected = {f"core.{i}.{target}" for i in range(len(layers)) for target in ("q_proj", "v_proj")}
    if set(bank) != expected:
        raise ValueError("Checkpoint contains a different Ouro target projection manifest.")
    with safe_open(weights, framework="pt", device="cpu") as original:
        for i, layer in enumerate(layers):
            attention = layer.self_attn
            weight = attention.qkv_proj.weight
            q, _, v = weight.split((attention.q_size, attention.kv_size, attention.kv_size), dim=0)
            for target, destination in (("q_proj", q), ("v_proj", v)):
                name = f"model.layers.{i}.self_attn.{target}.weight"
                base = original.get_tensor(name).to(destination)
                shared, corrections = projection_state(base, bank[f"core.{i}.{target}"], method, basis, depth)
                destination.copy_(shared)
                if hasattr(attention, "q_down"):
                    inputs, outputs = ((attention.q_down, attention.q_up) if target == "q_proj"
                                       else (attention.v_down, attention.v_up))
                    copy_loop_factors(inputs, outputs, corrections)
                elif any(factors is not None for factors in corrections):
                    raise ValueError("The Ouro worker has no per-loop correction buffers.")


class VLLMBackend:
    """A single-GPU worker with a fixed loop depth and reusable stage weights."""

    def __init__(self, config, depth, tasks):
        try:
            installed = version("vllm")
        except PackageNotFoundError as error:
            raise RuntimeError(f"Install vllm=={VLLM_VERSION} for native Ouro evaluation.") from error
        if installed != VLLM_VERSION:
            raise RuntimeError(f"Ouro evaluation requires vllm=={VLLM_VERSION}, found {installed}.")
        # Keep single-GPU stage updates local and use the same FP32 folds as HF.
        os.environ.update(VLLM_WORKER_ENV)
        from transformers import AutoTokenizer
        from vllm import LLM, ModelRegistry, SamplingParams

        self.config = config
        self.depth = depth
        snapshot = ouro_snapshot(config.cache_dir).resolve()
        self.weights = str(snapshot / "model.safetensors")
        self.tokenizer = AutoTokenizer.from_pretrained(str(snapshot), trust_remote_code=True,
                                                       local_files_only=True)
        self.sampling_params = SamplingParams
        width = loop_correction_rank(config, tasks)
        overrides = {"total_ut_steps": depth}
        if width:
            if LOOP_ARCHITECTURE not in ModelRegistry.get_supported_archs():
                ModelRegistry.register_model(LOOP_ARCHITECTURE, f"looplora.vllm_ouro:{LOOP_ARCHITECTURE}")
            overrides.update(architectures=[LOOP_ARCHITECTURE], looplora_correction_rank=width)
        self.engine = LLM(
            model=str(snapshot), tokenizer=str(snapshot), trust_remote_code=True, hf_overrides=overrides,
            dtype=config.dtype, tensor_parallel_size=1, max_model_len=config.max_length,
            gpu_memory_utilization=config.vllm_gpu_memory_utilization,
            max_num_seqs=config.vllm_max_num_seqs, max_num_batched_tokens=config.vllm_max_num_batched_tokens,
            enable_chunked_prefill=True, enable_prefix_caching=False, generation_config="vllm",
            disable_log_stats=True,
        )

    def restore(self, bank):
        if self.engine.llm_engine.has_unfinished_requests():
            raise RuntimeError("Finish outstanding vLLM generation before switching stages.")
        self.engine.apply_model(partial(_restore_worker, weights=self.weights, bank=bank,
                                        config=self.config, depth=self.depth))

    def _completions(self, inputs, maximum):
        if not inputs:
            return []
        params = self.sampling_params(temperature=0., max_tokens=maximum, detokenize=False)
        outputs = self.engine.generate([{"prompt_token_ids": ids} for ids in inputs], params, use_tqdm=False)
        completions = []
        for ids, output in zip(inputs, outputs, strict=True):
            if output.prompt_token_ids != ids or len(output.outputs) != 1:
                raise RuntimeError("vLLM did not preserve the evaluation token prompts or greedy sample count.")
            completions.append(output.outputs[0])
        return completions

    def generate_tokens(self, inputs, maximum):
        return [list(output.token_ids) for output in self._completions(inputs, maximum)]

    def predict(self, rows, depth, task):
        predictions, _ = self.predict_details(rows, depth, task)
        return predictions

    def predict_details(self, rows, depth, task):
        if depth != self.depth:
            raise ValueError("Use a vLLM engine initialized for the requested loop depth.")
        maximum = min(self.config.max_new_tokens or EVAL_TOKENS.get(task, 24), self.config.max_length - 1)
        inputs = [prompt_ids(self.tokenizer, row["prompt"], self.config.max_length - maximum) for row in rows]
        start = time.monotonic()
        outputs = self._completions(inputs, maximum)
        seconds = time.monotonic() - start
        count = sum(len(output.token_ids) for output in outputs)
        event("vllm_generation", depth=depth, task=task, requests=len(rows), prompt_tokens=sum(map(len, inputs)),
              generated_tokens=count, seconds=seconds, generated_tokens_per_second=count / seconds)
        predictions = [self.tokenizer.decode(list(output.token_ids), skip_special_tokens=True,
                                             clean_up_tokenization_spaces=False) for output in outputs]
        return predictions, [output.finish_reason for output in outputs]
