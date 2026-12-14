"""Native three-pass, single-GPU evaluation for Inkling 2 Mini Base."""

from contextlib import contextmanager, nullcontext
from functools import partial
from importlib.metadata import PackageNotFoundError, version
import os
from threading import Lock

import torch

from looplora.adapters import Basis
from looplora.backends import model_snapshot
from looplora.hide_prompt import add_vocab_residual
from looplora.inkling import INKLING_CORE, INKLING_DEPTH, INKLING_WEIGHT_BYTES, INKLING_WEIGHT_FILE
from looplora.prompt_runtime import PromptVLLM
from looplora.training import METHODS
from looplora.vllm_backend import VLLMBackend, VLLM_WORKER_ENV, length_sorted_batches, projection_state


INKLING_VLLM_VERSION = "0.35.0"
INKLING_VLLM_WORKER_ENV = VLLM_WORKER_ENV.copy()
_ENGINE_START_LOCK = Lock()
_PROJECTIONS = (("q_proj", "wq_du", 0), ("v_proj", "wv_dv", 5))


@contextmanager
def _allow_prompt_embeddings(model_class):
    original_init = model_class.__init__
    own_init = "__init__" in vars(model_class)

    def init_with_prompt_embeds(self, *, vllm_config, prefix=""):
        # The pinned initializer rejects the flag, but the native forward accepts
        # embeddings already in the decoder's input space. The runner needs the
        # flag outside this initializer to splice those inputs during prefill.
        model_config = vllm_config.model_config
        enabled = model_config.enable_prompt_embeds
        model_config.enable_prompt_embeds = False
        try:
            original_init(self, vllm_config=vllm_config, prefix=prefix)
        finally:
            model_config.enable_prompt_embeds = enabled

    model_class.__init__ = init_with_prompt_embeds
    try:
        yield
    finally:
        if own_init:
            model_class.__init__ = original_init
        else:
            del model_class.__init__


def _build_engine(config, snapshot, maximum, *, prompt_embeds=False, trace_replay=False):
    try:
        installed = version("vllm")
    except PackageNotFoundError as error:
        raise RuntimeError(f"Install vllm=={INKLING_VLLM_VERSION} for native Inkling evaluation.") from error
    if installed != INKLING_VLLM_VERSION:
        raise RuntimeError(f"Inkling evaluation requires vllm=={INKLING_VLLM_VERSION}, found {installed}.")

    weights = snapshot / INKLING_WEIGHT_FILE
    if not weights.is_file() or weights.stat().st_size != INKLING_WEIGHT_BYTES:
        raise FileNotFoundError(f"Missing or incomplete pinned weight file {weights}.")

    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(str(snapshot), local_files_only=True)
    with _ENGINE_START_LOCK:
        os.environ.update(INKLING_VLLM_WORKER_ENV)
        from vllm import LLM, SamplingParams

        model_initializer = nullcontext()
        if prompt_embeds:
            from vllm.models.inkling2 import Inkling2LoopForConditionalGeneration

            model_initializer = _allow_prompt_embeddings(Inkling2LoopForConditionalGeneration)
        with model_initializer:
            engine = LLM(
                model=str(snapshot), tokenizer=str(snapshot), model_impl="vllm", quantization="inkling2",
                dtype="bfloat16", kv_cache_dtype="auto", tensor_parallel_size=1, pipeline_parallel_size=1,
                language_model_only=True, max_model_len=maximum, enable_prompt_embeds=prompt_embeds,
                gpu_memory_utilization=config.vllm_gpu_memory_utilization,
                max_num_seqs=config.vllm_max_num_seqs, max_num_batched_tokens=config.vllm_max_num_batched_tokens,
                # Use the same execution mode for each arm and allow HiDe's stage head hook.
                enforce_eager=True, enable_batch_sharded_sampling=False,
                enable_chunked_prefill=True, enable_prefix_caching=False,
                enable_trace_replay=trace_replay,
                generation_config="vllm", disable_log_stats=True,
            )
    return engine, tokenizer, SamplingParams


@torch.inference_mode()
def _restore_worker(model, *, weights, bank, config, depth):
    from safetensors import safe_open

    core = range(*INKLING_CORE)
    if model.text_config.num_loop_passes != depth or model.text_config.loop_core_layers != core:
        raise ValueError("The Inkling worker does not have the expected native loop configuration.")
    expected = {f"core.{index}.{target}" for index in core for target, _, _ in _PROJECTIONS}
    if set(bank) != expected:
        raise ValueError("Checkpoint contains a different Inkling target projection manifest.")

    method = METHODS[config.method]
    basis = Basis(method.basis, config.train_depth, config.half_life, config.continuation)
    updates = []
    with safe_open(weights, framework="pt", device="cpu") as source:
        for index in core:
            attention = model.model.layers[index].attn
            shards = attention.qkvr.weight.split(attention.split_sizes, dim=0)
            for target, name, shard in _PROJECTIONS:
                destination = shards[shard]
                original = source.get_tensor(f"model.llm.layers.{index}.attn.{name}.weight")
                if original.shape != destination.shape:
                    raise ValueError("Checkpoint projection does not match the Inkling worker's Q/V weights.")
                shared, corrections = projection_state(
                    original.to(destination), bank[f"core.{index}.{target}"], method, basis, depth,
                )
                if any(factors is not None for factors in corrections):
                    raise ValueError("Native Inkling evaluation supports shared Q/V weights across passes.")
                updates.append((destination, shared))
    for destination, shared in updates:
        destination.copy_(shared)


class InklingVLLM(VLLMBackend):
    """Replay the shared Q/V updates at the released three-pass depth."""

    def __init__(self, config, depth, tasks=0, *, trace_replay=False):
        if depth != INKLING_DEPTH:
            raise ValueError("Inkling vLLM uses the released three-pass depth.")
        self.config = config
        self.depth = depth
        snapshot = model_snapshot("inkling", config.cache_dir).resolve()
        self.weights = snapshot / INKLING_WEIGHT_FILE
        self.engine, self.tokenizer, self.sampling_params = _build_engine(config, snapshot, config.max_length,
                                                                        trace_replay=trace_replay)

    def restore(self, bank):
        if self.engine.llm_engine.has_unfinished_requests():
            raise RuntimeError("Finish outstanding vLLM generation before switching stages.")
        self.engine.apply_model(partial(_restore_worker, weights=self.weights, bank=bank,
                                        config=self.config, depth=self.depth))

    def _completions(self, inputs, maximum):
        # Match the prompt baselines' request grouping and restore sample order.
        completions = [None] * len(inputs)
        for indices in length_sorted_batches(inputs, self.config.eval_batch):
            batch = super()._completions([inputs[index] for index in indices], maximum)
            for index, output in zip(indices, batch, strict=True):
                completions[index] = output
        return completions


@torch.inference_mode()
def _normalized_embeddings(model):
    text_config = model.text_config
    text = model.model
    weight = text.embed_tokens.weight
    embedding = torch.empty((text_config.padded_vocab_size, weight.shape[-1]), dtype=weight.dtype, device="cpu")
    chunk_size = 8192
    for start in range(0, len(embedding), chunk_size):
        end = min(start + chunk_size, len(embedding))
        ids = torch.arange(start, end, device=weight.device, dtype=torch.long)
        embedding[start:end].copy_(text.embed_input_ids(ids))
    return embedding, text_config.vocab_size


def _add_head_residual(_processor, inputs, logits, *, input_factor, output_factor):
    return add_vocab_residual(logits, inputs[1], input_factor, output_factor)


@torch.inference_mode()
def _set_worker_head(model, *, factors):
    previous = getattr(model, "_looplora_head_hook", None)
    handle = None
    if factors is not None:
        input_factor, output_factor = factors
        weight = model.lm_head.weight
        if (input_factor.ndim != 2 or input_factor.shape[1] != weight.shape[1]
                or output_factor.shape != (model.text_config.vocab_size, input_factor.shape[0])):
            raise ValueError("HiDe factors must match the unpadded Inkling vocabulary and hidden width.")
        # The processor has already sliced off vocabulary padding and applied
        # the native tanh cap before this hook adds the trained FP32 residual.
        hook = partial(_add_head_residual, input_factor=input_factor.to(device=weight.device, dtype=torch.float32),
                       output_factor=output_factor.to(device=weight.device, dtype=torch.float32))
        handle = model.logits_processor.register_forward_hook(hook)
    if previous is not None:
        previous.remove()
    model._looplora_head_hook = handle


class InklingPromptVLLM(PromptVLLM):
    """Generate from continuous prefixes followed by normalized Inkling token embeddings."""

    def __init__(self, config, length, *, trace_replay=False):
        self.length = length
        snapshot = model_snapshot("inkling", config.cache_dir).resolve()
        self.weights = snapshot / INKLING_WEIGHT_FILE
        self.engine, self.tokenizer, self.sampling_params = _build_engine(
            config, snapshot, config.max_length + length, prompt_embeds=True, trace_replay=trace_replay,
        )
        # With an in-process TP1 worker, the normalized CPU table stays local.
        (self.embedding, self.vocab_size), = self.engine.apply_model(_normalized_embeddings)

    def set_head(self, factors):
        if self.engine.llm_engine.has_unfinished_requests():
            raise RuntimeError("Finish all requests before updating the vocabulary head.")
        self.engine.apply_model(partial(_set_worker_head, factors=factors))
