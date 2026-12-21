"""Greedy native generation and teacher-forced parity with the same frozen probe."""

from functools import partial
from importlib import import_module
from importlib.metadata import version
from math import isfinite
import os

from looplora import deferred
from looplora.backends import ouro_snapshot
from looplora.vllm_backend import VLLMBackend, VLLM_VERSION, VLLM_WORKER_ENV

from . import cache

inp = import_module("experiments.loop-interventions-seed11.inputs")
OURO = "CrossLoopOuroForCausalLM"


class _Ouro(VLLMBackend):
    """Keep the archived restore, batching and prediction paths."""

    def __init__(self, config, depth):
        if version("vllm") != VLLM_VERSION:
            raise RuntimeError(f"Ouro requires vllm=={VLLM_VERSION}.")
        os.environ.update(VLLM_WORKER_ENV)
        from transformers import AutoTokenizer
        from vllm import LLM, ModelRegistry, SamplingParams

        self.config, self.depth = config, depth
        snapshot = ouro_snapshot(config.cache_dir).resolve()
        self.weights = str(snapshot / "model.safetensors")
        self.tokenizer = AutoTokenizer.from_pretrained(
            str(snapshot), trust_remote_code=True, local_files_only=True
        )
        self.sampling_params = SamplingParams
        if OURO not in ModelRegistry.get_supported_archs():
            ModelRegistry.register_model(OURO, f"{__package__}.cache_ouro:{OURO}")
        self.engine = LLM(
            model=str(snapshot),
            tokenizer=str(snapshot),
            trust_remote_code=True,
            hf_overrides={"architectures": [OURO], "total_ut_steps": depth},
            dtype=config.dtype,
            tensor_parallel_size=1,
            max_model_len=config.max_length,
            gpu_memory_utilization=config.vllm_gpu_memory_utilization,
            max_num_seqs=config.vllm_max_num_seqs,
            max_num_batched_tokens=config.vllm_max_num_batched_tokens,
            enable_chunked_prefill=True,
            enable_prefix_caching=False,
            generation_config="vllm",
            # Keep the complete loop in each decode graph. Uncompiled prefill
            # lets vLLM chunk the flat token batch between model calls.
            compilation_config={"mode": "NONE", "cudagraph_mode": "FULL_DECODE_ONLY"},
            disable_log_stats=True,
        )


def _backend(config, depth):
    if config.model == "ouro":
        return _Ouro(config, depth)
    if config.model != "inkling":
        raise ValueError(config.model)
    backend = deferred._vllm_backend(config, depth, tasks=0)
    # The pinned Inkling backend enforces eager execution.
    backend.engine.apply_model(partial(cache.install, model=config.model))
    return backend


def _observed(tokens, rows):
    values = [row[token].logprob for token, row in zip(tokens, rows, strict=True)]
    if not all(map(isfinite, values)):
        raise ValueError("Non-finite token log probability.")
    return values


class Decoder:
    def __init__(self, model, bench):
        self.config = inp.config(model, bench)
        self.depth = self.config.train_depth
        self.backend = _backend(self.config, self.depth)
        self.tokenizer = self.backend.tokenizer
        self._ready = False

    def _check(self):
        if not self._ready:
            raise RuntimeError("Load a frozen anchor before probing.")
        cache.require_fp32()

    def anchor(self, bank):
        cache.require_fp32()
        self._ready = False
        self.backend.restore(bank)
        self.backend.engine.apply_model(partial(cache.replace, probe=None, alpha=0.0))
        self._ready = True

    def set_probe(self, probe, alpha):
        self._check()
        engine = self.backend.engine
        if engine.llm_engine.has_unfinished_requests():
            raise RuntimeError("Complete all requests before switching probes.")
        engine.apply_model(partial(cache.replace, probe=probe, alpha=float(alpha)))

    def predict(self, rows, task):
        self._check()
        return self.backend.predict_details(rows, self.depth, task)

    def _parity(self, sequences, minimum, steps, **options):
        self._check()
        prompts = [list(ids) for ids in sequences]
        if steps < 1 or any(
            len(ids) < minimum or len(ids) + steps > self.config.max_length for ids in prompts
        ):
            raise ValueError("Invalid sequence length or parity token budget.")
        if not prompts:
            return
        params = self.backend.sampling_params(temperature=0.0, max_tokens=steps, detokenize=False, **options)
        requests = [{"prompt_token_ids": ids} for ids in prompts]
        outputs = self.backend.engine.generate(requests, params, use_tqdm=False)
        for ids, output in zip(prompts, outputs, strict=True):
            if output.prompt_token_ids != ids:
                raise RuntimeError("vLLM changed parity inputs.")
            yield ids, output

    def logprobs(self, sequences):
        """Score ids[1:] for each supplied sequence, preserving input order."""
        scores = []
        for ids, output in self._parity(sequences, 2, 1, prompt_logprobs=1):
            if output.prompt_logprobs is None:
                raise RuntimeError("Missing prompt log probabilities.")
            scores.append(_observed(ids[1:], output.prompt_logprobs[1:]))
        return scores

    def sample_logprobs(self, prompts, steps=6):
        """Return (prompt + continuation, continuation log probabilities) for greedy replay."""
        samples = []
        for ids, output in self._parity(prompts, 1, steps, logprobs=1, ignore_eos=True):
            (result,) = output.outputs
            tokens = list(result.token_ids)
            if len(tokens) != steps or result.logprobs is None:
                raise RuntimeError("Missing continuation tokens or log probabilities.")
            samples.append((ids + tokens, _observed(tokens, result.logprobs)))
        return samples
