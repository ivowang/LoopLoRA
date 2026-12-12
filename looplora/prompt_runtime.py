"""Shared causal prompt encoding and native vLLM inference for the Ouro ports."""

from dataclasses import dataclass
from functools import lru_cache, partial
from importlib.metadata import version
import json
import math
import os
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence

from looplora.backends import ouro_snapshot
from looplora.hide_prompt import add_vocab_residual
from looplora.run import Config, EVAL_TOKENS, dataset_hash
from looplora.training import prompt_ids
from looplora.vllm_backend import VLLM_VERSION, VLLM_WORKER_ENV


DEPTH = 4
PROMPT_METHODS = ("hide-prompt", "coda-prompt")
ROUTER_GENERATION_RESERVE = max(EVAL_TOKENS.values())


@dataclass(frozen=True)
class PromptConfig:
    training: Config
    method: str
    learning_rate: float
    length: int = 32
    components: int = 10
    orthogonality: float = .1
    head_rank: int = 8
    head_learning_rate: float = .0003
    momentum: float = .1
    contrastive_weight: float = .05
    tap_token_cap: int = 8192

    def validate(self):
        config = self.training
        config.validate()
        if (self.method not in PROMPT_METHODS or config.model != "ouro" or config.method != "lora"
                or config.train_depth != DEPTH or tuple(config.depths) != (DEPTH,)
                or tuple(config.primary_depths) != (DEPTH,) or config.eval_backend != "vllm"
                or not config.full_task_grid or not config.deferred_evaluation or config.panel_cap):
            raise ValueError("Use the full, depth-four Ouro prompt evaluation protocol.")
        if min(self.length, self.components, self.head_rank, self.tap_token_cap, config.calibration_cap) < 1:
            raise ValueError("Prompt dimensions and calibration caps must be positive.")
        if config.max_length <= ROUTER_GENERATION_RESERVE:
            raise ValueError("The text window must fit the router's shared generation reserve.")
        if config.microbatch_tokens and config.microbatch_tokens < config.max_length + self.length:
            raise ValueError("The microbatch token budget must fit text plus the soft prompt.")
        if any(not math.isfinite(value) or value <= 0 for value in (self.learning_rate, self.head_learning_rate)):
            raise ValueError("Prompt and output-head learning rates must be finite and positive.")
        if (not 0 <= self.momentum < 1 or any(not math.isfinite(value) or value < 0
                                            for value in (self.contrastive_weight, self.orthogonality))):
            raise ValueError("Invalid prompt regularization settings.")


def load_prompt_config(path):
    with Path(path).open(encoding="utf-8") as stream:
        data = json.load(stream)
    config = PromptConfig(**(data | {"training": Config(**data["training"])}))
    config.validate()
    if Path(config.training.run_dir).resolve() != Path(path).resolve().parent:
        raise ValueError("A prompt configuration belongs in its run directory.")
    return config


def query_ids(tokenizer, text, text_window):
    return prompt_ids(tokenizer, text, text_window - ROUTER_GENERATION_RESERVE)


@torch.no_grad()
def source_queries(backend, sources, *, depth=DEPTH, micro_batch, token_budget, device):
    """Pool the frozen last source state for each instruction in input order."""
    backend.model.eval()
    order = sorted(range(len(sources)), key=lambda index: len(sources[index]))
    width = backend.model.config.hidden_size
    features = torch.empty((len(sources), width), dtype=torch.bfloat16)
    start = 0
    while start < len(order):
        end = min(start + micro_batch, len(order))
        while (end - start) * len(sources[order[end - 1]]) > token_budget:
            end -= 1
            if end == start:
                raise ValueError("The query token budget cannot fit one instruction.")
        indices = order[start:end]
        tokens = [torch.tensor(sources[index], device=device) for index in indices]
        lengths = torch.tensor([len(ids) for ids in tokens], device=device)
        ids = pad_sequence(tokens, batch_first=True, padding_value=backend.tokenizer.pad_token_id)
        mask = torch.arange(ids.shape[1], device=device)[None] < lengths[:, None]
        hidden = backend.hidden(ids, mask.to(torch.long), depth)
        features[indices] = hidden[torch.arange(len(indices), device=device), lengths - 1].to(features)
        start = end
    return features


def assemble_prefix(embedding, ids, prefix):
    text = embedding(ids)
    if prefix.ndim != 3 or prefix.shape[0] != text.shape[0] or prefix.shape[-1] != text.shape[-1]:
        raise ValueError("Soft prefix shape is inconsistent with the Ouro token embeddings.")
    return torch.cat((prefix.to(text), text), dim=1)


def prefix_readouts(backend, batch, prefix, depths):
    embeddings = assemble_prefix(backend.model.get_input_embeddings(), batch.ids, prefix)
    attention = F.pad(batch.attention, (prefix.shape[1], 0), value=1)
    with backend.depth_config(max(depths)):
        _, readouts, _ = backend.model.model(inputs_embeds=embeddings, attention_mask=attention, use_cache=False)
        backend.verify_calls(max(depths))
        return tuple(readouts[depth - 1] for depth in depths)


def causal_targets(hidden, labels, prefix_length):
    # The representation immediately before each target token predicts that token.
    targets = labels[:, 1:]
    valid = targets != -100
    return hidden[:, prefix_length:-1][valid], targets[valid]


def last_source_indices(labels, prefix_length):
    return (labels != -100).to(torch.int64).argmax(dim=1) + prefix_length - 1


def read_stage_journal(path, metadata, tasks):
    if not path.is_file():
        return {}
    data = json.loads(path.read_bytes())
    if any(data.get(key) != value for key, value in metadata.items()):
        raise ValueError(f"Prompt evaluation provenance differs in {path}.")
    if not isinstance(data.get("scores"), dict) or set(data["scores"]) - set(tasks):
        raise ValueError(f"Unexpected tasks in the prompt journal {path}.")
    return data["scores"]


@lru_cache(maxsize=2048)
def _prediction_digest(path, modified, changed, size):
    return dataset_hash(path)


def prediction_matches(path, point):
    try:
        stat = path.stat()
        digest = _prediction_digest(path, stat.st_mtime_ns, stat.st_ctime_ns, stat.st_size)
    except FileNotFoundError:
        return False
    return digest == point.get("predictions_sha256")


@torch.inference_mode()
def _set_head(model, *, factors):
    processor = model.logits_processor
    base = processor.base if isinstance(processor, PromptLogits) else processor
    if factors is None:
        model.logits_processor = base
        return
    input_factor, output_factor = factors
    weight = model.lm_head.weight
    if weight.shape != (output_factor.shape[0], input_factor.shape[1]):
        raise ValueError("The single-GPU Ouro vocabulary weights changed shape.")
    model.logits_processor = PromptLogits(base, input_factor.to(device=weight.device, dtype=torch.float32),
                                         output_factor.to(device=weight.device, dtype=torch.float32))


class PromptLogits(nn.Module):
    def __init__(self, base, input_factor, output_factor):
        super().__init__()
        self.base = base
        self.register_buffer("input_factor", input_factor, persistent=False)
        self.register_buffer("output_factor", output_factor, persistent=False)

    def forward(self, lm_head, hidden):
        return add_vocab_residual(self.base(lm_head, hidden), hidden, self.input_factor, self.output_factor)


class PromptVLLM:
    """Generation from the same prefix and token embeddings used during training."""

    def __init__(self, config, length):
        if version("vllm") != VLLM_VERSION:
            raise RuntimeError(f"Ouro prompt evaluation requires vllm=={VLLM_VERSION}.")
        os.environ.update(VLLM_WORKER_ENV)
        from safetensors import safe_open
        from transformers import AutoTokenizer
        from vllm import LLM, SamplingParams

        snapshot = ouro_snapshot(config.cache_dir).resolve()
        self.weights = snapshot / "model.safetensors"
        with safe_open(str(self.weights), framework="pt", device="cpu") as source:
            self.embedding = source.get_tensor("model.embed_tokens.weight")
        self.tokenizer = AutoTokenizer.from_pretrained(str(snapshot), trust_remote_code=True, local_files_only=True)
        self.length = length
        self.sampling_params = SamplingParams
        self.engine = LLM(
            model=str(snapshot), tokenizer=str(snapshot), trust_remote_code=True,
            hf_overrides={"total_ut_steps": DEPTH}, dtype=config.dtype, tensor_parallel_size=1,
            max_model_len=config.max_length + length, gpu_memory_utilization=config.vllm_gpu_memory_utilization,
            max_num_seqs=config.vllm_max_num_seqs, max_num_batched_tokens=config.vllm_max_num_batched_tokens,
            enable_prompt_embeds=True, enable_chunked_prefill=True, enable_prefix_caching=False,
            generation_config="vllm", disable_log_stats=True,
        )

    def set_head(self, factors):
        if self.engine.llm_engine.has_unfinished_requests():
            raise RuntimeError("Finish all requests before updating the vocabulary head.")
        self.engine.apply_model(partial(_set_head, factors=factors))

    def inputs(self, ids, prefixes):
        if (prefixes.ndim != 3
                or prefixes.shape != (len(ids), self.length, self.embedding.shape[-1])):
            raise ValueError("Expected one fixed-length prefix per input token sequence.")
        prefixes = prefixes.to(self.embedding)
        return [torch.cat((prefix, F.embedding(torch.tensor(tokens), self.embedding)))
                for tokens, prefix in zip(ids, prefixes, strict=True)]

    def complete(self, inputs, maximum, *, logprobs=None):
        params = self.sampling_params(temperature=0., max_tokens=maximum, detokenize=False, logprobs=logprobs)
        requests = [{"prompt_embeds": embeddings} for embeddings in inputs]
        outputs = self.engine.generate(requests, params, use_tqdm=False)
        completions = []
        for embeddings, output in zip(inputs, outputs, strict=True):
            # V1 exposes a zero-ID placeholder for each supplied embedding.
            if len(output.outputs) != 1 or output.prompt_token_ids != [0] * len(embeddings):
                raise RuntimeError("Unexpected vLLM output for greedy embedding prompts.")
            completions.append(output.outputs[0])
        return completions

    def predict(self, ids, prefixes, maximum):
        return [(self.tokenizer.decode(list(output.token_ids), skip_special_tokens=True,
                                       clean_up_tokenization_spaces=False), output.finish_reason)
                for output in self.complete(self.inputs(ids, prefixes), maximum)]
