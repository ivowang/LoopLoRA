"""Compare cached native vLLM and HF generation with the same Ouro checkpoint."""

import argparse
from dataclasses import replace
import gc
import hashlib
import json
from pathlib import Path
from statistics import median, quantiles
import time

import torch
from torch.nn import functional as F

from looplora.backends import load_backend
from looplora.run import Config, dataset_hash, evaluation_records, source_hash, write_json
from looplora.training import AdapterBank, METHODS, prompt_ids
from looplora.vllm_backend import VLLMBackend


def residual_probe(state):
    coefficients = torch.tensor([[1.2, -.3], [-.9, 1.2], [.3, -.6], [-.6, -.3]])
    result = {}
    for name, layer in state.items():
        residuals = []
        for _, b in layer["updates"]:
            width = min(2, b.shape[1])
            left = F.normalize(b[:, :width].float(), dim=0)
            right = torch.eye(b.shape[1])[:, :width].contiguous()
            residuals.append((left, right, coefficients[:, :width].clone()))
        result[name] = layer | {"residuals": residuals, "residual_depth": 4}
    return result


def crop_eos(tokens, eos):
    return tokens[:tokens.index(eos) + 1] if eos in tokens else tokens


def left_pad(prompts, pad, device):
    size = max(map(len, prompts))
    ids = torch.tensor([[pad] * (size - len(p)) + p for p in prompts], device=device)
    mask = torch.tensor([[0] * (size - len(p)) + [1] * len(p) for p in prompts], device=device)
    return ids, mask


@torch.inference_mode()
def hf_predictions(config, state, depth, maximum):
    backend = load_backend("ouro", config.device, getattr(torch, config.dtype), cache_dir=config.cache_dir)
    bank = AdapterBank(backend, METHODS[config.method], config.train_depth, config.half_life,
                       config.continuation, config.survival)
    if state is not None:
        bank.restore(state)
    bank.set_folded(True)
    tokenizer = backend.tokenizer
    prompts, request_ids = [], []
    for task in ("NumGLUE-cm", "FOMC", "MeetingBank", "Py150", "20Minuten"):
        rows = evaluation_records(config, Path(config.manifest), task, depth)
        indices = range(0, len(rows), max(1, len(rows) // 8))
        for i in list(indices)[:8]:
            prompts.append(prompt_ids(tokenizer, rows[i]["prompt"], config.max_length - maximum))
            request_ids.append(f"{task}:{rows[i]['id']}")
    predictions, forced, probabilities, first_logits = [], [], [], []
    pad, eos = tokenizer.pad_token_id, tokenizer.eos_token_id
    start = time.monotonic()
    for index in range(0, len(prompts), 8):
        batch = prompts[index:index + 8]
        ids, mask = left_pad(batch, pad, config.device)
        tokens = backend.generate(ids, mask, depth, maximum).tolist()
        predictions.extend(crop_eos(row, eos) for row in tokens)
    hf_seconds = time.monotonic() - start
    for index in range(0, len(predictions), 8):
        batch = [p + tokens[:4] for p, tokens in zip(prompts[index:index + 8], predictions[index:index + 8])]
        ids, mask = left_pad(batch, pad, config.device)
        positions = (mask.cumsum(dim=-1) - 1).masked_fill(mask == 0, 1)
        with backend.depth_config(depth):
            _, states, _ = backend.model.model(input_ids=ids, attention_mask=mask,
                                               position_ids=positions, use_cache=False)
            backend.verify_calls(depth)
        hidden = states[-1]
        for row, tokens in enumerate(predictions[index:index + 8]):
            targets = tokens[:4]
            logits = backend.project(hidden[row, -len(targets) - 1:-1]).float()
            logprobs = logits.log_softmax(dim=-1).gather(1, ids[row, -len(targets):, None])
            first_logits.append(logits[0].cpu())
            forced.append(batch[row])
            probabilities.append(logprobs.flatten().tolist())
    return prompts, request_ids, predictions, forced, probabilities, first_logits, eos, hf_seconds


def check(config, state, depth, maximum):
    prompts, request_ids, hf, forced, expected, first_logits, eos, hf_seconds = hf_predictions(
        config, state, depth, maximum)
    gc.collect()
    torch.cuda.empty_cache()
    engine = VLLMBackend(config, depth, tasks=8)
    if state is not None:
        engine.restore(state)
    start = time.monotonic()
    observed = engine.generate_tokens(prompts, maximum)
    vllm_seconds = time.monotonic() - start
    actual = [crop_eos(tokens, eos) for tokens in observed]
    params = engine.sampling_params(temperature=0., max_tokens=1, detokenize=False, prompt_logprobs=1)
    outputs = engine.engine.generate([{"prompt_token_ids": ids} for ids in forced], params, use_tqdm=False)
    errors = []
    for ids, reference, output in zip(forced, expected, outputs, strict=True):
        entries = output.prompt_logprobs[-len(reference):]
        errors.extend(abs(token_logprobs[token].logprob - value)
                      for token, token_logprobs, value
                      in zip(ids[-len(reference):], entries, reference, strict=True))
    result = {
        "method": config.method, "depth": depth, "prompts": len(prompts),
        "max_new_tokens": maximum,
        "input_sha256": hashlib.sha256(json.dumps(list(zip(request_ids, prompts))).encode()).hexdigest(),
        "full_context_prompts": sum(len(prompt) + maximum == config.max_length for prompt in prompts),
        "exact_sequences": sum(a == b for a, b in zip(actual, hf, strict=True)),
        "identical_first_token": sum(a[0] == b[0] for a, b in zip(actual, hf, strict=True)),
        "target_logprobs": len(errors), "absolute_logprob_difference_median": median(errors),
        "absolute_logprob_difference_p95": quantiles(errors, n=20)[18],
        "absolute_logprob_difference_max": max(errors),
        "hf_seconds": hf_seconds, "vllm_seconds": vllm_seconds,
    }
    result["first_token_mismatches"] = [
        {"id": request, "hf_logit_margin": float(logits[reference[0]] - logits[prediction[0]])}
        for request, logits, reference, prediction in zip(request_ids, first_logits, hf, actual, strict=True)
        if reference[0] != prediction[0]
    ]
    result["different_sequences"] = [request for request, reference, prediction in zip(request_ids, hf, actual)
                                    if reference != prediction]
    if state is None:
        return result
    if config.method == "inflora_residual":
        control = {name: {key: value for key, value in layer.items() if key != "residuals"}
                   for name, layer in state.items()}
    else:
        control = {name: {"updates": [], "subspace": None} for name in state}
    engine.restore(control)
    uncorrected = engine.generate_tokens(prompts, maximum)
    engine.restore(state)
    reread = engine.generate_tokens(prompts, maximum)
    result["control_changes_generation"] = any(a != b for a, b in zip(uncorrected, reread, strict=True))
    result["stage_reload_reproduces"] = observed == reread
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--depth", type=int, choices=(2, 4), required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--residual", action="store_true")
    parser.add_argument("--max-new-tokens", type=int, default=12)
    args = parser.parse_args()
    config = Config(**json.loads(args.config.read_text()))
    config = replace(config, eval_backend="vllm", method="inflora_residual" if args.residual else config.method)
    state = torch.load(args.checkpoint, map_location="cpu", weights_only=True)["bank"] if args.checkpoint else None
    if args.residual:
        if state is None:
            parser.error("The synthetic residual probe needs a static InfLoRA checkpoint.")
        state = residual_probe(state)
    if not 1 <= args.max_new_tokens < config.max_length:
        parser.error("Generation budget must fit the configured context.")
    result = check(config, state, args.depth, maximum=args.max_new_tokens)
    result.update(checkpoint_sha256=dataset_hash(args.checkpoint) if args.checkpoint else None,
                  synthetic_residual_probe=args.residual, source_sha256=source_hash())
    write_json(args.output, result)
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
