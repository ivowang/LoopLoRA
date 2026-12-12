"""Check actual Ouro embeddings, prompted gradients and decoded vLLM tokens."""

import argparse
from dataclasses import replace
from pathlib import Path

import torch
from torch.nn import functional as F

from looplora.backends import load_backend
from looplora.hide_prompt import add_vocab_residual
from looplora.prompt_runtime import DEPTH, PromptVLLM, load_prompt_config, prefix_readouts
from looplora.prompt_train import PromptExample, bank_for, stage_losses
from looplora.run import dataset_hash, load_rows, source_hash, write_json
from looplora.training import CausalBatch, encode_pair, keep_context, pack_examples, prompt_ids


def model_readout(backend, ids, prefix):
    input_ids = torch.tensor([ids], device=prefix.device)
    batch = CausalBatch(input_ids, torch.ones_like(input_ids), None)
    hidden, = prefix_readouts(backend, batch, prefix[None], (DEPTH,))
    return hidden[:, -1]


@torch.no_grad()
def reference(backend, token_ids, prefix, factors):
    hidden = model_readout(backend, token_ids, prefix)
    logits = backend.project(hidden)
    if factors is not None:
        logits = add_vocab_residual(logits, hidden, *factors)
    top = F.log_softmax(logits[0].float(), dim=-1).topk(2)
    return int(top.indices[0]), float(top.values[0]), float(top.values[0] - top.values[1])


def continuation_reference(backend, token_ids, prefix, steps):
    ids = list(token_ids)
    checks = []
    for _ in range(steps):
        point = reference(backend, ids, prefix, None)
        checks.append(point)
        if point[0] == backend.tokenizer.eos_token_id:
            break
        ids.append(point[0])
    return checks


def compare_token(token, logprobs, oracle, label):
    expected, expected_logp, margin = oracle
    found = logprobs.get(expected)
    if found is None or (token != expected and margin > .10):
        raise RuntimeError(f"Ouro prompt greedy parity failed for {label}: {token} vs {expected}.")
    error = abs(found.logprob - expected_logp)
    if error > .20:
        raise RuntimeError(f"Ouro prompt log-probability parity failed for {label}: {error}.")
    return error


def gradients(backend, config, examples, prefix):
    train = config.training
    embedding = backend.model.get_input_embeddings().weight
    bank = bank_for(config, embedding.shape[1], embedding.shape[0], device=train.device)
    bank.begin_stage(seed=train.seed, embedding_std=prefix.std().item())
    items = [PromptExample(item.ids, item.target_ids, query)
             for item, query in zip(examples, prefix[:, -1], strict=True)]
    backend.model.train()
    batch = pack_examples(items, backend.tokenizer.pad_token_id, train.device)
    main, auxiliary, contrastive = stage_losses(backend, bank, batch, items, config)
    loss = (main + train.auxiliary_depth_weight * auxiliary) / sum(len(item.target_ids) for item in items) + contrastive
    loss.backward()
    grads = [parameter.grad for parameter in bank.parameters() if parameter.requires_grad]
    if not grads or any(grad is None or not torch.isfinite(grad).all() for grad in grads):
        raise RuntimeError(f"Incomplete prompted gradients for {config.method}.")
    norm = torch.stack([grad.float().norm() for grad in grads]).norm().item()
    if norm == 0 or any(parameter.grad is not None for parameter in backend.model.parameters()):
        raise RuntimeError(f"Prompt gradients vanished or updated the backbone for {config.method}.")
    return {"loss": loss.item(), "gradient_norm": norm}


def run(config_path, output):
    config = load_prompt_config(config_path)
    train = config.training
    device = train.device
    torch.manual_seed(train.seed)
    backend = load_backend(train.model, device, getattr(torch, train.dtype), cache_dir=train.cache_dir,
                           checkpointing=True)
    embedding = backend.model.get_input_embeddings().weight
    manifest = Path(train.manifest)
    long_rows = load_rows(manifest, "MeetingBank", "train", 8)
    long_prompt = max((row["prompt"] for row in long_rows), key=len)
    texts = ["Complete the arithmetic problem. What is 3 + 4?", "Reply with one word. The colour of ice is", long_prompt]
    lengths = [128, 128, train.max_length - 4]
    token_ids = [prompt_ids(backend.tokenizer, text, length) for text, length in zip(texts, lengths, strict=True)]
    repeated = token_ids[-1] * ((lengths[-1] // len(token_ids[-1])) + 1)
    token_ids[-1] = keep_context(repeated, lengths[-1])
    prefixes = torch.randn((len(texts), config.length, embedding.shape[1]), device=device) * embedding.float().std()
    items = [encode_pair(backend.tokenizer, row, 512) for row in load_rows(manifest, "C-STANCE", "train", 2)]
    if any(item is None for item in items):
        raise RuntimeError("Choose preflight examples whose completions fit.")
    checked = {method: gradients(backend, replace(config, method=method), items, prefixes[:len(items)])
               for method in ("hide-prompt", "coda-prompt")}
    backend.model.eval()
    a = torch.randn((8, embedding.shape[1]), device=device) * .001
    b = torch.randn((embedding.shape[0], 8), device=device) * .003
    token = backend.tokenizer.encode(" banana", add_special_tokens=False)[0]
    with torch.no_grad():
        # Make one learned output direction visibly change the first greedy token.
        a[0] = F.normalize(model_readout(backend, token_ids[0], prefixes[0])[0].float(), dim=0) * .8
        b[token, 0] = 1.
    residual = (a, b)
    expected = {name: [reference(backend, ids, prefix, factors)
                       for ids, prefix in zip(token_ids, prefixes, strict=True)]
                for name, factors in (("base", None), ("adapted", residual))}
    cached_oracle = continuation_reference(backend, token_ids[0], prefixes[0], 4)
    if expected["base"][0][0] == expected["adapted"][0][0]:
        raise RuntimeError("The vocabulary-residual probe must change a greedy token.")
    del backend, embedding
    torch.cuda.empty_cache()
    engine = PromptVLLM(replace(train, vllm_max_num_batched_tokens=2048), config.length)
    inputs = engine.inputs(token_ids, prefixes)
    matches = {}
    for name, factors in (("base", None), ("adapted", residual), ("restored", None)):
        engine.set_head(factors)
        observed = engine.complete(inputs, 1, logprobs=5)
        oracle = expected["adapted" if name == "adapted" else "base"]
        errors = []
        for completion, point in zip(observed, oracle, strict=True):
            token, = completion.token_ids
            errors.append(compare_token(token, completion.logprobs[0], point, name))
        matches[name] = errors
    continued, = engine.complete(inputs[:1], 4, logprobs=5)
    cache_errors = []
    diverged = False
    for token, logprobs, point in zip(continued.token_ids, continued.logprobs, cached_oracle):
        cache_errors.append(compare_token(token, logprobs, point, "recurrent cache"))
        if token != point[0]:
            diverged = True
            break
    if len(cache_errors) < 2 or (not diverged and len(continued.token_ids) != len(cached_oracle)):
        raise RuntimeError("The recurrent-cache probe did not agree for a multi-token continuation.")
    write_json(output, {"status": "passed", "source_sha256": source_hash(), "config_sha256": dataset_hash(config_path),
                        "gradient_checks": checked, "log_probability_errors": matches,
                        "prompt_lengths": [len(item) for item in inputs],
                        "cache_log_probability_errors": cache_errors,
                        "cache_continuation_length": len(continued.token_ids)})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    run(args.config, args.output)


if __name__ == "__main__":
    main()
