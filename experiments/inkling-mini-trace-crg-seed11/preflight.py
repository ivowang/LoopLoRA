"""Exercise real Inkling stage checkpoints before launching the full comparison."""

import argparse
from dataclasses import replace
from hashlib import sha256
import importlib
import os
from pathlib import Path
import time
from unittest.mock import patch

import torch

from looplora import deferred, prompt_evaluation, prompt_train
from looplora.backends import load_backend
from looplora.inflora_layer import InfLoRALinear
from looplora.inkling import INKLING_CORE, verified_weight_digest
from looplora.inkling_vllm import InklingPromptVLLM, InklingVLLM
from looplora.prompt_runtime import PromptConfig, load_prompt_config
from looplora.reproduce import write_if_unset
from looplora.run import Config, dataset_hash, event, load_rows, source_hash, write_weights
from looplora.shared_fisher import calibrate_shared
from looplora.training import AdapterBank, METHODS, encode_pair, pack_examples, readout_losses

from . import runner


training = importlib.import_module("looplora.run")
DEPTH = runner.DEPTH
STAGES = (1, 2)
PROBES = ("Complete the sequence: 1, 2, 3, 4,", "The capital city of France is",
          "Translate 'good morning' to German. Answer:")
# Both evaluators use the released expert weights. The BF16 dequantized and
# packed Ampere kernels may round differently. Q/V transfer is checked exactly.
MAX_MEAN_LOGPROB_ERROR = 0.20
MAX_LOGPROB_ERROR = 0.80


def load(path):
    return torch.load(path, map_location="cpu", weights_only=True)


def geometry(root, benchmark, arm):
    path = runner.config_path(root, benchmark, arm)
    setting = load_prompt_config(path) if arm in runner.PROMPT_ARMS else Config(**deferred._read_json(path))
    return path, setting


def configure(root, work):
    for bench in runner.TASKS:
        for arm in runner.ARMS:
            _, setting = geometry(root, bench, arm)
            prompt = isinstance(setting, PromptConfig)
            path = runner.config_path(work, bench, arm)
            path.parent.mkdir(exist_ok=True, parents=True)
            cfg = replace(setting.training if prompt else setting, run_dir=str(path.parent),
                          frozen_reference=str(work / bench / "frozen-reference.json"),
                          eval_split="dev", eval_cap=2, train_cap=32, calibration_cap=2,
                          stage_limit=2, epochs=1)
            canary = replace(setting, training=cfg, tap_token_cap=512) if prompt else cfg
            canary.validate()
            write_if_unset(path, runner.settings_payload(canary))


def candidates(native):
    ids = [native.tokenizer.encode(text, add_special_tokens=False) for text in PROBES]
    continuations = native.generate_tokens(ids, 4)
    cases = [(source, continuation) for source, continuation in zip(ids, continuations, strict=True)]
    if any(len(continuation) < 2 for _, continuation in cases):
        raise ValueError("Use a probe that exercises more than one decode step.")
    return cases


def engine_logprobs(engine, cases, prefixes=None, *, cached=True):
    values = []
    # Transformers also scores one sequence at a time. The native GPU
    # kernels can round differently at different batch shapes.
    for index, (source, continuation) in enumerate(cases):
        segments = [(source, continuation)] if cached else [
            (source + continuation[:pos], [target]) for pos, target in enumerate(continuation)
        ]
        for prompt, targets in segments:
            request = {"prompt_token_ids": prompt}
            if prefixes is not None:
                (embedding,) = engine.inputs([prompt], prefixes[index:index + 1])
                request = {"prompt_embeds": embedding}
            params = engine.sampling_params(temperature=0., max_tokens=len(targets), detokenize=False,
                                            logprobs=1, trace_decode_token_ids=targets)
            (output,) = engine.engine.generate([request], params, use_tqdm=False)
            (completion,) = output.outputs
            if list(completion.token_ids) != targets:
                raise ValueError("The evaluator must preserve the fixed continuation used for parity.")
            values.extend(row[target].logprob for row, target in zip(completion.logprobs, targets, strict=True))
    return torch.tensor(values)


@torch.inference_mode()
def training_logprobs(backend, cases, prefixes=None, bank=None):
    values = []
    for index, (source, continuation) in enumerate(cases):
        ids = torch.tensor([source + continuation[:-1]], device=backend.readout_device)
        if prefixes is None:
            scores = backend.hidden(ids, torch.ones_like(ids), DEPTH)[0, len(source) - 1:]
            logits = backend.project(scores)
        else:
            inputs = backend.model.get_input_embeddings()(ids)
            embeddings = torch.cat((prefixes[index:index + 1].to(inputs), inputs), dim=1)
            attention = torch.ones(embeddings.shape[:2], dtype=ids.dtype, device=ids.device)
            (hidden,) = backend.hidden_from_embeds(embeddings, attention, (DEPTH,))
            scores = hidden[0, prefixes.shape[1] + len(source) - 1:]
            logits = prompt_train.project(backend, bank, scores)
        target = torch.tensor(continuation, device=logits.device)
        values.extend(logits.float().log_softmax(-1).gather(1, target[:, None]).flatten().tolist())
    return torch.tensor(values)


def compare(reference, candidate, label, *, atol=MAX_LOGPROB_ERROR, mean=MAX_MEAN_LOGPROB_ERROR):
    if reference.shape != candidate.shape or not reference.numel():
        raise ValueError(f"Expected paired log probabilities for {label}.")
    delta = (reference - candidate).abs()
    result = {"mean_absolute_error": float(delta.mean()), "max_absolute_error": float(delta.max())}
    if not torch.isfinite(delta).all() or result["mean_absolute_error"] > mean or result["max_absolute_error"] > atol:
        raise ValueError(f"Log probability mismatch for {label}: {result}.")
    return result


def compare_prompt_probabilities(reference, candidate, label):
    if (reference.shape != candidate.shape or not reference.numel()
            or not torch.isfinite(reference).all() or not torch.isfinite(candidate).all()):
        raise ValueError(f"Expected paired finite prompt log probabilities for {label}.")
    delta = (reference - candidate).abs()
    expected, observed = reference.exp(), candidate.exp()
    rare = torch.maximum(expected, observed) < 0.10
    probability_error = (expected - observed).abs()
    result = {"mean_absolute_error": float(delta.mean()), "max_absolute_error": float(delta.max()),
              "max_log_error_above_tail": float(delta.masked_fill(rare, 0.).max()),
              "max_tail_probability_error": float(probability_error.masked_fill(~rare, 0.).max())}
    # A large ratio between two small probabilities can account for a small
    # change in the distribution. Keep the log bound on material tokens.
    if (result["mean_absolute_error"] > MAX_MEAN_LOGPROB_ERROR
            or result["max_log_error_above_tail"] > MAX_LOGPROB_ERROR
            or result["max_tail_probability_error"] > 0.05):
        raise ValueError(f"Prompt probability mismatch for {label}: {result}.")
    return result


def frozen(work):
    _, cfg = geometry(work, "trace", "lora")
    engine = InklingVLLM(cfg, DEPTH, trace_replay=True)
    cases = candidates(engine)
    write_weights(work / "cases.pt", {"cases": cases, "logprobs": engine_logprobs(engine, cases)})
    for bench in runner.TASKS:
        _, cfg = geometry(work, bench, "lora")
        engine.config = cfg
        reference = Path(cfg.frozen_reference)
        if not reference.is_file():
            with patch.object(deferred, "_vllm_backend", return_value=engine):
                deferred.frozen_depth(cfg, DEPTH, reference)


def weight_digest(tensor):
    return sha256(tensor.detach().cpu().contiguous().view(torch.uint8).numpy()).hexdigest()


def folded_weights(bank):
    weights = {}
    for name, adapter in bank.layers.items():
        merged = adapter.merged_weight if isinstance(adapter, InfLoRALinear) else adapter._merged_base
        weights[name] = weight_digest(adapter.base.weight if merged is None else merged)
    return weights


def worker_weights(model):
    adapted, remaining = {}, {}
    for index in range(*INKLING_CORE):
        attention = model.model.layers[index].attn
        shards = attention.qkvr.weight.split(attention.split_sizes, dim=0)
        for shard, weight in enumerate(shards):
            name = {0: "q_proj", 5: "v_proj"}.get(shard)
            if name:
                adapted[f"core.{index}.{name}"] = weight_digest(weight)
            else:
                remaining[f"core.{index}.shard.{shard}"] = weight_digest(weight)
    return adapted, remaining


def long_sequence_checks(work, backend, original):
    _, ours = geometry(work, "trace", "ours-rank32")
    _, prompt = geometry(work, "trace", "hide-prompt")
    manifest = Path(ours.manifest)
    examples = (encode_pair(backend.tokenizer, row, ours.max_length)
                for row in load_rows(manifest, "MeetingBank", "train", 1000))
    example = max((item for item in examples if item is not None),
                  key=lambda item: (len(item.ids), len(item.target_ids)))
    if len(example.ids) != ours.max_length:
        raise ValueError("The long-context check must cover the study's text limit.")
    batch = pack_examples([example], backend.tokenizer.pad_token_id, ours.device)
    for device in range(2):
        torch.cuda.reset_peak_memory_stats(device)
    bank = AdapterBank(backend, METHODS[ours.method], DEPTH, ours.half_life, ours.continuation, ours.survival)
    torch.manual_seed(ours.seed)
    try:
        bank.start_task(ours.rank)
        backend.model.train()
        main, auxiliary = readout_losses(backend, batch, DEPTH, ours.auxiliary_depth_weight)
        loss = main if auxiliary is None else main + ours.auxiliary_depth_weight * auxiliary
        loss.backward()
        check_gradients(backend.model.parameters())
        bank.finish_task()
        del loss, main, auxiliary
        calibration = calibrate_shared(bank, [example], device=ours.device, depth=DEPTH, seed=ours.seed,
                                       micro_batch=1, width=ours.probe_width, sketch_rank=ours.shared_fisher_rank,
                                       readout_depths=ours.shared_fisher_readouts)
        del bank
    finally:
        for parent, attribute, weight in original:
            setattr(parent, attribute, weight)
    embedding, head = backend.model.get_input_embeddings(), backend.model.lm_head
    bank = prompt_train.bank_for(prompt, head.in_features, head.out_features, device=ours.device)
    bank.begin_stage(seed=ours.seed, embedding_std=embedding.weight.detach().float().square().mean().sqrt().item())
    backend.model.train()
    main, auxiliary, contrastive = prompt_train.stage_losses(backend, bank, batch, [example], prompt)
    (main + ours.auxiliary_depth_weight * auxiliary + contrastive).backward()
    check_gradients([bank.current_prompt])
    backend.model.eval()
    return {"text_tokens": len(example.ids), "prompt_tokens": len(example.ids) + prompt.length,
            "target_tokens": len(example.target_ids), "fisher": calibration,
            "peak_bytes": [torch.cuda.max_memory_allocated(device) for device in range(2)]}


def check_gradients(parameters):
    gradients = [param.grad for param in parameters if param.grad is not None]
    if (not gradients or not all(torch.isfinite(grad).all() for grad in gradients)
            or not any(torch.count_nonzero(grad) for grad in gradients)):
        raise FloatingPointError("Expected nonzero finite gradients in the long-context check.")


def train(work):
    start = time.monotonic()
    _, cfg = geometry(work, "trace", "lora")
    backend = load_backend(cfg.model, cfg.device, torch.bfloat16, cache_dir=cfg.cache_dir, checkpointing=True)
    original = [(target.parent, target.attribute, getattr(target.parent, target.attribute))
                for target in backend.targets()]
    base = load(work / "cases.pt")
    cases = base["cases"]
    audit = {"frozen": compare(base["logprobs"], training_logprobs(backend, cases), "frozen Inkling"),
             "long_sequences": long_sequence_checks(work, backend, original)}
    for bench in runner.TASKS:
        for arm in runner.ARMS:
            path, setting = geometry(work, bench, arm)
            key = f"{bench}/{arm}"
            root = path.parent
            proof = root / "training-canary.pt"
            if proof.exists():
                continue
            started = time.monotonic()
            for device in range(2):
                torch.cuda.reset_peak_memory_stats(device)
            try:
                if isinstance(setting, PromptConfig):
                    with patch.object(prompt_train, "load_backend", return_value=backend):
                        prompt_train.train_prompt_run(setting)
                    with patch.object(prompt_evaluation, "load_backend", return_value=backend):
                        prompt_evaluation.cache_queries(setting, work / bench / "queries.pt")
                else:
                    with patch.object(training, "load_backend", return_value=backend):
                        training.run(setting)
                for device in range(2):
                    torch.cuda.synchronize(device)
                backend.model.eval()
                payload = {"stages": {}, "seconds": time.monotonic() - started,
                           "peak_bytes": [torch.cuda.max_memory_allocated(device) for device in range(2)]}
                if not isinstance(setting, PromptConfig):
                    for parent, attribute, weight in original:
                        setattr(parent, attribute, weight)
                    bank = AdapterBank(backend, METHODS[setting.method], DEPTH, setting.half_life,
                                       setting.continuation, setting.survival)
                for stage in STAGES:
                    model_state = load(root / f"stage-{stage}.pt")["bank"]
                    if isinstance(setting, PromptConfig):
                        embedding = backend.model.get_input_embeddings().weight
                        bank = prompt_train.bank_for(setting, embedding.shape[1], backend.model.lm_head.out_features,
                                                     state=model_state, device=setting.training.device).eval()
                        with torch.inference_mode():
                            sources = [ids for ids, _ in cases]
                            features = prompt_train.query_batches(backend, sources, setting.training)
                            prefixes = bank(features.to(embedding.device)).to(dtype=embedding.dtype, device="cpu")
                        payload["stages"][stage] = {
                            "prefixes": prefixes, "logprobs": training_logprobs(backend, cases, prefixes, bank),
                        }
                    else:
                        bank.restore(model_state)
                        bank.set_folded(True)
                        payload["stages"][stage] = {"weights": folded_weights(bank),
                                                    "logprobs": training_logprobs(backend, cases)}
                if not torch.isfinite(torch.cat([item["logprobs"] for item in payload["stages"].values()])).all():
                    raise FloatingPointError(f"Nonfinite canary probabilities for {key}.")
                write_weights(proof, payload)
                event("inkling_training_canary", run=key, seconds=payload["seconds"], peak_bytes=payload["peak_bytes"])
            finally:
                for parent, attribute, weight in original:
                    setattr(parent, attribute, weight)
                backend.model.requires_grad_(False).eval()
    training.write_json(work / "training-canary.json", audit | {"seconds": time.monotonic() - start})


def check_adapters(work):
    _, cfg = geometry(work, "trace", "lora")
    engine = InklingVLLM(cfg, DEPTH, trace_replay=True)
    (base_weights, other_weights), = engine.engine.apply_model(worker_weights)
    cases = load(work / "cases.pt")["cases"]
    inputs = [ids for ids, _ in cases]
    report = {}
    for bench in runner.TASKS:
        for arm in runner.ARMS:
            if arm in runner.PROMPT_ARMS:
                continue
            path, cfg = geometry(work, bench, arm)
            engine.config = cfg
            expected = load(path.parent / "training-canary.pt")["stages"]
            measurements = {}
            for stage in STAGES:
                engine.restore(load(path.parent / f"stage-{stage}.pt")["bank"])
                (adapted, remaining), = engine.engine.apply_model(worker_weights)
                if adapted != expected[stage]["weights"] or remaining != other_weights or adapted == base_weights:
                    raise ValueError(f"Unexpected Q/V fold at {bench}/{arm} stage {stage}.")
                measurements[str(stage)] = compare(expected[stage]["logprobs"], engine_logprobs(engine, cases),
                                                   f"{bench}/{arm} stage {stage}")
                if stage == 1:
                    stage_one = engine.generate_tokens(inputs, 4)
            engine.restore(load(path.parent / "stage-1.pt")["bank"])
            if engine.generate_tokens(inputs, 4) != stage_one:
                raise ValueError(f"Cached greedy generation is inconsistent after restoring {bench}/{arm} stage 1.")
            with patch.object(deferred, "_vllm_backend", return_value=engine):
                deferred.evaluate_depth(cfg, DEPTH, last_stage=len(STAGES))
            deferred.finalize(cfg)
            report[f"{bench}/{arm}"] = measurements
    write_if_unset(work / "adapter-canary.json", report)


def head_factors(config, engine, state):
    if config.method != "hide-prompt":
        return None
    bank = prompt_train.bank_for(config, engine.embedding.shape[1], engine.vocab_size,
                                 state=state, device="cpu").eval()
    return tuple(parameter.detach() for parameter in bank.head_parameters())


def check_prompts(work):
    _, setting = geometry(work, "trace", "hide-prompt")
    engine = InklingPromptVLLM(setting.training, setting.length, trace_replay=True)
    cases = load(work / "cases.pt")["cases"]
    inputs = [ids for ids, _ in cases]
    params = engine.sampling_params(temperature=0., max_tokens=4, detokenize=False, logprobs=5)
    token_outputs = engine.engine.generate([{"prompt_token_ids": ids} for ids in inputs], params, use_tqdm=False)
    embedding_outputs = engine.complete([engine.embedding[ids] for ids in inputs], 4, logprobs=5)
    for request, dense in zip(token_outputs, embedding_outputs, strict=True):
        (tokens,) = request.outputs
        if tokens.token_ids != dense.token_ids:
            raise ValueError("Passing native token embeddings changed cached greedy generation.")
        for left, right, token in zip(tokens.logprobs, dense.logprobs, tokens.token_ids, strict=True):
            compare(torch.tensor([left[token].logprob]), torch.tensor([right[token].logprob]),
                    "native text IDs vs dense embeddings", atol=1e-3, mean=1e-3)
    report = {}
    for bench in runner.TASKS:
        for arm in runner.PROMPT_ARMS:
            path, setting = geometry(work, bench, arm)
            expected = load(path.parent / "training-canary.pt")["stages"]
            measurements = {}
            for stage in STAGES:
                state = load(path.parent / f"stage-{stage}.pt")["bank"]
                engine.set_head(head_factors(setting, engine, state))
                item = expected[stage]
                label = f"{bench}/{arm} stage {stage}"
                cached = engine_logprobs(engine, cases, item["prefixes"])
                prefill = engine_logprobs(engine, cases, item["prefixes"], cached=False)
                measurements[str(stage)] = {
                    "bf16_vs_packed": compare_prompt_probabilities(item["logprobs"], cached, label),
                    "cached_vs_prefill": compare(cached, prefill, label, atol=0.35, mean=0.10),
                }
                if stage == 1:
                    first = engine.predict(inputs, item["prefixes"], 4)
            engine.set_head(head_factors(setting, engine, load(path.parent / "stage-1.pt")["bank"]))
            if engine.predict(inputs, expected[1]["prefixes"], 4) != first:
                raise ValueError(f"Cached prompt generation changed after restoring {bench}/{arm} stage 1.")
            engine.set_head(None)
            with patch("looplora.inkling_vllm.InklingPromptVLLM", return_value=engine):
                prompt_evaluation.evaluate_prompt(setting, path, work / bench / "queries.pt", 1, len(STAGES))
            prompt_evaluation.finalize_prompt(setting, path)
            engine.set_head(None)
            report[f"{bench}/{arm}"] = measurements
    write_if_unset(work / "prompt-canary.json", report)


def receipt(root, work):
    training_proof = deferred._read_json(work / "training-canary.json")
    measurements = (deferred._read_json(work / "adapter-canary.json")
                    | deferred._read_json(work / "prompt-canary.json"))
    methods = {}
    for arm in runner.ARMS:
        proofs = {}
        for bench in runner.TASKS:
            run = runner.config_path(work, bench, arm).parent
            result = deferred._read_json(run / "results.json")
            key = f"{bench}/{arm}"
            if set(result["scores"]) != {"0", "1", "2"} or set(measurements[key]) != {"1", "2"}:
                raise ValueError(f"Incomplete stage checks in {run}.")
            stats = load(run / "training-canary.pt")
            proofs[bench] = {"result_sha256": dataset_hash(run / "results.json"),
                             "checkpoints": {str(s): dataset_hash(run / f"stage-{s}.pt") for s in STAGES},
                             "training_seconds": stats["seconds"], "peak_bytes": stats["peak_bytes"],
                             "logprob_errors": measurements[key]}
        methods[arm] = proofs
    write_if_unset(work / "receipt.json", {"status": "passed", "source_sha256": source_hash(),
                   "preparation_sha256": dataset_hash(root / "preparation.json"),
                   "weight_sha256": verified_weight_digest(runner.MODEL_SNAPSHOT),
                   "frozen_logprob_errors": training_proof["frozen"],
                   "long_sequences": training_proof["long_sequences"], "methods": methods})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("configure", "frozen", "train", "adapters", "prompts", "receipt"))
    parser.add_argument("--root", type=Path, default=runner.OUTPUT)
    args = parser.parse_args()
    root = args.root.resolve()
    runner.prepared(root)
    work = root / "preflight"
    os.environ["LOOPLORA_INKLING_SNAPSHOT"] = str(runner.MODEL_SNAPSHOT)
    if args.phase in ("configure", "receipt"):
        action = configure if args.phase == "configure" else receipt
        action(root, work)
        return
    {"frozen": frozen, "train": train, "adapters": check_adapters, "prompts": check_prompts}[args.phase](work)


if __name__ == "__main__":
    main()
