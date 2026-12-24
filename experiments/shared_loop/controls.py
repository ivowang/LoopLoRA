"""Use original stage weights to put all Ouro comparators on the eager evaluation path."""
from importlib import import_module
from pathlib import Path
import time

import torch

from experiments.working_memory.integrity import tensor_hash, worker_weights
from looplora import run
from looplora.shared_loop.vllm import engine_for
from .evaluate import evaluation_sources, verify_rows
from .protocol import ROOT, check_data, digest, read, recipe, reference, sources
from .validation import verify_predictions

LABELS = ("sd-lora", "final-fisher", "ours-rank8")


def replay_groups():
    for b, n, stride in (("trace", 8, 2), ("crg", 10, 5)):
        for key in LABELS:
            for i in range(1, n+1, stride):
                yield b, key, tuple(range(i, i+stride))


def merged(weight, state, method):
    branches = state["all"]["branches"]
    values = [{k: x.to(device=weight.device, dtype=torch.float32) for k, x in branch.items()} for branch in branches]
    if method == "sd_lora":
        delta = torch.zeros_like(weight, dtype=torch.float32)
        for v in values:
            delta += (v["b"] * v["c"]) @ v["a"]
    elif method == "shared_fisher_lora":
        delta = torch.cat([v["b"] for v in values], 1) @ torch.cat([v["a"] for v in values])
    else:
        raise ValueError("Expected SD-LoRA or shared Fisher.")
    return (weight.float()+delta).to(weight)


def directory(bench, arm):
    return ROOT / "controls" / "ouro" / bench / arm


def marker(bench, arm, i):
    return directory(bench, arm) / f"stage-{i}.json"


def archived(bench, arm, stage, release):
    if arm not in LABELS:
        raise ValueError(arm)
    archive = import_module("experiments.loop-interventions-seed11.inputs")
    cfg = archive.config("ouro", bench, arm)
    aligned = recipe("ouro", bench, "lag")
    for key in ("manifest", "eval_cap", "eval_split", "eval_seed", "eval_batch", "max_new_tokens", "max_length",
                "vllm_max_num_seqs", "vllm_max_num_batched_tokens", "train_depth", "eval_backend", "order"):
        if getattr(cfg, key) != getattr(aligned, key):
            raise ValueError(f"Non-aligned {bench} {arm} {key}.")
    path, sha = archive.checkpoint("ouro", bench, arm, stage)
    binding = dict(archive=arm, release=release, benchmark=bench, stage=stage, depth=4, checkpoint_sha256=sha,
                   archived_config=digest(archive.record("ouro", bench, arm)["config"]),
                   code=sources("experiments/shared_loop/controls.py"), inference=evaluation_sources())
    return cfg, path, binding


@torch.inference_mode()
def evaluate(bench, arm, stages, release):
    from safetensors import safe_open

    cfg, _, _ = archived(bench, arm, stages[0], release)
    check_data(recipe("ouro", bench, "lag"), bench, ["test"])
    data, _ = reference("ouro", bench, "lora")
    engine = engine_for(cfg, len(data["order"]))
    runner = engine.engine.llm_engine.model_executor.driver_worker.worker.model_runner
    for i in stages:
        then = time.monotonic()
        dest = marker(bench, arm, i)
        _, path, binding = archived(bench, arm, i, release)
        if dest.exists():
            if read(dest)["binding"] != binding:
                raise ValueError("Stale control.")
            continue
        if run.dataset_hash(path) != binding["checkpoint_sha256"]:
            raise ValueError("Control checkpoint hash mismatch.")
        state = torch.load(path, map_location="cpu", weights_only=True)
        if state["done"] != i:
            raise ValueError("Wrong stage.")
        engine.restore(state["bank"])
        expected = {}
        with safe_open(engine.weights, framework="pt", device="cpu") as source:
            for name, layer in state["bank"].items():
                _, idx, key = name.split(".")
                weight = source.get_tensor(f"model.layers.{idx}.self_attn.{key}.weight").cuda()
                expected[name] = tensor_hash(merged(weight, layer, cfg.method))
        del state
        if len(expected) != 48 or worker_weights(runner, "ouro") != expected:
            raise ValueError("Wrong reference Q/V merge.")
        out = dest.parent / "predictions" / f"stage-{i}"
        out.mkdir(parents=True, exist_ok=True)
        scores = run.evaluate_scores(cfg, Path(cfg.manifest), {4:data["order"]}, engine.predict_details,
                                     prediction_dir=out)["4"]
        verify_rows(data["samples"], scores, dict.fromkeys(scores, {}), 0)
        run.write_json(dest, dict(binding=binding, scores=scores, weights=expected, seconds=time.monotonic()-then))
        run.event("eager_reference", stage=i, bench=bench, arm=arm, seconds=time.monotonic()-then)


def verify(release):
    for bench, arm, stages in replay_groups():
        for i in stages:
            cfg, path, binding = archived(bench, arm, i, release)
            dest = marker(bench, arm, i)
            info = read(dest)
            if (binding != info["binding"] or len(info["weights"]) != 48
                    or run.dataset_hash(path) != binding["checkpoint_sha256"]):
                raise ValueError("Control evidence mismatch.")
            scores = info["scores"]
            ref = reference("ouro", bench, "lora")[0]["samples"]
            verify_rows(ref, scores, dict.fromkeys(scores, {}), 0)
            verify_predictions(dest.parent / "predictions" / f"stage-{i}", cfg, scores)
