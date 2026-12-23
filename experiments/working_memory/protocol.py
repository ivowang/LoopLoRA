"""Native-depth study settings inherited from the paper's LoRA and InfLoRA runs."""

from contextlib import contextmanager
from dataclasses import asdict, replace
from functools import lru_cache
import hashlib
from importlib import import_module
import json
import os
from pathlib import Path

import torch

from looplora import run
from looplora.backends import load_backend

HERE = Path(__file__).resolve().parent
ROOT = Path(os.environ.get("LOOPLORA_MEMORY_ROOT", "/data0/ziyi/looplora/working-memory-seed11"))
MODELS = {"ouro": (2048, 256, 4), "inkling": (2304, 120, 3)}
BENCHES = ("trace", "crg")
ARMS = ("wm", "wm-lora", "wm-inflora")
LABEL = {"wm": "Ours", "wm-lora": "Ours + LoRA", "wm-inflora": "Ours + InfLoRA"}
RADIUS = .02
LR = .0003


def read(path):
    return json.loads(Path(path).read_bytes())


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


@lru_cache(maxsize=12)
def reference(model, bench, arm):
    if model not in MODELS or bench not in BENCHES or arm not in ("lora", "inflora", "ours-rank8"):
        raise ValueError("Unknown control.")
    if (model, bench) == ("ouro", "crg"):
        data = read(HERE.parent / "trace-crg-shared-fisher-seed11/report/summary.json")["benchmarks"]["crg"]
        return data, data["methods"][arm]
    data = read(HERE.parent / "trace-native-ce-seed11/report" / f"{model}-{bench}/{arm}.json")
    return data, data["run"]


def recipe(model, bench, arm, *, dev=False):
    if arm not in ARMS:
        raise ValueError("Unknown treatment.")
    # The base config supplies the existing evaluator/fold recipe. Only wm-lora and wm-inflora
    # construct a bank. The standalone treatment has no Q/V adapters.
    method = "inflora" if arm == "wm-inflora" else "lora"
    data, record = reference(model, bench, method)
    cfg = run.Config(**record["config"])
    if (cfg.seed != 11 or cfg.auxiliary_depth_weight or cfg.method != method or cfg.rank != 8
            or cfg.model != model or cfg.train_depth != MODELS[model][2]
            or cfg.eval_backend != "vllm" or cfg.eval_seed != 3417 or cfg.eval_cap
            or not cfg.full_task_grid or cfg.eval_split != "test" or cfg.stage_limit
            or cfg.effective_batch != 16 or cfg.epochs != (5 if bench == "trace" else 3)
            or cfg.train_cap != (1000 if bench == "trace" else 1600) or cfg.calibration_cap != 128
            or cfg.learning_rate != (.0005 if method == "inflora" else LR)
            or (cfg.max_length, cfg.max_new_tokens) != (2048, 0)
            or len(data["order"]) != (8 if bench == "trace" else 10)):
        raise ValueError("Unexpected archived recipe.")
    folder = (ROOT / "preflight" if dev else ROOT) / model / bench / arm
    cfg = replace(cfg, run_dir=str(folder), panel_cap=0, panel_all_stages=False,
                  deferred_evaluation=True, keep_stages=True)
    if dev:
        cfg = replace(cfg, train_cap=32, calibration_cap=8, epochs=1, stage_limit=2, eval_cap=6,
                      eval_split="dev", max_new_tokens=12)
    cfg.validate()
    return cfg


def order(cfg, bench):
    tasks = reference(cfg.model, bench, cfg.method)[0]["order"]
    return tasks[:cfg.stage_limit] if cfg.stage_limit else tasks


def sources(*names):
    paths = [HERE / f"{name}.py" for name in names]
    paths += [HERE / "protocol.py", HERE / "features.py", HERE / "probe.py", HERE.parents[1] / "looplora/memory/controller.py"]
    return {str(p.relative_to(HERE.parents[1])): run.dataset_hash(p) for p in paths}


def spec(cfg, bench, arm):
    h, p, _ = MODELS[cfg.model]
    return {"arm": arm, "benchmark": bench, "controller_lr": LR, "radius": RADIUS, "hidden": h, "width": p,
            "qv": None if arm == "wm" else cfg.method, "native_recipe": asdict(cfg),
            "order": order(cfg, bench), "manifest_sha256": run.dataset_hash(Path(cfg.manifest)),
            "baseline_sha256": digest(reference(cfg.model, bench, cfg.method)[1])}


def check_data(cfg, bench, splits):
    manifest = Path(cfg.manifest)
    data = read(manifest)
    if data["orders"][cfg.order] != reference(cfg.model, bench, cfg.method)[0]["order"]:
        raise ValueError("Task order differs from reference.")
    for task in order(cfg, bench):
        for split in splits:
            run.verify_split_hash(manifest, data, task, split)
            if split in ("train", "test"):
                expected = reference(cfg.model, bench, cfg.method)[0]["samples"][task][f"{split}_sha256"]
                if run.dataset_hash(manifest.parent / task / f"{split}.jsonl") != expected:
                    raise ValueError(f"{task}/{split} differs from the published data.")


def device_load(path, device="cpu"):
    return torch.load(path, map_location=device, weights_only=True)


@contextmanager
def native_backend(cfg, *, training):
    info = {}
    torch.manual_seed(cfg.seed)
    if cfg.model == "inkling":
        ink = import_module("experiments.inkling-fisher-ablation-seed11.runner")
        proof = ink.admission()
        info["preflight_sha256"] = run.dataset_hash(ink.PROOF / "receipt.json")
        backend, info["weights"] = ink.STORAGE.load_packed(ink.BASE.MODEL_SNAPSHOT, ink.CACHE, cfg.device,
                                                           torch.bfloat16, checkpointing=True)
        if training:
            with ink.PACK.relative_runtime.activate(backend, proof, info):
                yield backend, info
            ink.PACK.relative_runtime.verify_binding(info, info["preflight_sha256"])
        else:
            yield backend, info
    else:
        backend = load_backend(cfg.model, cfg.device, torch.bfloat16, cfg.cache_dir, checkpointing=training)
        yield backend, info

