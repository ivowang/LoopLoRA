"""Reconstruct the exact archived recipe before making a new treatment directory."""
from dataclasses import asdict, dataclass, replace
from functools import lru_cache
import os
from pathlib import Path

from experiments.working_memory.protocol import BENCHES, MODELS, digest, read
from looplora import run

HERE = Path(__file__).resolve().parent
ROOT = Path(os.environ.get("LOOPLORA_SHARED_ROOT", "/data0/ziyi/looplora/shared-loop-seed11"))
HOSTS = {"": None, "-sd-lora": "sd_lora", "-lora": "lora", "-inflora": "inflora"}
CORE = ("lag-sd-lora", "lag", "lag-lora", "lag-inflora")
CONTROLS = ("protect-sd-lora", "single", "now2", "protect-inflora", "lag-block", "now2-block",
            "lag-free", "now2-free", "now2-sd-lora", "lag-block-sd-lora")
LR = .0003
RANK = 5


@dataclass(frozen=True)
class Treatment:
    kind: str
    host: str | None
    mode: str

    @property
    def strength(self):
        return 0.0 if self.mode == "free" else 1.0


TREATMENTS = {kind + flag + suffix: Treatment(kind, method, mode)
              for kind in ("lag", "now2", "depth")
              for flag, mode in (("", "joint"), ("-free", "free"), ("-block", "block"))
              for suffix, method in HOSTS.items()}
for label, host in HOSTS.items():
    if host:
        TREATMENTS["single" if host == "lora" else "protect" + label] = Treatment("single", host, "joint")
        TREATMENTS["native" + label] = Treatment("single", host, "free")
ARMS = tuple(TREATMENTS)


def treatment(arm):
    if arm not in TREATMENTS:
        raise ValueError(f"Unknown treatment {arm}")
    return TREATMENTS[arm]


@lru_cache(None)
def reference(model, bench, method):
    if model not in MODELS or bench not in BENCHES or method not in ("lora", "inflora", "sd_lora"):
        raise ValueError("Unsupported reference.")
    label = method.replace("_", "-")
    if (model, bench) == ("ouro", "crg"):
        data = read(HERE.parent / "trace-crg-shared-fisher-seed11/report/summary.json")["benchmarks"]["crg"]
        return data, data["methods"][label]
    data = read(HERE.parent / "trace-native-ce-seed11/report" / f"{model}-{bench}/{label}.json")
    return data, data["run"]


def order(cfg, bench):
    tasks = reference(cfg.model, bench, cfg.method)[0]["order"]
    return tasks[:cfg.stage_limit] if cfg.stage_limit else tasks


def recipe(model, bench, arm, *, dev=False):
    method = treatment(arm).host or "lora"
    data, record = reference(model, bench, method)
    cfg = run.Config(**record["config"])
    expected = {"seed": 11, "auxiliary_depth_weight": 0., "method": method, "rank": 8, "model": model,
                "train_depth": MODELS[model][2], "eval_backend": "vllm", "eval_seed": 3417, "eval_cap": 0,
                "full_task_grid": True, "eval_split": "test", "stage_limit": 0, "effective_batch": 16,
                "epochs": 5 if bench == "trace" else 3, "train_cap": 1000 if bench == "trace" else 1600,
                "calibration_cap": 128, "max_length": 2048, "max_new_tokens": 0,
                "learning_rate": {"lora": LR, "sd_lora": .001, "inflora": .0005}[method],
                "sd_amplitude_lr": .008 if method == "sd_lora" else 0.,
                "order": "order1" if bench == "trace" else "algorithmic"}
    for k, value in expected.items():
        if getattr(cfg, k) != value:
            raise ValueError(f"Unexpected archived {k} in {model}/{bench}/{method}.")
    if len(data["order"]) != (8 if bench == "trace" else 10):
        raise ValueError("Incomplete order.")
    folder = (ROOT / "preflight" if dev else ROOT) / model / bench / arm
    cfg = replace(cfg, run_dir=str(folder), panel_cap=0, panel_all_stages=False,
                  deferred_evaluation=True, keep_stages=True)
    if dev:
        cfg = replace(cfg, train_cap=32, calibration_cap=8, epochs=1, stage_limit=3, eval_cap=8,
                      eval_split="dev", max_new_tokens=12)
    cfg.validate()
    return cfg


def spec(cfg, bench, arm):
    t = treatment(arm)
    return dict(benchmark=bench, arm=arm, kind=t.kind, qv=t.host, mode=t.mode, strength=t.strength,
                shared_rank=0 if t.kind == "single" else RANK, shared_lr=LR, scale=1.,
                native_recipe=asdict(cfg), order=order(cfg, bench),
                manifest_sha256=run.dataset_hash(Path(cfg.manifest)),
                baseline_sha256=digest(reference(cfg.model, bench, cfg.method)[1]))


def check_data(cfg, bench, splits):
    manifest = Path(cfg.manifest)
    data = read(manifest)
    ref = reference(cfg.model, bench, cfg.method)[0]
    if data["orders"][cfg.order] != ref["order"]:
        raise ValueError("Different archive order.")
    for task in order(cfg, bench):
        for split in splits:
            run.verify_split_hash(manifest, data, task, split)
            if split in ("train", "test"):
                expected = ref["samples"][task][f"{split}_sha256"]
                if run.dataset_hash(manifest.parent / task / f"{split}.jsonl") != expected:
                    raise ValueError(f"Changed {task}/{split}.")


def verify_budget(cfg, bench, arm, stage, stats):
    t = treatment(arm)
    ref = reference(cfg.model, bench, cfg.method)[1]["training"][str(stage)]
    for k in ("task", "train_examples", "example_exposures", "updates", "tokens", "padded_tokens"):
        if stats[k] != ref[k]:
            raise ValueError(f"Budget differs at {stage}/{k}: {stats[k]} vs {ref[k]}.")
    if [e["tokens"] for e in stats["epochs"]] != ref["target_tokens_by_epoch"]:
        raise ValueError("Different per-epoch token counts.")
    shared = 0 if t.kind == "single" else {"ouro": 1474560, "inkling": 768000}[cfg.model]
    if stats["shared_parameters"] != shared or stats["count"] != stage:
        raise ValueError("Incorrect statistic count or shared parameter budget.")
    host = stats["trainable_parameters"] - shared
    if t.host == "inflora":
        for k in ("initialize_tokens", "memory_tokens", "threshold"):
            if stats["inflora"][k] != ref["inflora"][k]:
                raise ValueError(f"Unexpected InfLoRA {k}.")
        if not 0 < host <= cfg.rank * (98304 if cfg.model == "ouro" else 49152):
            raise ValueError("InfLoRA active rank outside nominal bound.")
    elif host != (ref["trainable_parameters"] if t.host else 0):
        raise ValueError("Unexpected native parameter count.")


def sources(*paths):
    root = HERE.parents[1]
    return {name: run.dataset_hash(root / name) for name in paths}


def signature(cfg, bench, arm):
    return digest({"config": spec(cfg, bench, arm), "base": run.source_hash(), "training": sources(
        "experiments/shared_loop/protocol.py", "experiments/shared_loop/train.py",
        "looplora/shared_loop/runtime.py", "looplora/shared_loop/penalty.py",
        "experiments/working_memory/train.py", "experiments/working_memory/protocol.py",
        "experiments/working_memory/integrity.py", "experiments/trace-native-ce-seed11/relative_runtime.py",
        "experiments/trace-native-ce-seed11/inkling_storage.py")})
