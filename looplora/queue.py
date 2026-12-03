"""Create portable per-run JSON files for the four-GPU experiment queue."""

import argparse
from dataclasses import asdict
import json
from pathlib import Path

from looplora.run import Config


PRESETS = {
    "pilot": {"model": "ouro", "orders": ("forward", "reverse"), "depth": 4, "depths": (2, 4),
              "primary": (2, 4), "seeds": (11,), "methods": ("looplora", "static_fisher", "uniform", "seq_dropout"),
              "split": "dev", "cap": 256},
    "trace": {"model": "ouro", "orders": ("order1",), "depth": 4, "depths": (2, 4, 6, 8),
              "primary": (4, 8), "seeds": (11,),
              "methods": ("looplora", "sd_lora", "o_lora", "inflora"), "split": "test", "cap": 0},
    "trace_ablate": {"model": "ouro", "orders": ("order1",), "depth": 4, "depths": (2, 4, 6, 8),
                     "primary": (4, 8), "seeds": (11, 22, 33),
                     "methods": ("static", "static_uniform", "temporal", "temporal_frozen", "step_fisher", "own_fisher",
                                 "latest_fisher", "bins", "seq", "dict_dropout", "per_step", "per_step_equal", "o_lora"),
                     "split": "test", "cap": 0},
    "huginn": {"model": "huginn", "orders": ("order1",), "depth": 8, "depths": (4, 8, 16, 32),
               "primary": (8, 32), "seeds": (11, 22, 33), "methods": ("looplora", "static_fisher", "uniform"),
               "split": "test", "cap": 0},
    "long15": {"model": "ouro", "orders": ("order4",), "depth": 4, "depths": (2, 4, 6, 8),
               "primary": (4, 8), "seeds": (11, 22, 33), "methods": ("looplora", "static_fisher", "uniform"),
               "split": "test", "cap": 0},
}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--preset", required=True, choices=tuple(PRESETS))
    p.add_argument("--manifest", required=True, type=Path)
    p.add_argument("--queue", required=True, type=Path)
    p.add_argument("--runs", required=True, type=Path)
    p.add_argument("--methods", nargs="+")
    p.add_argument("--seeds", type=int, nargs="+")
    p.add_argument("--orders", nargs="+")
    p.add_argument("--train-depth", type=int)
    p.add_argument("--depths", type=int, nargs="+")
    p.add_argument("--primary-depths", type=int, nargs="+")
    p.add_argument("--train-cap", type=int, default=0)
    p.add_argument("--calibration-cap", type=int, default=0)
    p.add_argument("--eval-cap", type=int)
    p.add_argument("--epochs", type=int, default=1)
    p.add_argument("--strength", type=float,
                   help="Override the method default (0.5 for O-LoRA and 0.01 for Fisher).")
    p.add_argument("--learning-rate", type=float, default=1e-4)
    p.add_argument("--half-life", type=float, default=2.)
    p.add_argument("--max-length", type=int, default=2048)
    p.add_argument("--micro-batch", type=int, default=4)
    p.add_argument("--effective-batch", type=int, default=16)
    p.add_argument("--eval-batch", type=int, default=16)
    p.add_argument("--calibration-batch", type=int, default=4)
    p.add_argument("--frozen-reference", type=Path)
    p.add_argument("--activation-checkpointing", action="store_true")
    a = p.parse_args()
    preset = PRESETS[a.preset]
    manifest = json.loads(a.manifest.read_text(encoding="utf-8"))
    for order in a.orders or preset["orders"]:
        if order not in manifest["orders"]:
            p.error(f"{order} is missing in the data manifest.")
    a.queue.mkdir(parents=True, exist_ok=True)
    configs = {}
    for seed in a.seeds or preset["seeds"]:
        for order in a.orders or preset["orders"]:
            for method in a.methods or preset["methods"]:
                name = f"{a.preset}-{order}-{seed:04d}-{method}"
                default_strength = 0.5 if method == "o_lora" else Config.strength
                cfg = Config(
                    manifest=str(a.manifest.resolve()), run_dir=str((a.runs / name).resolve()),
                    order=order, model=preset["model"], method=method, seed=seed,
                    train_depth=a.train_depth or preset["depth"], depths=a.depths or preset["depths"],
                    primary_depths=a.primary_depths or preset["primary"], eval_split=preset["split"],
                    train_cap=a.train_cap, calibration_cap=a.calibration_cap,
                    eval_cap=preset["cap"] if a.eval_cap is None else a.eval_cap,
                    epochs=a.epochs, learning_rate=a.learning_rate,
                    strength=default_strength if a.strength is None else a.strength, half_life=a.half_life,
                    max_length=a.max_length, micro_batch=a.micro_batch, effective_batch=a.effective_batch,
                    eval_batch=a.eval_batch, calibration_batch=a.calibration_batch,
                    frozen_reference=str(a.frozen_reference.resolve()) if a.frozen_reference and method != "frozen" else None,
                    activation_checkpointing=a.activation_checkpointing,
                )
                cfg.validate()
                path = a.queue / f"{len(configs):04d}-{name}.json"
                text = json.dumps(asdict(cfg), indent=2, sort_keys=True) + "\n"
                if path.exists() and path.read_text(encoding="utf-8") != text:
                    p.error(f"Config already exists with different content: {path}")
                configs[path] = text
    if a.preset == "trace":
        extras = sorted(set(a.queue.glob("*.json")) - configs.keys())
        if extras:
            p.error(f"Queue contains an existing configuration outside this selection: {extras[0]}. "
                    "Use a separate queue directory for this TRACE comparison.")
    for path, text in configs.items():
        path.write_text(text, encoding="utf-8")
    print(f"Wrote {len(configs)} configurations to {a.queue}.")


if __name__ == "__main__":
    main()
