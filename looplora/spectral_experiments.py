"""Prepare spectral-band TRACE experiments for the existing four-GPU sweep."""

import argparse
from dataclasses import asdict, replace
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import math
from pathlib import Path
import tempfile

from looplora.data import ORDERS
from looplora.run import Config, dataset_hash, read_frozen_reference, signature_for_evaluation


DEFAULT_MANIFEST = Path.home() / ".cache/looplora/data/trace-seed11/manifest.json"
ARCHITECTURE_METHODS = ("spectral_unprotected", "spectral_reverse", "spectral_independent", "static")
TRACE_METHODS = ("looplora_spectral", "sd_lora")
DEV_METHODS = (*ARCHITECTURE_METHODS, *TRACE_METHODS, "spectral_diag", "o_lora", "inflora")
PROTECTED_METHODS = {"looplora_spectral", "spectral_diag"}
PROVENANCE = "provenance.jsonl"


def config_bytes(payload):
    return (json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False) + "\n").encode()


def verified_manifest(path, stage_limit, development):
    contents = path.read_bytes()
    data = json.loads(contents)
    order = tuple(ORDERS["trace"]["order1"])
    if (data.get("suite") != "trace" or data.get("seed") != 11 or
            tuple(data.get("orders", {}).get("order1", ())) != order):
        raise ValueError("Use the TRACE order1, seed 11 data manifest.")
    if not 0 <= stage_limit <= len(order):
        raise ValueError(f"Stage limit must be between 0 and {len(order)}.")
    tasks = order[:stage_limit] if stage_limit else order
    splits = ("train", "calibration", "dev", "test") if development else ("train", "calibration", "test")
    for task in tasks:
        for split in splits:
            relative = f"{task}/{split}.jsonl"
            expected = data["tasks"][task]["splits"][split]["sha256"]
            if dataset_hash(path.parent / relative) != expected:
                raise ValueError(f"Split file differs from its manifest: {relative}")
    return tasks, hashlib.sha256(contents).hexdigest()


def method_overrides(values, methods, flag, *, allow_zero=False):
    overrides = {}
    for entry in values:
        method, equals, text = entry.partition("=")
        if not equals or method not in methods or method in overrides:
            raise ValueError(f"{flag} needs one METHOD=VALUE per selected method, got {entry!r}.")
        value = float(text)
        if not math.isfinite(value) or value < 0 or (not allow_zero and value == 0):
            raise ValueError(f"Invalid {flag} value for {method}: {text}")
        overrides[method] = value
    return overrides


def make_configs(args, tasks, manifest_sha):
    development = args.group.startswith("dev")
    frozen = args.group.endswith("-frozen")
    protocol = "dev" if development else "trace"
    base = Config(
        manifest=str(args.manifest), run_dir="", order="order1", model="ouro", method="frozen",
        train_depth=4, depths=(2, 4), primary_depths=(2, 4) if development else (4,),
        seed=11, stage_limit=args.stage_limit, rank=8, max_length=args.max_length,
        eval_split="dev" if development else "test", exclude_test_prompt_duplicates=development,
        eval_cap=args.eval_cap, panel_cap=256, eval_batch=args.eval_batch, eval_cache_gib=args.eval_cache_gib,
        eval_all_stages=args.eval_all_stages, panel_all_stages=not development, dtype="bfloat16",
    )
    evaluation = signature_for_evaluation(base, manifest_sha)
    reference_key = hashlib.sha256(config_bytes({"evaluation": evaluation, "tasks": tasks})).hexdigest()[:12]
    frozen_dir = args.runs / f"spectral-{protocol}-frozen-{reference_key}"
    if frozen:
        if (args.frozen_reference or args.methods or args.method_learning_rate
                or args.baseline_strength or args.initial_stage_checkpoint):
            raise ValueError("Prepare a frozen reference without method overrides or an external reference.")
        return [replace(base, run_dir=str(frozen_dir))], evaluation

    allowed = DEV_METHODS if development else TRACE_METHODS
    methods = args.methods or TRACE_METHODS
    if len(set(methods)) != len(methods) or not set(methods).issubset(allowed):
        raise ValueError(f"Choose distinct methods for {args.group} from {', '.join(allowed)}.")
    if not development and (len(args.learning_rate) != 1 or len(args.relative_strength) != 1):
        raise ValueError("TRACE test evaluation requires one selected learning rate and strength per method.")
    if args.initial_stage_checkpoint and (not development or not set(methods).issubset(PROTECTED_METHODS)):
        raise ValueError("A shared stage-one checkpoint is for the protected development arms.")
    if args.defer_evaluation and (development or args.frozen_reference is None):
        raise ValueError("Deferred TRACE evaluation requires an existing explicit frozen reference.")
    learning_rates = method_overrides(args.method_learning_rate, methods, "--method-learning-rate")
    baseline_strengths = method_overrides(args.baseline_strength, set(methods) & {"o_lora"}, "--baseline-strength",
                                          allow_zero=True)
    if args.inline_reference and (not development or args.frozen_reference):
        raise ValueError("Inline reference is for development runs without an external reference.")
    reference = None if args.inline_reference else args.frozen_reference or frozen_dir / "results.json"
    scores = read_frozen_reference(reference, evaluation) if reference else None
    if args.defer_evaluation and scores is None:
        raise ValueError("Publish the evaluation-matched frozen result before deferred TRACE training.")
    if scores is not None and any(set(tasks).difference(scores.get(str(depth), {})) for depth in base.depths):
        raise ValueError("Frozen reference does not cover every requested task and depth.")
    common = replace(
        base, train_cap=args.train_cap, calibration_cap=args.calibration_cap, micro_batch=args.micro_batch,
        effective_batch=16, calibration_batch=args.calibration_batch, probe_width=args.probe_width,
        epochs=args.epochs, auxiliary_depth_weight=args.auxiliary_depth_weight,
        frozen_reference=str(reference) if reference else None,
        activation_checkpointing=args.activation_checkpointing, keep_stages=development or args.keep_stages,
        spectral_sigma_lr_scale=args.spectral_sigma_lr_scale, spectral_warmup=args.spectral_warmup,
        spectral_ramp=args.spectral_ramp, spectral_history_rank=args.spectral_history_rank,
        microbatch_tokens=args.microbatch_tokens,
        initial_stage_checkpoint=str(args.initial_stage_checkpoint) if args.initial_stage_checkpoint else None,
        deferred_evaluation=args.defer_evaluation,
    )
    configs = []
    for method in methods:
        rates = (learning_rates[method],) if method in learning_rates else tuple(dict.fromkeys(args.learning_rate))
        if method in PROTECTED_METHODS:
            strengths = tuple(dict.fromkeys(args.relative_strength))
        else:
            strengths = (baseline_strengths.get(method, 0.5 if method == "o_lora" else 0.0),)
        for rate in rates:
            for strength in strengths:
                spectral = method.startswith("spectral_") or method in PROTECTED_METHODS
                config = replace(common, method=method, learning_rate=rate, strength=strength,
                                 continuation="zero" if spectral else "last",
                                 sd_amplitude_lr=args.sd_amplitude_lr if method == "sd_lora" else 0.)
                run_key = hashlib.sha256(config_bytes({"config": asdict(config), "manifest_sha256": manifest_sha}))
                name = f"spectral-{protocol}-{method}-{run_key.hexdigest()[:12]}"
                configs.append(replace(config, run_dir=str(args.runs / name)))
    return configs, evaluation


def write_queue(queue, configs, provenance):
    files = {}
    for index, config in enumerate(configs):
        config.validate()
        name = f"{index:03d}-{Path(config.run_dir).name}.json"
        files[name] = config_bytes(asdict(config))
    provenance["config_sha256"] = {name: hashlib.sha256(contents).hexdigest() for name, contents in files.items()}
    queue.mkdir(parents=True, exist_ok=True)
    with (queue / ".prepare.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if any(path.name not in files for path in queue.glob("*.json")):
            raise ValueError(f"Existing configurations in {queue} differ from this selection. Use a different queue.")
        for name, contents in files.items():
            target = queue / name
            if target.exists() and target.read_bytes() != contents:
                raise ValueError(f"Existing configuration differs: {target}")
        record = queue / PROVENANCE
        if record.exists():
            recorded = json.loads(record.read_bytes())
            recorded.pop("prepared_utc", None)
            if recorded != provenance:
                raise ValueError(f"Existing provenance differs: {record}")
        else:
            stamp = datetime.now(timezone.utc).isoformat(timespec="seconds")
            contents = json.dumps(provenance | {"prepared_utc": stamp}, ensure_ascii=False, sort_keys=True,
                                  allow_nan=False) + "\n"
            files[PROVENANCE] = contents.encode()
        for name, contents in files.items():
            target = queue / name
            if not target.exists():
                with tempfile.NamedTemporaryFile(dir=queue, delete=False) as handle:
                    temporary = Path(handle.name)
                    handle.write(contents)
                try:
                    temporary.replace(target)
                finally:
                    temporary.unlink(missing_ok=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("group", choices=("dev", "dev-frozen", "trace", "trace-frozen"))
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--queue", type=Path, required=True)
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--methods", nargs="+")
    parser.add_argument("--learning-rate", type=float, nargs="+", default=[1e-4])
    parser.add_argument("--relative-strength", "--strength", type=float, nargs="+", default=[1.0],
                        help="Fisher penalty multipliers for the joint and diagonal spectral methods.")
    parser.add_argument("--method-learning-rate", metavar="METHOD=RATE", action="append", default=[])
    parser.add_argument("--baseline-strength", metavar="o_lora=VALUE", action="append", default=[])
    parser.add_argument("--frozen-reference", type=Path, help="Override the evaluation-matched frozen results path.")
    parser.add_argument("--inline-reference", action="store_true", help="Evaluate stage zero in each dev run.")
    parser.add_argument("--selected-from", type=Path, nargs="+", default=[], help="Record files used for dev selection.")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--stage-limit", type=int, help="Run a prefix of the same order1 manifest.")
    parser.add_argument("--train-cap", type=int, default=1000)
    parser.add_argument("--calibration-cap", type=int, default=128)
    parser.add_argument("--probe-width", type=int, default=8)
    parser.add_argument("--max-length", type=int, default=2048)
    parser.add_argument("--micro-batch", type=int, default=16)
    parser.add_argument("--microbatch-tokens", type=int, default=8192)
    parser.add_argument("--calibration-batch", type=int, default=4)
    parser.add_argument("--eval-batch", type=int, default=64)
    parser.add_argument("--eval-cache-gib", type=float, default=12.)
    parser.add_argument("--eval-cap", type=int, default=0)
    parser.add_argument("--eval-all-stages", action="store_true")
    parser.add_argument("--keep-stages", action="store_true")
    parser.add_argument("--defer-evaluation", action="store_true")
    parser.add_argument("--auxiliary-depth-weight", type=float, default=0.2)
    parser.add_argument("--spectral-sigma-lr-scale", type=float, default=20.)
    parser.add_argument("--sd-amplitude-lr", type=float, default=.008)
    parser.add_argument("--spectral-warmup", type=float, default=0.10)
    parser.add_argument("--spectral-ramp", type=float, default=0.10)
    parser.add_argument("--spectral-history-rank", type=int, default=24)
    parser.add_argument("--initial-stage-checkpoint", type=Path)
    parser.add_argument("--activation-checkpointing", action=argparse.BooleanOptionalAction, default=True)
    args = parser.parse_args(argv)

    if args.stage_limit is None:
        args.stage_limit = 2 if args.group.startswith("dev") else 0
    if any(value < 0 for value in (args.train_cap, args.calibration_cap, args.eval_cap)):
        parser.error("Example caps must be nonnegative.")
    if any(value < 1 for value in (args.epochs, args.probe_width, args.spectral_history_rank)) or not 1 <= args.micro_batch <= 16:
        parser.error("Epochs, probe width, and history rank must be positive, with a microbatch between 1 and 16.")
    positive = (*args.learning_rate, args.spectral_sigma_lr_scale, args.sd_amplitude_lr, args.eval_cache_gib)
    nonnegative = (*args.relative_strength, args.auxiliary_depth_weight, args.spectral_warmup, args.spectral_ramp)
    if any(not math.isfinite(value) or value <= 0 for value in positive):
        parser.error("Learning rates, singular-value scale, and evaluation memory must be positive and finite.")
    if any(not math.isfinite(value) or value < 0 for value in nonnegative) or args.spectral_warmup + args.spectral_ramp >= 1:
        parser.error("Use nonnegative finite weights and leave a positive fraction for hard-band training.")
    try:
        args.manifest = args.manifest.resolve()
        args.runs = args.runs.resolve()
        if args.frozen_reference:
            args.frozen_reference = args.frozen_reference.resolve()
        if args.initial_stage_checkpoint:
            args.initial_stage_checkpoint = args.initial_stage_checkpoint.resolve()
            args.selected_from.append(args.initial_stage_checkpoint)
        tasks, manifest_sha = verified_manifest(args.manifest, args.stage_limit, args.group.startswith("dev"))
        configs, evaluation = make_configs(args, tasks, manifest_sha)
        selected_from = [{"path": str(path.resolve()), "sha256": dataset_hash(path)} for path in args.selected_from]
        provenance = {"group": args.group, "order": "order1", "tasks": list(tasks), "seed": 11,
                      "manifest": str(args.manifest), "manifest_sha256": manifest_sha, "evaluation": evaluation,
                      "selected_from": selected_from, "frozen_reference": configs[0].frozen_reference}
        write_queue(args.queue, configs, provenance)
    except (KeyError, OSError, ValueError) as error:
        parser.error(str(error))
    print(f"Prepared {len(configs)} configurations in {args.queue.resolve()}.")
    print(f"Provenance is recorded in {(args.queue / PROVENANCE).resolve()}.")
    if configs[0].frozen_reference:
        print(f"Frozen results path is {configs[0].frozen_reference}.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
