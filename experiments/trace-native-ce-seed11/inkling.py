"""Run the complete TRACE comparison on Inkling with only the terminal CE."""

import argparse
from dataclasses import replace
from importlib import import_module
import os
from pathlib import Path
from shutil import copyfile
import signal
import sys
from tempfile import NamedTemporaryFile
from types import SimpleNamespace
from unittest.mock import patch

from looplora.deferred import _evaluator_identity, _read_json, finalize
from looplora.inkling import INKLING_WEIGHT_SHA256, verified_weight_digest
from looplora.prompt_evaluation import cached_inputs, finalize_prompt, query_signature
from looplora.prompt_runtime import PromptConfig, load_prompt_config
from looplora.prompt_train import checkpoint_identity
from looplora.reproduce import require_digest, write_if_unset
from looplora.run import dataset_hash, signature_for_evaluation, source_hash, write_json


LEGACY = "experiments.inkling-mini-trace-crg-seed11"
BASE = import_module(f"{LEGACY}.runner")
PREFLIGHT = import_module(f"{LEGACY}.preflight")
REPORT = import_module(f"{LEGACY}.report")
MODULE = f"{__package__}.inkling"
TRACE = "trace"
ARMS = BASE.ARMS
ORDER = BASE.TASKS[TRACE]
OUTPUT = BASE.DATA_ROOT / "trace-native-ce-seed11" / "inkling"
CANARY_RUNNER = SimpleNamespace(
    TASKS={TRACE: ORDER}, ARMS=ARMS, PROMPT_ARMS=BASE.PROMPT_ARMS,
    config_path=BASE.config_path, settings_payload=BASE.settings_payload,
    MODEL_SNAPSHOT=BASE.MODEL_SNAPSHOT,
)
CANARY_PHASES = {
    "frozen": PREFLIGHT.frozen, "train": PREFLIGHT.train,
    "adapters": PREFLIGHT.check_adapters, "prompts": PREFLIGHT.check_prompts,
}


def recipe(root, arm):
    archived = BASE.recipe(root, TRACE, arm)
    training = archived.training if isinstance(archived, PromptConfig) else archived
    native = replace(training, auxiliary_depth_weight=0., initial_stage_checkpoint=None)
    return replace(archived, training=native) if isinstance(archived, PromptConfig) else native


def report_recipe(root, benchmark, arm):
    if benchmark != TRACE:
        raise ValueError(f"The terminal-readout study does not contain {benchmark}.")
    return recipe(root, arm)


REPORT_STUDY = SimpleNamespace(
    ARMS=ARMS, PROMPT_ARMS=BASE.PROMPT_ARMS, config_path=BASE.config_path, recipe=report_recipe,
    archive=BASE.archive, MANIFESTS=BASE.MANIFESTS, MODEL_REVISION=BASE.MODEL_REVISION, CRG=BASE.CRG,
)


def identity():
    return {
        "version": 1, "supervised_readout": BASE.DEPTH, "auxiliary_depth_weight": 0.,
        "entrypoint_sha256": dataset_hash(Path(__file__)), "source_sha256": source_hash(),
        "study_files": BASE.study_hashes(), "manifest_sha256": {TRACE: BASE.verify_manifest(TRACE)},
        "model_revision": BASE.MODEL_REVISION, "model_weight_sha256": INKLING_WEIGHT_SHA256,
        "snapshot": str(BASE.MODEL_SNAPSHOT), "snapshot_files": BASE.snapshot_hashes(),
        "runtime": BASE.runtime_identity(),
    }


def copy_frozen_artifact(source, destination, digest):
    if destination.is_file():
        require_digest(destination, digest)
        return
    destination.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=destination.parent, delete=False) as file:
        temporary = Path(file.name)
    try:
        copyfile(source, temporary)
        require_digest(temporary, digest)
        temporary.replace(destination)
    finally:
        temporary.unlink(missing_ok=True)


def frozen_inputs(root, receipt, tokens):
    with patch.object(REPORT, "STUDY", REPORT_STUDY):
        evidence = REPORT.benchmark_inputs(root, TRACE, receipt, tokens)
    settings = [recipe(root, arm) for arm in ARMS]
    configs = [item.training if isinstance(item, PromptConfig) else item for item in settings]
    sample_manifest = BASE.MANIFESTS[TRACE]
    evaluator = evidence["frozen_reference"]["evaluator"]
    cache = cached_inputs(root / TRACE / "frozen-queries.pt")["meta"]
    for config in configs:
        if (signature_for_evaluation(config, receipt["manifest_sha256"][TRACE]) != evidence["protocol"]
                or query_signature(config, sample_manifest, evidence["order"]) != cache
                or _evaluator_identity(config) != evaluator):
            raise ValueError(f"The frozen inputs differ from the terminal-readout protocol in {root}.")
    return evidence


def import_frozen_inputs(root, origin, receipt, tokens):
    if root == origin or origin in root.parents or root in origin.parents:
        raise ValueError("Use a separate output for the fresh TRACE trajectories.")
    original = BASE.prepared(origin)
    for key in ("source_sha256", "model_revision", "model_weight_sha256", "snapshot_files", "runtime"):
        if original[key] != receipt[key]:
            raise ValueError(f"The prior frozen inputs use a different {key}.")
    if original["manifest_sha256"][TRACE] != receipt["manifest_sha256"][TRACE]:
        raise ValueError("The prior frozen inputs use a different TRACE manifest.")
    # The older scheduler generated the frozen reference from LoRA's config
    # and the shared prompt queries from HiDe-Prompt's config.
    for arm in ("lora", "hide-prompt"):
        before = _read_json(BASE.config_path(origin, TRACE, arm))
        after = _read_json(BASE.config_path(root, TRACE, arm))
        for settings in (before, after):
            training = settings.get("training", settings)
            for key in ("run_dir", "frozen_reference", "auxiliary_depth_weight"):
                del training[key]
        if before != after:
            raise ValueError(f"The old frozen input recipe for {arm} differs from the new run.")
    evidence = frozen_inputs(origin, receipt, tokens)
    files = dict(evidence["frozen_reference"]["rescored_predictions"])
    for key in ("frozen_reference", "query_cache"):
        item = evidence[key]
        files[Path(item["path"]).relative_to(origin).as_posix()] = item["sha256"]
    for name, digest in files.items():
        copy_frozen_artifact(origin / name, root / name, digest)
    return {"root": str(origin), "preparation_sha256": dataset_hash(origin / "preparation.json"),
            "files": files}


def prepare(root, reuse_frozen=None):
    if root == BASE.OUTPUT:
        raise ValueError("Keep the prior Inkling experiment output separate from the fresh TRACE run.")
    path = root / "preparation.json"
    if path.is_file():
        existing = prepared(root)
        previous = existing["reused_frozen_inputs"]
        if reuse_frozen is not None and (previous is None or previous["root"] != str(reuse_frozen)):
            raise ValueError("The prepared run has a different frozen-input source.")
        return existing
    os.environ["LOOPLORA_INKLING_SNAPSHOT"] = str(BASE.MODEL_SNAPSHOT)
    receipt = identity()
    configs = {}
    for arm in ARMS:
        path_config = BASE.config_path(root, TRACE, arm)
        setting = recipe(root, arm)
        setting.validate()
        path_config.parent.mkdir(parents=True, exist_ok=True)
        write_if_unset(path_config, BASE.settings_payload(setting))
        configs[path_config.relative_to(root).as_posix()] = dataset_hash(path_config)
    tokens = BASE.token_audit(root)[TRACE]
    write_if_unset(root / "token-audit.json", {TRACE: tokens})
    receipt["reused_frozen_inputs"] = (
        import_frozen_inputs(root, reuse_frozen, receipt, tokens) if reuse_frozen is not None else None
    )
    receipt["configs"] = configs
    receipt["token_audit_sha256"] = dataset_hash(root / "token-audit.json")
    write_if_unset(path, receipt)
    return receipt


def prepared(root):
    receipt = _read_json(root / "preparation.json")
    expected = identity()
    if any(receipt.get(key) != value for key, value in expected.items()):
        raise ValueError("The prepared TRACE source, model, dataset, runtime or supervision changed.")
    require_digest(root / "token-audit.json", receipt["token_audit_sha256"])
    paths = {BASE.config_path(root, TRACE, arm).relative_to(root).as_posix(): arm for arm in ARMS}
    if set(receipt["configs"]) != set(paths):
        raise ValueError("Expected the eight prepared TRACE configurations.")
    for name, arm in paths.items():
        require_digest(root / name, receipt["configs"][name])
        write_if_unset(root / name, BASE.settings_payload(recipe(root, arm)))
    if imported := receipt["reused_frozen_inputs"]:
        for name, digest in imported["files"].items():
            require_digest(root / name, digest)
    return receipt


def configure_canaries(root):
    # Scope the archived preflight's benchmark discovery to this invocation.
    # The training functions and evaluator checks are shared with the pinned CRG run.
    with patch.object(PREFLIGHT, "runner", CANARY_RUNNER):
        PREFLIGHT.configure(root, root / "preflight")


def canary_jobs(root):
    work = root / "preflight"
    baseline = (work / "cases.pt", work / TRACE / "frozen-reference.json")
    learned = (work / "training-canary.json",)
    phases = (
        ("frozen", 1, (), baseline), ("train", 2, baseline, learned),
        ("adapters", 1, learned, (work / "adapter-canary.json",)),
        ("prompts", 1, learned, (work / "prompt-canary.json",)),
    )
    config = BASE.config_path(root, TRACE, "lora")
    return [
        BASE.Job(f"Inkling TRACE native CE preflight {phase}",
                 (sys.executable, "-m", MODULE, "canary-worker", "--output", str(root), "--phase", phase),
                 config, work / f"{phase}.log", cards, outputs, inputs)
        for phase, cards, inputs, outputs in phases
    ]


def check_preflight(root, receipt):
    path = root / "preflight" / "receipt.json"
    proof = _read_json(path)
    long = proof.get("long_sequences", {})
    methods = proof.get("methods", {})
    if (proof.get("status") != "passed" or proof.get("source_sha256") != receipt["source_sha256"]
            or proof.get("preparation_sha256") != dataset_hash(root / "preparation.json")
            or proof.get("weight_sha256") != receipt["model_weight_sha256"]
            or (long.get("text_tokens"), long.get("prompt_tokens")) != (2048, 2080)
            or long.get("fisher", {}).get("readout_passes") != {"2": 3, "3": 3}
            or set(methods) != set(ARMS)):
        raise ValueError(f"Incomplete terminal-readout preflight at {path}.")
    for arm, benchmarks in methods.items():
        evidence = benchmarks.get(TRACE)
        if set(benchmarks) != {TRACE} or not evidence:
            raise ValueError(f"Missing TRACE preflight evidence for {arm}.")
        directory = path.parent / TRACE / arm
        result = _read_json(require_digest(directory / "results.json", evidence["result_sha256"]))
        config = result["meta"]["config"]
        config = config.get("training", config)
        if (config.get("auxiliary_depth_weight", 0.) != 0. or config["train_depth"] != BASE.DEPTH
                or set(evidence["checkpoints"]) != {"1", "2"} or set(evidence["logprob_errors"]) != {"1", "2"}):
            raise ValueError(f"Expected two terminal-CE checkpoint evaluations in {directory}.")
        for stage, digest in evidence["checkpoints"].items():
            require_digest(directory / f"stage-{stage}.pt", digest)
    return proof


def run_preflight(root, gpus):
    receipt = prepared(root)
    verified_weight_digest(BASE.MODEL_SNAPSHOT)
    configure_canaries(root)
    BASE.schedule(root, canary_jobs(root), receipt, gpus)
    with patch.object(PREFLIGHT, "runner", CANARY_RUNNER):
        PREFLIGHT.receipt(root, root / "preflight")
    check_preflight(root, receipt)


def planned_jobs(root):
    return [job for job in BASE.planned_jobs(root) if job.config.parent.parent == root / TRACE]


def verify_training(root, arm, receipt):
    setting = recipe(root, arm)
    if not isinstance(setting, PromptConfig):
        BASE.CRG.verify_training(setting, receipt["source_sha256"])
        return
    directory = Path(setting.training.run_dir)
    started = directory / "started.json"
    if (directory / "replay.json").exists() or (any(directory.glob("stage-*.pt")) and not started.is_file()):
        raise ValueError(f"Expected fresh prompt training provenance in {directory}.")
    expected = checkpoint_identity(setting) | {"order": list(ORDER)}
    for path in (started, directory / "progress.json", directory / "training.json", directory / "results.json"):
        if path.is_file():
            payload = _read_json(path)
            metadata = payload if path == started else payload["meta"]
            if any(metadata.get(field) != value for field, value in expected.items()):
                raise ValueError(f"Wrong native-CE prompt training provenance in {path}.")


def execute(root, gpus):
    receipt = prepared(root)
    check_preflight(root, receipt)
    os.environ["LOOPLORA_INKLING_SNAPSHOT"] = str(BASE.MODEL_SNAPSHOT)
    verified_weight_digest(BASE.MODEL_SNAPSHOT)
    for arm in ARMS:
        verify_training(root, arm, receipt)
    BASE.schedule(root, planned_jobs(root), receipt, gpus)
    prepared(root)
    for arm in ARMS:
        path = BASE.config_path(root, TRACE, arm)
        if arm in BASE.PROMPT_ARMS:
            finalize_prompt(load_prompt_config(path), path)
        else:
            finalize(recipe(root, arm))


def status(root):
    if not (root / "preparation.json").is_file():
        print("Preparation pending")
        return
    receipt = prepared(root)
    if (root / "preflight" / "receipt.json").is_file():
        check_preflight(root, receipt)
        print("Terminal-readout preflight passed")
    else:
        print("Terminal-readout preflight pending")
    jobs = planned_jobs(root)
    for arm in ARMS:
        path = BASE.config_path(root, TRACE, arm)
        saved = sum((path.parent / f"stage-{stage}.pt").is_file() for stage in range(1, len(ORDER) + 1))
        scores = sum(job.complete() for job in jobs if job.config == path and job.stage > 0)
        print(f"{arm:<12} checkpoints {saved}/{len(ORDER)} · evaluation rows {scores}/{len(ORDER)}")
    for job in [*canary_jobs(root), *jobs]:
        if assigned := BASE.locked_gpus(job.lease):
            print(f"GPUs {assigned} · {job.name}")


def build_report(root, output):
    receipt = prepared(root)
    check_preflight(root, receipt)
    os.environ["LOOPLORA_INKLING_SNAPSHOT"] = str(BASE.MODEL_SNAPSHOT)
    tokens = _read_json(root / "token-audit.json")[TRACE]
    benchmark = frozen_inputs(root, receipt, tokens)
    runs = {}
    for arm in ARMS:
        verify_training(root, arm, receipt)
        training = _read_json(BASE.config_path(root, TRACE, arm).with_name("training.json"))
        if any(step.get("auxiliary_loss", 0.) != 0. for step in training["steps"].values()):
            raise ValueError(f"The trained {arm} recorded auxiliary-depth supervision.")
        with patch.object(REPORT, "STUDY", REPORT_STUDY):
            runs[arm] = REPORT.audit_run(root, TRACE, arm, benchmark, receipt)
    BASE.MAIN.assert_matched_budgets(runs)
    counts = {"matrices": len(runs),
              "stages": sum(len(run["matrix"]) for run in runs.values()),
              "cells": sum(len(row) for run in runs.values() for row in run["matrix"].values())}
    if counts != REPORT.coverage({TRACE: len(ORDER)}):
        raise ValueError(f"Incomplete TRACE coverage in {root}: {counts}.")
    summary = {
        "model": "thinkingmachines/Inkling-2-Mini-Base", "model_revision": BASE.MODEL_REVISION,
        "depth": BASE.DEPTH, "supervised_readout": BASE.DEPTH, "auxiliary_depth_weight": 0.,
        "seed": 11, "backend": "vllm", "coverage": counts,
        "benchmarks": {TRACE: {key: benchmark[key] for key in
                               ("order", "samples", "manifest_sha256", "frozen_reference", "query_cache")}
                             | {"methods": runs}},
        "source_sha256": receipt["source_sha256"], "output_root": str(root),
        "preparation_sha256": dataset_hash(root / "preparation.json"),
        "preflight_sha256": dataset_hash(root / "preflight" / "receipt.json"),
        "token_audit_sha256": receipt["token_audit_sha256"],
        "reused_frozen_inputs": receipt["reused_frozen_inputs"],
    }
    output.mkdir(parents=True, exist_ok=True)
    write_json(output / "summary.json", summary)
    _, _, body = REPORT.render_summary(summary).partition("\n")
    (output / "summary.md").write_text("# Inkling 2 Mini Base on TRACE with terminal cross-entropy\n" + body,
                                       encoding="utf-8")
    (output / "trace-matrices.md").write_text(REPORT.render_matrices(TRACE, benchmark | {"methods": runs}),
                                              encoding="utf-8")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "preflight", "run", "status", "report", "canary-worker"))
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--reuse-frozen", type=Path, help="Copy verified frozen TRACE inputs from the pinned Inkling run.")
    parser.add_argument("--report-directory", type=Path)
    parser.add_argument("--gpus", nargs="+", type=int, choices=sorted(BASE.PHYSICAL_GPUS),
                        default=sorted(BASE.PHYSICAL_GPUS))
    parser.add_argument("--phase", choices=CANARY_PHASES, help=argparse.SUPPRESS)
    args = parser.parse_args()
    root = args.output.resolve()
    if args.action == "canary-worker":
        if not args.phase:
            parser.error("The canary worker requires --phase.")
        prepared(root)
        with patch.object(PREFLIGHT, "runner", CANARY_RUNNER):
            CANARY_PHASES[args.phase](root / "preflight")
        return
    if args.action == "status":
        status(root)
        return
    if args.action in {"preflight", "run"}:
        if len(set(args.gpus)) != len(args.gpus):
            parser.error("Choose distinct physical GPUs.")
        BASE.check_gpus(set(args.gpus))

    def stop(_signum, _frame):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, stop)
    root.mkdir(parents=True, exist_ok=True)
    with BASE.SCHEDULER.supervisor(root):
        if args.action == "prepare":
            prepare(root, args.reuse_frozen.resolve() if args.reuse_frozen else None)
        elif args.action == "preflight":
            run_preflight(root, set(args.gpus))
        elif args.action == "run":
            execute(root, set(args.gpus))
        else:
            output = args.report_directory.resolve() if args.report_directory else root / "report"
            build_report(root, output)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        raise SystemExit(130) from None
