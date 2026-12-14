"""Complete the sealed Inkling CRG comparison under native-final CE."""

import argparse
from importlib import import_module
import os
from pathlib import Path
import signal

from looplora.deferred import _read_json, finalize
from looplora.inkling import verified_weight_digest
from looplora.prompt_evaluation import finalize_prompt
from looplora.prompt_runtime import load_prompt_config
from looplora.run import Config, dataset_hash, write_json


STUDY = import_module("experiments.inkling-mini-trace-crg-seed11.runner")
REPORT = import_module("experiments.inkling-mini-trace-crg-seed11.report")
BENCHMARK = "crg"


def report_crg(root, receipt):
    tokens = _read_json(root / "token-audit.json")[BENCHMARK]
    benchmark = REPORT.benchmark_inputs(root, BENCHMARK, receipt, tokens)
    runs = {method: REPORT.audit_run(root, BENCHMARK, method, benchmark, receipt) for method in STUDY.ARMS}
    STUDY.MAIN.assert_matched_budgets(runs)
    counts = {"matrices": len(runs),
              "stages": sum(len(run["matrix"]) for run in runs.values()),
              "cells": sum(len(row) for run in runs.values() for row in run["matrix"].values())}
    if counts != REPORT.coverage({BENCHMARK: len(STUDY.TASKS[BENCHMARK])}):
        raise ValueError(f"Incomplete CRG score matrices in {root}.")
    result = {key: benchmark[key] for key in
              ("order", "samples", "manifest_sha256", "frozen_reference", "query_cache")}
    result["methods"] = runs
    summary = {"model": "thinkingmachines/Inkling-2-Mini-Base", "model_revision": STUDY.MODEL_REVISION,
               "depth": STUDY.DEPTH, "seed": 11, "backend": "vllm", "coverage": counts,
               "benchmarks": {BENCHMARK: result}, "source_sha256": receipt["source_sha256"],
               "output_root": str(root), "preparation_sha256": dataset_hash(root / "preparation.json"),
               "preflight_sha256": dataset_hash(root / "preflight/receipt.json"),
               "token_audit_sha256": dataset_hash(root / "token-audit.json")}
    output = root / "report-crg"
    output.mkdir(parents=True, exist_ok=True)
    write_json(output / "summary.json", summary)
    body = REPORT.render_summary(summary).split("\n", 1)[1]
    (output / "summary.md").write_text("# Inkling 2 Mini Base on CRG Algorithmic\n" + body, encoding="utf-8")
    (output / "crg-matrices.md").write_text(REPORT.render_matrices(BENCHMARK, result), encoding="utf-8")


def run(root, gpus):
    STUDY.check_gpus(gpus)
    receipt = STUDY.prepared(root)
    STUDY.check_preflight(root, receipt)
    verified_weight_digest(STUDY.MODEL_SNAPSHOT)
    os.environ["LOOPLORA_INKLING_SNAPSHOT"] = str(STUDY.MODEL_SNAPSHOT)
    configurations = {}
    for method in STUDY.ARMS:
        path = STUDY.config_path(root, BENCHMARK, method)
        prompt = method in STUDY.PROMPT_ARMS
        setting = load_prompt_config(path) if prompt else Config(**_read_json(path))
        training = setting.training if prompt else setting
        if training.auxiliary_depth_weight != 0 or training.initial_stage_checkpoint:
            raise ValueError(f"Expected fresh native-final CE in {path}.")
        if not prompt:
            STUDY.CRG.verify_training(training, receipt["source_sha256"])
        configurations[method] = (path, setting)
    jobs = [job for job in STUDY.planned_jobs(root) if job.name.startswith("crg ")]
    ready = [job for job in jobs if not job.name.endswith(" training")]
    training = {job.config.parent.name: job for job in jobs if job.name.endswith(" training")}
    priority = ("ours-rank8", "inflora", "ours-rank32")
    order = priority + tuple(method for method in STUDY.ARMS if method not in priority)
    STUDY.schedule(root, ready + [training[method] for method in order], receipt, gpus)
    STUDY.verify_source(receipt)
    for method, (path, setting) in configurations.items():
        if method in STUDY.PROMPT_ARMS:
            finalize_prompt(setting, path)
        else:
            finalize(setting)
    report_crg(root, receipt)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=STUDY.OUTPUT)
    parser.add_argument("--gpus", nargs="+", type=int, default=[0, 1, 2, 3])
    args = parser.parse_args()
    root = args.root.resolve()

    def interrupt(_signum, _frame):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, interrupt)
    try:
        with STUDY.SCHEDULER.supervisor(root):
            run(root, set(args.gpus))
    except KeyboardInterrupt:
        parser.exit(130, "Inkling CRG paused with completed checkpoints and evaluations retained.\n")


if __name__ == "__main__":
    main()
