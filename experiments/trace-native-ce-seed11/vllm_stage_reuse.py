"""Reuse the native vLLM engine across ready adapter checkpoints."""

import argparse
from dataclasses import replace
import json
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
from time import monotonic
from unittest.mock import patch

from looplora import deferred
from looplora.run import Config, dataset_hash, evaluation_records, write_json


class ArchivedRun(deferred._Run):
    def archives_predictions(self):
        return True


def verify_reuse(expected, observed, stage):
    tasks = expected.keys() | observed.keys()
    different = []
    for task in sorted(tasks):
        original = expected.get(task, {})
        reused = observed.get(task, {})
        if not original.get("predictions_sha256") or any(
            original.get(key) != reused.get(key) for key in (original.keys() | reused.keys()) - {"seconds"}
        ):
            different.append(task)
    if not tasks or different:
        raise ValueError(f"vLLM reuse changed stage {stage}: {', '.join(different)}.")


def evaluate_range(config, first, last, run_class=ArchivedRun):
    if config.eval_backend != "vllm" or not 1 <= first < last:
        raise ValueError("Select an inclusive vLLM stage range with at least two stages.")
    directory = Path(config.run_dir)
    if (directory / "replay.json").exists():
        raise ValueError(f"Expected freshly trained checkpoints in {directory}.")
    for stage in range(first, last + 1):
        checkpoint = directory / f"stage-{stage}.pt"
        if not checkpoint.is_file():
            raise FileNotFoundError(f"Checkpoint {checkpoint} is not ready.")
    with patch.object(deferred, "_Run", run_class):
        deferred.evaluate_depth(config, config.train_depth, first_stage=first, last_stage=last)


def probe_batches(engine, run, stage, task):
    config = engine.config
    depth = run.config.train_depth
    original, candidate = config.eval_batch, config.vllm_max_num_seqs
    if config.model != "inkling" or original >= candidate or task not in run.plans[stage][depth]:
        raise ValueError("The batch probe requires an evaluated Inkling task and a larger vLLM sequence limit.")
    rows = evaluation_records(config, run.manifest, task, depth)
    archived = json.loads((run.predictions(stage, depth) / f"{task}.json").read_bytes())
    reference = [(row["prediction"], row["finish_reason"]) for row in archived]
    timings, matches = {}, {}
    try:
        engine.config = replace(config, eval_batch=candidate)
        engine.predict_details(rows, depth, task)
        for size in (original, candidate, candidate, original):
            engine.config = replace(config, eval_batch=size)
            start = monotonic()
            predictions, reasons = engine.predict_details(rows, depth, task)
            timings.setdefault(size, []).append(monotonic() - start)
            answers = zip(predictions, reasons, strict=True)
            correct = sum(answer == expected for answer, expected in zip(answers, reference, strict=True))
            matches.setdefault(size, []).append(correct)
    finally:
        engine.config = config
    return {"stage": stage, "task": task, "examples": len(rows), "batches": {str(size): {
        "median_seconds": median(timings[size]), "seconds": timings[size], "matches": matches[size],
        "exact_parity": all(count == len(rows) for count in matches[size])}
        for size in timings}}


def probe(config, first, last, output, batch_task=None):
    original = ArchivedRun(config)
    depth = config.train_depth
    if not 1 <= first < last <= len(original.order):
        raise ValueError("Choose two or more already evaluated consecutive stages.")
    metadata = {stage: original.shard_metadata(stage, depth, original.checkpoint_hash(stage))
                for stage in range(first, last + 1)}
    reference = {stage: original.read_shard(stage, depth, meta, complete=True) for stage, meta in metadata.items()}
    starts, engines = [], []
    differences = {}
    new_engine = deferred._vllm_backend

    def timed_engine(*args, **kwargs):
        start = monotonic()
        engine = new_engine(*args, **kwargs)
        starts.append(monotonic() - start)
        engines.append(engine)
        return engine

    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix="vllm-reuse-", dir=output.parent) as temporary:
        scratch = Path(temporary)

        class ScratchRun(ArchivedRun):
            def journal(self, stage, depth):
                return scratch / super().journal(stage, depth).name

            def predictions(self, stage, depth):
                return scratch / "predictions" / super().predictions(stage, depth).name

        start = monotonic()
        with patch.object(deferred, "_vllm_backend", timed_engine):
            evaluate_range(config, first, last, ScratchRun)
        elapsed = monotonic() - start
        if len(starts) != 1:
            raise ValueError(f"Expected one vLLM startup, observed {len(starts)}.")
        observed = ScratchRun(config)
        for stage, meta in metadata.items():
            actual = observed.read_shard(stage, depth, meta, complete=True)
            try:
                verify_reuse(reference[stage], actual, stage)
            except ValueError as error:
                differences[str(stage)] = {"error": str(error), "prediction_sha256": {
                    task: [row["predictions_sha256"], actual[task]["predictions_sha256"]]
                    for task, row in reference[stage].items()
                    if row["predictions_sha256"] != actual[task]["predictions_sha256"]}}
        batch = probe_batches(engines[0], original, last, batch_task) if batch_task and not differences else None

    write_json(output, {"model": config.model, "depth": depth, "evaluator": original.evaluator,
                        "evaluation": original.protocol, "run": str(original.root), "stages": list(metadata),
                        "vllm_start_seconds": starts[0], "total_seconds": elapsed,
                        "exact_parity": not differences, "differences": differences,
                        "batch_probe": batch,
                        "reference_journals_sha256": {str(stage): dataset_hash(original.journal(stage, depth))
                                                       for stage in metadata},
                        "predictions_compared": sum(row["count"] for scores in reference.values()
                                                    for row in scores.values())})
    if differences:
        raise ValueError(f"The reused engine changed archived outputs. See {output}.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--first", type=int, required=True)
    parser.add_argument("--last", type=int, required=True)
    parser.add_argument("--probe-output", type=Path, help="Re-evaluate in scratch and check the archived predictions.")
    parser.add_argument("--batch-probe-task", help="Compare Inkling request batch sizes for one task after parity.")
    options = parser.parse_args()
    config = Config(**deferred._read_json(options.config))
    if options.probe_output is None:
        if options.batch_probe_task:
            parser.error("The batch probe requires a scratch output.")
        evaluate_range(config, options.first, options.last)
    else:
        probe(config, options.first, options.last, options.probe_output.resolve(), options.batch_probe_task)


if __name__ == "__main__":
    main()
