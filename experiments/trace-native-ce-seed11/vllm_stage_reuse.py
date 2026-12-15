"""Reuse the native vLLM engine across ready adapter checkpoints."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic
from unittest.mock import patch

from looplora import deferred
from looplora.run import Config, dataset_hash, write_json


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


def probe(config, first, last, output):
    original = ArchivedRun(config)
    depth = config.train_depth
    metadata = {stage: original.shard_metadata(stage, depth, original.checkpoint_hash(stage))
                for stage in range(first, last + 1)}
    reference = {stage: original.read_shard(stage, depth, meta, complete=True) for stage, meta in metadata.items()}
    starts = []
    new_engine = deferred._vllm_backend

    def timed_engine(*args, **kwargs):
        start = monotonic()
        engine = new_engine(*args, **kwargs)
        starts.append(monotonic() - start)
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
            verify_reuse(reference[stage], observed.read_shard(stage, depth, meta, complete=True), stage)

    write_json(output, {"model": config.model, "depth": depth, "evaluator": original.evaluator,
                        "run": str(original.root), "stages": list(metadata),
                        "vllm_start_seconds": starts[0], "total_seconds": elapsed,
                        "reference_journals_sha256": {str(stage): dataset_hash(original.journal(stage, depth))
                                                       for stage in metadata},
                        "predictions_matched": sum(row["count"] for scores in reference.values()
                                                   for row in scores.values())})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--first", type=int, required=True)
    parser.add_argument("--last", type=int, required=True)
    parser.add_argument("--probe-output", type=Path, help="Re-evaluate in scratch and check the archived predictions.")
    options = parser.parse_args()
    config = Config(**deferred._read_json(options.config))
    if options.probe_output is None:
        evaluate_range(config, options.first, options.last)
    else:
        probe(config, options.first, options.last, options.probe_output.resolve())


if __name__ == "__main__":
    main()
