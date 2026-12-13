"""Run a three-readout LoopLoRA rank budget on the two main task streams."""

import argparse
from dataclasses import replace
from importlib import import_module
import json
from pathlib import Path
from shutil import copyfile

from looplora.deferred import _Run, finalize
from looplora.reproduce import require_digest, write_if_unset
from looplora.run import Config, configuration_recipe, dataset_hash, source_hash, verify_split_hash


BUNDLE = Path(__file__).resolve().parent
SCHEDULER = import_module("experiments.trace-spectral-vllm-seed11.runner")
JOBS = import_module("experiments.crg-algorithmic-seed11.runner")
TEMPLATES = {
    "trace": BUNDLE.parent / "trace-spectral-rank32-seed11/reference/train/order1/rank32/config.json",
    "crg": BUNDLE.parent / "crg-algorithmic-seed11/reference/train/algorithmic/looplora/config.json",
}
MAIN_CRG_REFERENCE = Path(
    "/data0/ziyi/looplora/trace-crg-seven-methods-seed11/crg/lora-frozen-reference.json"
)
READOUTS = (2, 3, 4)
DEPTH = 4


def read(path):
    return json.loads(path.read_bytes())


def recipe(root, benchmark, rank=8):
    original = Config(**read(TEMPLATES[benchmark]))
    directory = root / benchmark / "looplora"
    return replace(original, run_dir=str(directory), frozen_reference=str(directory.parent / "frozen-reference.json"),
                   rank=rank, depths=(DEPTH,), spectral_fisher_depths=READOUTS)


def reuse_reference(config, source):
    destination = Path(config.frozen_reference)
    if destination.is_file() or not source.is_file():
        return
    run = _Run(config)
    reference = read(source)
    if reference["meta"] != {"evaluation": run.protocol, "evaluator": run.evaluator}:
        return
    scores = reference["scores"]["0"][str(DEPTH)]
    for task, point in scores.items():
        if digest := point.get("predictions_sha256"):
            original = source.parent / "predictions" / f"stage-0-depth-{DEPTH}"
            path = require_digest(original / f"{task}.json", digest)
            predictions = run.predictions(0, DEPTH)
            predictions.mkdir(parents=True, exist_ok=True)
            copyfile(path, predictions / path.name)
    run.validate_scores(scores, 0, DEPTH, destination, complete=True)
    write_if_unset(destination, reference)


def paired_reference(config, paired_root, benchmark):
    source = paired_root / benchmark / "looplora" / "config.json"
    peer = Config(**read(source))
    expected = replace(config, rank=8, run_dir=peer.run_dir, frozen_reference=peer.frozen_reference)
    if json.dumps(configuration_recipe(peer), sort_keys=True) != json.dumps(
        configuration_recipe(expected), sort_keys=True
    ):
        raise ValueError(f"The rank-8 recipe in {source} differs beyond rank and output paths.")
    return Path(peer.frozen_reference)


def prepare(root, rank=8, paired_root=None):
    configs, manifests = {}, {}
    for benchmark in TEMPLATES:
        config = recipe(root, benchmark, rank)
        config.validate()
        directory = Path(config.run_dir)
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / "config.json"
        write_if_unset(path, configuration_recipe(config))
        configs[path.relative_to(root).as_posix()] = dataset_hash(path)
        manifest_path = Path(config.manifest)
        manifest = read(manifest_path)
        for task in manifest["orders"][config.order]:
            for split in ("train", "calibration", "test"):
                verify_split_hash(manifest_path, manifest, task, split)
        manifests[benchmark] = dataset_hash(manifest_path)
        if paired_root is not None:
            reuse_reference(config, paired_reference(config, paired_root, benchmark))
        elif benchmark == "crg":
            reuse_reference(config, MAIN_CRG_REFERENCE)
    receipt = {"source_sha256": source_hash(), "runner_sha256": dataset_hash(Path(SCHEDULER.__file__)),
               "preflight_sha256": dataset_hash(SCHEDULER.PREFLIGHT), "configs": configs,
               "manifest_sha256": manifests, "files": {}, "study_sha256": dataset_hash(Path(__file__))}
    write_if_unset(root / "preparation.json", receipt)


def run(root, gpus):
    receipt = read(root / "preparation.json")
    SCHEDULER.verify_source(receipt)
    require_digest(Path(__file__), receipt["study_sha256"])
    if gpus is not None and (missing := gpus - SCHEDULER.gpu_inventory().keys()):
        raise ValueError(f"Unknown physical GPU indices {sorted(missing)}.")
    jobs, configs = [], []
    for benchmark in TEMPLATES:
        path = root / benchmark / "looplora" / "config.json"
        config = Config(**read(require_digest(path, receipt["configs"][path.relative_to(root).as_posix()])))
        manifest = read(require_digest(Path(config.manifest), receipt["manifest_sha256"][benchmark]))
        tasks = tuple(manifest["orders"][config.order])
        reference = Path(config.frozen_reference)
        JOBS.verify_training(config, receipt["source_sha256"])
        jobs.append(JOBS.frozen_job(path, reference))
        jobs.append(replace(JOBS.train_job(path, reference, len(tasks)), name=f"{benchmark} training"))
        for first in range(1, len(tasks) + 1, 2):
            last = min(first + 1, len(tasks))
            job = JOBS.evaluate_job(path, tasks, first, last, reference)
            jobs.append(replace(job, name=f"{benchmark} vLLM stages {first}–{last}"))
        configs.append(config)
    failures = SCHEDULER.schedule(jobs, jobs, root, receipt, gpus, limit=4)
    if failures:
        raise RuntimeError("\n".join(failures))
    for config in configs:
        finalize(config)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "run"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--gpus", type=int, nargs="+")
    parser.add_argument("--rank", type=int, choices=(8, 32), default=8)
    parser.add_argument("--paired-root", type=Path, help="Reuse the verified rank-8 frozen references when compatible.")
    args = parser.parse_args()
    root = args.output.resolve()
    root.mkdir(parents=True, exist_ok=True)
    with SCHEDULER.supervisor(root):
        if args.action == "prepare":
            prepare(root, args.rank, args.paired_root)
        else:
            run(root, None if args.gpus is None else set(args.gpus))


if __name__ == "__main__":
    main()
