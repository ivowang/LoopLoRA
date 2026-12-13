"""Dispatch evaluations as soon as their individual checkpoint is ready."""

import argparse
from dataclasses import replace
from importlib import import_module
from pathlib import Path


STUDY = import_module("experiments.trace-crg-fisher234-rank8-seed11.runner")
SCHEDULE = STUDY.SCHEDULER.schedule


def single_stage_jobs(jobs):
    for job in jobs:
        if job.depth is None or STUDY.SCHEDULER.lease_gpu(job.lease) is not None:
            yield job
            continue
        path = job.log.with_name("config.json")
        for checkpoint in job.checkpoints:
            stage = int(checkpoint.stem.removeprefix("stage-"))
            evaluation = STUDY.JOBS.evaluate_job(path, job.tasks, stage, stage, job.ready)
            yield replace(evaluation, name=f"{path.parents[1].name} vLLM stage {stage}")


def schedule(jobs, all_jobs, output, receipt, gpus, limit):
    if jobs != all_jobs:
        raise ValueError("Expected the whole study schedule in the live dispatch.")
    adapted = sorted(single_stage_jobs(jobs), key=lambda job: job.depth is not None)
    return SCHEDULE(adapted, adapted, output, receipt, gpus, limit)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--gpus", type=int, nargs="+", default=(0, 1, 2, 3))
    args = parser.parse_args()
    root = args.output.resolve(strict=True)
    STUDY.SCHEDULER.schedule = schedule
    with STUDY.SCHEDULER.supervisor(root):
        STUDY.run(root, set(args.gpus))


if __name__ == "__main__":
    main()
