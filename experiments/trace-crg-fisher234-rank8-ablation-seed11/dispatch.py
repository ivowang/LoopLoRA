"""Keep a training slot occupied while reserving capacity for vLLM work."""

import argparse
from importlib import import_module
from pathlib import Path


STUDY = import_module("experiments.trace-crg-fisher234-rank8-ablation-seed11.runner")
SCHEDULE = STUDY.DISPATCH.schedule


class JobOrder:
    def __init__(self, jobs, shared, other_primary=None):
        self.shared = shared
        self.other_primary = other_primary
        self.setup = tuple(job for job in jobs if job.depth is None and job.log.name != "train.log")
        self.training = tuple(job for job in jobs if job.log.name == "train.log")
        self.evaluation = tuple(job for job in jobs if job.depth is not None)

    def __iter__(self):
        logs = [*STUDY.MAIN.glob("*/*/train.gpu.lock"), *self.shared.glob("**/train.gpu.lock")]
        if self.other_primary is not None:
            logs.extend(self.other_primary.glob("*/*/train.gpu.lock"))
        active = {gpu for path in logs if (gpu := STUDY.DISPATCH.lease_gpu(path)) is not None}
        yield from self.setup
        if len(active) >= 3:
            yield from self.evaluation
            yield from self.training
        else:
            yield from self.training
            yield from self.evaluation


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--shared", type=Path, required=True)
    parser.add_argument("--other-primary", type=Path, help="Count training leases from another primary study.")
    args = parser.parse_args()
    output = args.output.resolve(strict=True)
    shared = args.shared.resolve(strict=True)
    other_primary = args.other_primary.resolve(strict=True) if args.other_primary is not None else None
    if not output.is_relative_to(shared):
        parser.error("--output must be underneath --shared")

    def schedule(jobs, all_jobs, output, receipt, gpus, limit):
        return SCHEDULE(JobOrder(jobs, shared, other_primary), all_jobs, output, receipt, gpus, limit)

    STUDY.DISPATCH.schedule = schedule
    with STUDY.DISPATCH.supervisor(output):
        STUDY.run(output, shared)


if __name__ == "__main__":
    main()
