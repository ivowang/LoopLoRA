"""Run the five locked TRACE recipes on GPUs 0–3 with deferred evaluation."""

import argparse
from dataclasses import replace
from pathlib import Path
import signal
import subprocess

from looplora.baseline_runner import check_free, experiment_jobs, schedule, worker_env


METHODS = ("looplora", "sd-lora", "o-lora", "inflora", "lora")
GPUS = (0, 1, 2, 3)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config-dir", type=Path, default=Path(__file__).resolve().parent / "configs")
    args = parser.parse_args()
    paths = [args.config_dir.resolve() / f"{method}.json" for method in METHODS]
    trainers, evaluations, finalizers = experiment_jobs(paths)
    check_free(GPUS)
    queued = replace(trainers[-1], ready=paths[-1])

    def interrupted(_signum, _frame):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, interrupted)
    try:
        schedule(GPUS, trainers[:-1], [queued, *evaluations])
        for job in finalizers:
            with job.log.open("a", encoding="utf-8") as log:
                subprocess.run(job.command, env=worker_env(None), stdout=log,
                               stderr=subprocess.STDOUT, check=True)
            print(f"Finished {job.name}.", flush=True)
    except KeyboardInterrupt:
        return 130
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
