"""Prioritize long training runs, then native vLLM, re-scoring and historical drift."""

from argparse import ArgumentParser
from contextlib import ExitStack
import signal

from . import audit, drift, evaluation, runner


def plan(*, include_training=False):
    scores, measurements, generation = [], [], []
    for key in runner.PRIORITY:
        scores.append(evaluation.score_job(*key))
        measurements.append(drift.job(*key))
        generation.extend(evaluation.blocks(*key).values())
    training = runner.jobs(runner.ROOT, False) if include_training else []
    return training + scores + measurements + generation


def execute(gpus, *, include_training):
    queue = plan(include_training=include_training)
    folder = runner.ROOT / "generation"
    folder.mkdir(exist_ok=True)
    for item in queue:
        item.log.parent.mkdir(parents=True, exist_ok=True)
    with ExitStack() as controls:
        controls.enter_context(runner.BASE.SCHEDULER.supervisor(folder))
        if include_training:
            controls.enter_context(runner.BASE.SCHEDULER.supervisor(runner.ROOT))
            audit.development()
        info = runner.prepare(runner.ROOT, False)
        runner.BASE.schedule(runner.ROOT, queue, info, set(gpus))
    for model, bench, arm in runner.PRIORITY:
        drift.verified(drift.control(model, bench, arm), arm)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--include-training", action="store_true")
    parser.add_argument("--gpus", type=int, nargs="+", choices=range(4), default=list(range(4)))
    args = parser.parse_args()

    def interrupt(_sig, _frame):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, interrupt)
    execute(args.gpus, include_training=args.include_training)
