"""Run test blocks, CPU re-scoring and drift on a shared pool of at most four GPUs."""

import argparse
from contextlib import ExitStack
import signal
import sys

from looplora.deferred import _read_json
from . import drift, evaluation, results, runner


def plan():
    audits, measures, blocks = [], [], []
    for bench, arm in runner.PRIORITY:
        generation = list(evaluation.blocks(bench, arm).values())
        config = generation[0].config
        output = results.REPORT / bench / f"{arm}.json"
        command = (sys.executable, "-m", f"{__package__}.results", "audit", "--bench", bench, "--arm", arm)
        audits.append(runner.BASE.Job(f"{bench} {arm} rescoring", command, config, config.with_name("rescore.log"),
                                      0, (config.with_name("results.json"), output),
                                      tuple(path for block in generation for path in block.outputs)))
        measures.append(drift.job(bench, arm))
        blocks.extend(generation)
    # A finished trajectory can begin its long teacher-forced pass while other
    # GPUs generate the remaining test rows. Scoring jobs have no visible GPU.
    return [*audits, *measures, *blocks]


def execute(gpus):
    queue = plan()
    for task in queue:
        task.log.parent.mkdir(parents=True, exist_ok=True)
    with ExitStack() as stack:
        for folder in (runner.ROOT / "generation", drift.ROOT):
            folder.mkdir(exist_ok=True)
            stack.enter_context(runner.BASE.SCHEDULER.supervisor(folder))
        info = _read_json(runner.ROOT / "preparation.json")
        runner.BASE.schedule(runner.ROOT, queue, info, gpus)
    for bench, arm in runner.PRIORITY:
        study = drift.control(bench, arm)
        drift.verified(study, arm, study.record(arm))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpus", nargs="+", type=int, choices=range(4), default=list(range(4)))
    options = parser.parse_args()

    def interrupt(_sig, _frame):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, interrupt)
    execute(set(options.gpus))
