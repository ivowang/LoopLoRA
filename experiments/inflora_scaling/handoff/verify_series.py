"""Check the transferred training state against the frozen study without writing files."""
from argparse import ArgumentParser
from pathlib import Path

from experiments.inflora_scaling import audit, ledger, protocol, scope, series
from experiments.inflora_scaling.diagonal import records as diagonal
from experiments.inflora_scaling.extra import runtime as extra
from experiments.inflora_scaling.extra.schedule import EXTRA
from experiments.inflora_scaling.plain import records as plain
from experiments.ouro_crg_full_sft.common import read


def compare(path, actual):
    protocol.check(actual == read(path), f"Transferred state differs from {path}")


def verify(tag):
    protocol.check(protocol.REPO == Path.cwd(), "Run from the reference tree with it on PYTHONPATH")
    dev = protocol.inputs(tag, "dev")
    tasks = len(protocol.settings(tag)[2])
    prefixes = range(1, tasks) if tag == scope.TRACK else ()
    jobs = [(n, None) for n in protocol.GRID] + [(None, k) for k in prefixes]
    supplements = [(n, None) for n in EXTRA] + [(None, k) for k in prefixes] if prefixes else []
    evidence = 0
    for budget, prefix in jobs:
        where, cuts, cal = ledger.verify_run(tag, budget, prefix, tensors=True, final=True)
        for n, k in series.active_jobs(tag, budget, prefix):
            mixed = prefix is not None
            result = audit.review(tag, n, k, where, cuts[n, k], mixed, cal, dev)
            compare(audit.artifact(tag, n, k, mixed), result)
            evidence += 1
    for budget, prefix in supplements:
        where, cuts, cal = extra.resolve(tag, budget, prefix, tensors=True)
        for (n, k), record in cuts.items():
            mixed = prefix is not None
            result = extra.review(tag, n, k, where, record, mixed, cal, dev)
            compare(extra.artifact(tag, n, k, mixed), result)
            evidence += 1
    immediate = 0
    for n in protocol.GRID:
        result, _ = diagonal.verify_rows(tag, n, tensors=True)
        compare(diagonal.evidence(tag, n), result)
        immediate += len(result["scores"])
        evidence += 1
        if tag == scope.TRACK:
            result, _ = plain.review(n, tensors=True)
            compare(plain.evidence(n), result)
            immediate += len(result["stages"])
            evidence += 1
    # Recovered short-budget cuts reuse the original serial training runs.
    runs = len(jobs) + len(prefixes) + (len(protocol.GRID) if tag == scope.TRACK else 0)
    return dict(tag=tag, training_runs=runs, evidence=evidence, immediate=immediate)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("tag", choices=protocol.TAGS)
    print(verify(parser.parse_args().tag))
