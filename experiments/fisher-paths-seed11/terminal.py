"""One common vLLM engine per comparison, with independent checks of deployed Q and V weights."""

from argparse import ArgumentParser
from functools import partial
from importlib import import_module
from pathlib import Path
from statistics import mean
from tempfile import TemporaryDirectory

import torch

from looplora import deferred, run
from looplora.reproduce import require_digest, write_if_unset
from . import audit, evaluation, results, runner
from .runner import BASE, MAIN, DEPTH, protocol, read

replay = import_module("experiments.inkling-fisher-ablation-seed11.retest")
ROOT = runner.ROOT / "terminal"
ORDER = (MAIN, "prediction-only", "multi-local", "final-local", "final-fisher", "without-fisher")
MODULE = f"{__package__}.terminal"


def job(model, bench):
    folder = ROOT / f"{model}-{bench}"
    cmd = (*runner.command(model, MODULE), "worker", "--model", model, "--bench", bench)
    inputs = tuple(evaluation.report(model, bench, a) for a in runner.ARMS)
    config = runner.ROOT / model / bench / "prediction-only/config.json"
    return BASE.Job(
        f"{model} {bench} terminal replay",
        cmd,
        config,
        folder / "vllm.log",
        1,
        (folder / "data/receipt.json",),
        inputs,
    )


def check_weights(digests, states):
    if set(digests) != set(ORDER) or set(states) != set(ORDER):
        raise ValueError("Missing terminal checkpoint.")
    fingerprints = set()
    for arm, item in states.items():
        value = item["before"]
        if (
            not BASE.MAIN.is_digest(value)
            or item["after"] != value
            or item["checkpoint"] != digests[arm]
            or value in fingerprints
        ):
            raise ValueError("Wrong, duplicate or changing effective projections.")
        fingerprints.add(value)


def source(model, bench, arm, ref):
    rec = results.validated(model, bench, arm)["run"]
    cfg = protocol.config(rec)
    evaluation.reference(model, bench, cfg)
    n = len(ref.order)
    path, sha = protocol.checkpoint(rec, n)
    saved = torch.load(require_digest(path, sha), map_location="cpu", mmap=True, weights_only=True)
    if (
        cfg.method != "shared_fisher_lora"
        or cfg.rank != 8
        or saved["done"] != n
        or len(saved["bank"]) != (24 if model == "inkling" else 48)
        or saved["config"] != runner.as_json(run.configuration_settings(cfg))
        or saved["evaluation"] != ref.protocol
        or run.eval_plan(cfg, ref.order, n) != ref.plans[n]
    ):
        raise ValueError(f"Changed deployment protocol for {arm}.")
    return cfg, saved["bank"], sha


def code():
    modules = [Path(__file__), Path(replay.__file__), Path(replay.REPLAY.__file__)]
    return {p.relative_to(BASE.REPO).as_posix(): run.dataset_hash(p) for p in modules}


def worker(model, bench):
    task = job(model, bench)
    gpu = runner.leased_gpu(task)
    cfg = protocol.config(results.existing(model, bench, MAIN)["run"])
    ref = evaluation.check_protocol(model, bench, cfg)
    n = len(ref.order)
    engine = deferred._vllm_backend(cfg, DEPTH[model], n)
    checks, digests = {}, {}
    with TemporaryDirectory(prefix="pass-", dir=task.log.parent) as temp:
        directory = Path(temp)
        for arm in ORDER:
            config, bank, digests[arm] = source(model, bench, arm, ref)
            engine.config = config
            engine.restore(bank)
            merged = {name: replay.collapse(part, n) for name, part in bank.items()}
            verify = partial(replay.REPLAY.deployed, backbone=model, weights=engine.weights, bank=merged)
            (before,) = engine.engine.apply_model(verify)
            journal = directory / f"{arm}.json"
            run.evaluate_scores(
                config,
                ref.manifest,
                ref.plans[n],
                engine.predict_details,
                journal=journal,
                prediction_dir=directory / arm,
            )
            (after,) = engine.engine.apply_model(verify)
            checks[arm] = dict(
                checkpoint=digests[arm], before=before, after=after, journal=run.dataset_hash(journal)
            )
        check_weights(digests, checks)
        run.write_json(
            directory / "receipt.json",
            dict(
                model=model,
                bench=bench,
                order=list(ORDER),
                arms=checks,
                gpu=gpu,
                code=code(),
                evaluator=ref.evaluator,
                protocol=ref.protocol,
            ),
        )
        directory.rename(task.outputs[0].parent)


def compare(model, bench):
    path = job(model, bench).outputs[0]
    folder = path.parent
    receipt = read(path)
    benchmark = results.existing(model, bench, MAIN)
    ref = results.validated(model, bench, "prediction-only")
    if (
        receipt["code"] != code()
        or receipt["order"] != list(ORDER)
        or receipt["gpu"] not in BASE.PHYSICAL_GPUS
        or receipt["protocol"] != ref["evaluation"]
        or receipt["evaluator"] != ref["evaluator"]
        or (receipt["model"], receipt["bench"]) != (model, bench)
    ):
        raise ValueError("Changed retest protocol.")
    n, depth = len(benchmark["order"]), DEPTH[model]
    digests, records = {}, {}
    for arm in ORDER:
        record = results.validated(model, bench, arm)["run"]
        cfg = protocol.config(record)
        snapshot, digests[arm] = protocol.checkpoint(record, n)
        require_digest(snapshot, digests[arm])
        prior = record["matrix"][str(n)]
        journal = require_digest(folder / f"{arm}.json", receipt["arms"][arm]["journal"])
        scores = read(journal)[str(depth)]
        if scores.keys() != prior.keys():
            raise ValueError("Missing retest tasks.")
        old = Path(cfg.run_dir) / "predictions" / f"stage-{n}-depth-{depth}"
        changes = {}
        for task in benchmark["order"]:
            examples = run.evaluation_records(cfg, Path(cfg.manifest), task, depth)
            outputs = []
            for directory, row in ((old, prior), (folder / arm, scores)):
                sample = directory / f"{task}.json"
                audit.rescore(cfg, sample, task, examples, row[task])
                outputs.append(protocol.read(sample))
            changes[task] = replay.differences(task, examples, *outputs)
        totals = {k: sum(row[k] for row in changes.values()) for k in next(iter(changes.values()))}
        records[arm] = dict(
            scores=scores,
            official=record["metrics"]["average"],
            changes=changes,
            totals=totals,
            repeat=mean(item["score"] for item in scores.values()),
        )
    check_weights(digests, receipt["arms"])
    out = results.REPORT / f"{model}-{bench}/terminal.json"
    write_if_unset(out, {"receipt": receipt, "arms": records})
    print(model, bench, "checked", sum(v["totals"]["count"] for v in records.values()), flush=True)


def verify_row(data, depth, digest, counts, official):
    row, changes = data["scores"], data["changes"]
    if (
        results.file_hash({str(depth): row}) != digest
        or set(counts) != set(changes)
        or set(counts) != set(row)
        or data["official"] != official
        or data["repeat"] != mean(r["score"] for r in row.values())
    ):
        raise ValueError("Missing tasks, altered terminal journal or score.")
    for name, n in counts.items():
        item = changes[name]
        if (
            row[name]["count"] != n
            or item["count"] != n
            or any(type(v) is not int or not 0 <= v <= n for v in item.values())
            or item["score_up"] + item["score_down"] + item["score_same"] != n
            or item["score_up"] + item["score_down"] > item["text"]
        ):
            raise ValueError(f"Invalid repeated response accounting for {name}.")
    if data["totals"] != {k: sum(row[k] for row in changes.values()) for k in next(iter(changes.values()))}:
        raise ValueError("Invalid aggregate change counts.")


def verified(model, bench, records):
    data = read(results.REPORT / f"{model}-{bench}/terminal.json")
    receipt, arms = data["receipt"], data["arms"]
    prior = records["prediction-only"]
    counts = {task: x["count"] for task, x in prior["samples"].items()}
    if (
        set(arms) != set(ORDER)
        or (receipt["model"], receipt["bench"]) != (model, bench)
        or receipt["order"] != list(ORDER)
        or receipt["gpu"] not in BASE.PHYSICAL_GPUS
        or receipt["evaluator"] != prior["evaluator"]
        or receipt["protocol"] != prior["evaluation"]
        or receipt["code"] != code()
    ):
        raise ValueError("Unverified retest configuration.")
    snapshots = {a: protocol.checkpoint(rec["run"], len(counts))[1] for a, rec in records.items()}
    check_weights(snapshots, receipt["arms"])
    for a, row in arms.items():
        official = records[a]["run"]["metrics"]["average"]
        verify_row(row, DEPTH[model], receipt["arms"][a]["journal"], counts, official)
    return arms


def schedule(groups, gpus):
    jobs = [job(*key) for key in groups]
    for task in jobs:
        task.log.parent.mkdir(exist_ok=True, parents=True)
    with BASE.SCHEDULER.supervisor(ROOT):
        BASE.schedule(runner.ROOT, jobs, read(runner.ROOT / "preparation.json"), set(gpus))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("run", "worker", "audit"))
    parser.add_argument("--model", choices=DEPTH)
    parser.add_argument("--bench", choices=BASE.TASKS)
    parser.add_argument("--gpus", type=int, nargs="+", choices=range(4), default=list(range(4)))
    args = parser.parse_args()
    keys = [
        (m, b)
        for m, b in reversed(results.GROUPS)
        if (not args.model or m == args.model) and (not args.bench or b == args.bench)
    ]
    if args.action == "worker":
        (pair,) = keys
        worker(*pair)
    elif args.action == "run":
        schedule(sorted(keys, key=lambda x: (x[0] != "inkling", x[1] != "trace")), args.gpus)
    else:
        for pair in keys:
            compare(*pair)
