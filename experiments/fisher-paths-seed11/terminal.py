"""Re-evaluate terminal checkpoints in opposite orders in two fresh vLLM engines per group."""

from argparse import ArgumentParser
from functools import partial
from importlib import import_module
from pathlib import Path
from statistics import mean
from tempfile import TemporaryDirectory

import torch

from looplora import deferred, run
from looplora.reproduce import require_digest, write_if_unset
from . import audit, evaluation, manifest, results, runner
from .runner import BASE, MAIN, DEPTH, protocol, read

replay = import_module("experiments.inkling-fisher-ablation-seed11.retest")
ROOT = runner.ROOT / "terminal"
ORDER = (MAIN, "prediction-only", "multi-local", "final-local", "final-fisher", "without-fisher")
PASSES = {"forward": ORDER, "reverse": ORDER[::-1]}
MODULE = f"{__package__}.terminal"


def job(model, bench, key="forward"):
    folder = ROOT / f"{model}-{bench}" / key
    cmd = (*runner.command(model, MODULE), "worker", "--model", model, "--bench", bench, "--pass-name", key)
    inputs = tuple(evaluation.report(model, bench, a) for a in runner.ARMS)
    config = runner.ROOT / model / bench / "prediction-only/config.json"
    return BASE.Job(
        f"{model} {bench} terminal replay {key}",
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


def worker(model, bench, key):
    task = job(model, bench, key)
    gpu = runner.leased_gpu(task)
    cfg = protocol.config(results.existing(model, bench, MAIN)["run"])
    ref = evaluation.check_protocol(model, bench, cfg)
    n = len(ref.order)
    engine = deferred._vllm_backend(cfg, DEPTH[model], n)
    checks, digests = {}, {}
    with TemporaryDirectory(prefix="pass-", dir=task.log.parent) as temp:
        directory = Path(temp)
        for arm in PASSES[key]:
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
                order=list(PASSES[key]),
                arms=checks,
                gpu=gpu,
                code=code(),
                evaluator=ref.evaluator,
                protocol=ref.protocol,
            ),
        )
        directory.rename(task.outputs[0].parent)


def verify_engines(model, bench, prior, digests, receipts):
    if set(receipts) != set(PASSES):
        raise ValueError("Missing terminal repeat.")
    for key, receipt in receipts.items():
        if (
            receipt["code"] != code()
            or receipt["order"] != list(PASSES[key])
            or receipt["gpu"] not in BASE.PHYSICAL_GPUS
            or receipt["protocol"] != prior["evaluation"]
            or receipt["evaluator"] != prior["evaluator"]
            or (receipt["model"], receipt["bench"]) != (model, bench)
        ):
            raise ValueError("Changed retest protocol.")
        check_weights(digests, receipt["arms"])
    for arm in ORDER:
        if len({r["arms"][arm]["before"] for r in receipts.values()}) != 1:
            raise ValueError("Different projections deployed for the same checkpoint.")


def differences(task, examples, outputs):
    first, last = outputs["forward"], outputs["reverse"]
    result = {k: replay.differences(task, examples, outputs["official"], outputs[k]) for k in PASSES}
    result["between"] = replay.differences(task, examples, first, last)
    return result


def account(changes):
    totals = {k: sum(row[k] for row in changes.values()) for k in next(iter(changes.values()))}
    return {"changes": changes, "totals": totals}


def compare(model, bench):
    paths = {key: job(model, bench, key).outputs[0] for key in PASSES}
    records = {a: results.validated(model, bench, a) for a in ORDER}
    benchmark = records[MAIN]
    n, depth = len(benchmark["order"]), DEPTH[model]
    receipts = {k: read(p) for k, p in paths.items()}
    data = {"receipts": receipts, "arms": {}}
    for arm in ORDER:
        record = records[arm]["run"]
        cfg = protocol.config(record)
        require_digest(*protocol.checkpoint(record, n))
        prior = record["matrix"][str(n)]
        folders = {"official": Path(cfg.run_dir) / "predictions" / f"stage-{n}-depth-{depth}"}
        scores = {"official": prior}
        for key, path in paths.items():
            journal = require_digest(path.parent / f"{arm}.json", receipts[key]["arms"][arm]["journal"])
            scores[key] = read(journal)[str(depth)]
            if scores[key].keys() != prior.keys():
                raise ValueError("Missing retest tasks.")
            folders[key] = path.parent / arm
        changes = {k: {} for k in (*PASSES, "between")}
        for task in benchmark["order"]:
            examples = run.evaluation_records(cfg, Path(cfg.manifest), task, depth)
            outputs = {}
            for key, directory in folders.items():
                sample = directory / f"{task}.json"
                audit.rescore(cfg, sample, task, examples, scores[key][task])
                outputs[key] = protocol.read(sample)
            for key, value in differences(task, examples, outputs).items():
                changes[key][task] = value
        row = {k: account(cells) for k, cells in changes.items()}
        for key in PASSES:
            row[key].update(
                scores=scores[key],
                official=record["metrics"]["average"],
                repeat=mean(item["score"] for item in scores[key].values()),
            )
        data["arms"][arm] = row
    verified_arms = verify(model, bench, records, data)
    out = results.REPORT / f"{model}-{bench}/terminal.json"
    write_if_unset(out, data)
    total = sum(r[k]["totals"]["count"] for r in verified_arms.values() for k in PASSES)
    print(model, bench, "checked", total, flush=True)


def verify_changes(data, counts):
    changes = data["changes"]
    if set(changes) != set(counts):
        raise ValueError("Incomplete paired terminal differences.")
    for name, n in counts.items():
        item = changes[name]
        if (
            item["count"] != n
            or any(type(v) is not int or not 0 <= v <= n for v in item.values())
            or item["score_up"] + item["score_down"] + item["score_same"] != n
            or item["score_up"] + item["score_down"] > item["text"]
            or item.get("wrong_to_correct", item["score_up"]) != item["score_up"]
            or item.get("correct_to_wrong", item["score_down"]) != item["score_down"]
        ):
            raise ValueError(f"Invalid repeated response accounting for {name}.")
    if data["totals"] != account(changes)["totals"]:
        raise ValueError("Invalid aggregate change counts.")


def verify_row(data, depth, digest, counts, official):
    row = data["scores"]
    if (
        results.file_hash({str(depth): row}) != digest
        or set(counts) != set(row)
        or any(row[t]["count"] != n for t, n in counts.items())
        or data["official"] != official
        or data["repeat"] != mean(r["score"] for r in row.values())
    ):
        raise ValueError("Missing tasks, altered terminal journal or score.")
    verify_changes(data, counts)


def verify_switches(count, correct, changes):
    """Check that three binary correctness vectors can realize all the published pair counts."""
    a, b, c = correct
    intersections = []
    for key, x, y in (("forward", a, b), ("reverse", a, c), ("between", b, c)):
        cell = changes[key]
        up, down = cell["score_up"], cell["score_down"]
        if (
            cell.get("wrong_to_correct") != up
            or cell.get("correct_to_wrong") != down
            or not 0 <= up <= count - x
            or not 0 <= down <= x
            or y - x != up - down
        ):
            raise ValueError("Infeasible pass@1 changes.")
        intersections.append(x - down)
    ab, ac, bc = intersections
    # Every cell of the 2 x 2 x 2 table has to be nonnegative for one common triple intersection.
    lower = max(0, ab + ac - a, ab + bc - b, ac + bc - c)
    upper = min(ab, ac, bc, count - a - b - c + ab + ac + bc)
    if lower > upper:
        raise ValueError("The three correctness pairs cannot come from the same test set.")


def verify_distances(field, distances, count):
    total = sum(distances)
    # A binary finish reason is either shared by all three or differs in two pairs.
    if 2 * max(distances) > total or (field == "finish" and (total % 2 or total > 2 * count)):
        raise ValueError("Inconsistent three-way differences.")


def verify(model, bench, records, data):
    receipts, arms = data["receipts"], data["arms"]
    prior = records["prediction-only"]
    counts = {task: x["count"] for task, x in prior["samples"].items()}
    identities = {t: (counts[t], x["ids_sha256"]) for t, x in prior["samples"].items()}
    snapshots = {a: protocol.checkpoint(rec["run"], len(counts))[1] for a, rec in records.items()}
    verify_engines(model, bench, prior, snapshots, receipts)
    if set(arms) != set(ORDER):
        raise ValueError("Incomplete terminal retest.")
    for a, row in arms.items():
        original = records[a]["run"]
        official = original["metrics"]["average"]
        if set(row) != {*PASSES, "between"}:
            raise ValueError("Missing pair of generation rounds.")
        for key in PASSES:
            BASE.MAIN.validate_row(row[key]["scores"], identities, f"{model}/{bench}/{a}/{key}")
            verify_row(row[key], DEPTH[model], receipts[key]["arms"][a]["journal"], counts, official)
        verify_changes(row["between"], counts)
        for task, count in counts.items():
            for field in ("text", "finish", "score_same"):
                distances = [r["changes"][task][field] for r in row.values()]
                if field == "score_same":
                    distances = [count - s for s in distances]
                verify_distances(field, distances, count)
            if bench == "crg":
                scores = [original["matrix"][str(len(counts))], row["forward"]["scores"], row["reverse"]["scores"]]
                verify_switches(
                    count, [s[task]["correct"] for s in scores], {k: r["changes"][task] for k, r in row.items()}
                )
    return arms


def verified(model, bench, records):
    return verify(model, bench, records, read(results.REPORT / f"{model}-{bench}/terminal.json"))


def schedule(groups, gpus):
    jobs = [job(*pair, key) for pair in groups for key in PASSES]
    for task in jobs:
        task.log.parent.mkdir(exist_ok=True, parents=True)
    with BASE.SCHEDULER.supervisor(ROOT):
        BASE.schedule(runner.ROOT, jobs, read(runner.ROOT / "preparation.json"), set(gpus))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("run", "worker", "audit"))
    parser.add_argument("--model", choices=DEPTH)
    parser.add_argument("--bench", choices=BASE.TASKS)
    parser.add_argument("--pass-name", choices=PASSES)
    parser.add_argument("--gpus", type=int, nargs="+", choices=range(4), default=list(range(4)))
    args = parser.parse_args()
    keys = [
        (m, b)
        for m, b in reversed(results.GROUPS)
        if (not args.model or m == args.model) and (not args.bench or b == args.bench)
    ]
    if args.action == "worker":
        (pair,) = keys
        if not args.pass_name:
            parser.error("Specify --pass-name with worker.")
        worker(*pair, args.pass_name)
    elif args.action == "run":
        schedule(sorted(keys, key=lambda x: (x[0] != "inkling", x[1] != "trace")), args.gpus)
    else:
        for pair in keys:
            compare(*pair)
        if set(keys) == set(results.GROUPS):
            manifest.seal_retests(results.REPORT)
