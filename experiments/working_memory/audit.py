"""Check every feature shard and stage marker before admission and before reporting."""

from pathlib import Path

from looplora import run
from . import features
from .evaluate import evaluation_sources, stage_path, verify_probe, verify_rows
from .protocol import ARMS, BENCHES, MODELS, check_data, digest, order, read, recipe, reference, spec
from .train import signature, verify_budget


def verify_binding(marker, expected, projections):
    if marker["binding"] != expected or marker["verified_qv"] != projections:
        raise ValueError("Stage inference and training receipts differ.")


def verify_development(directory, files):
    path = directory.parent / "features/probe.json"
    if run.dataset_hash(path) != files["probe_sha256"]:
        raise ValueError("Wrong development control probe.")
    probe = read(path)
    report = read(directory / "canary.json")
    matches = {}
    for mode in ("zero", "nonzero"):
        d = report["details"][mode]
        if (any(len(row) != 2 for row in d["tokens"])
                or any(len(set(row)) != 10 or len(row) != 10 for row in d["top"])):
            raise ValueError("Malformed prediction or candidate list in the development probe.")
        matches[mode] = [row[0] for row in d["tokens"]]
        comparisons = [row[1] in top for row, first, top in zip(
            d["tokens"], probe["expected"][mode], probe["next"][mode], strict=True)
            if row[0] == first[0]]
        if (len(comparisons) < 2 or sum(comparisons) < .8 * len(comparisons)
                or (sum(comparisons), len(comparisons)) != (d["second_top10"], d["second_total"])
                or d["reached"] != len(probe["prompts"])):
            raise ValueError("Missing or inconclusive cached prediction checks.")
    ranked = {name: report["details"][name]["top"] for name in matches}
    if verify_probe(probe["expected"], matches, ranked) != {k: v for k, v in report.items() if k != "details"}:
        raise ValueError("Inconsistent development metrics.")


def verify_trajectory(model, bench, arm, files, dev):
    cfg = recipe(model, bench, arm, dev=dev)
    tasks = order(cfg, bench)
    directory = Path(cfg.run_dir)
    seal = signature(cfg, bench, arm, files)
    training = read(directory / "training.json")
    if (digest(read(directory / "config.json")) != digest(spec(cfg, bench, arm) | {"signature": seal})
            or training["signature"] != seal or len(training["stages"]) != len(tasks)):
        raise ValueError(f"Changed recipe: {directory}")
    if dev:
        verify_development(directory, files)
    hashes = evaluation_sources()
    for stage, task in enumerate(tasks, start=1):
        trained = read(directory / f"stage-{stage}.json")
        sha = run.dataset_hash(directory / f"stage-{stage}.pt")
        stats = trained["statistics"]
        if (trained["stage"] != stage or trained["sha256"] != sha or trained["signature"] != seal
                or stats["task"] != task or training["stages"][str(stage)] != stats):
            raise ValueError(f"Changing stage identity at {directory}/{stage}")
        if not dev:
            verify_budget(cfg, bench, arm, stage, stats)
        evaluated = read(stage_path(directory, stage))
        expected = {"stage": stage, "training_signature": seal, "checkpoint_sha256": sha,
                    "inference_sources": hashes, "features_sha256": digest(files)}
        if bool(trained["folded_qv"]) != (arm != "wm"):
            raise ValueError("Incorrect Q/V bank.")
        verify_binding(evaluated, expected, len(trained["folded_qv"]))
        rows, routes = evaluated["scores"], evaluated["routing"]
        if dev:
            if set(tasks) != set(rows) or any(row["count"] != cfg.eval_cap for row in rows.values()):
                raise ValueError("Incomplete development row.")
        else:
            verify_rows(reference(model, bench, cfg.method)[0]["samples"], rows, routes)
        for t in tasks:
            predictions = directory / "predictions" / f"stage-{stage}" / f"{t}.json"
            if routes[t]["reached"] != rows[t]["count"] or run.dataset_hash(predictions) != rows[t]["predictions_sha256"]:
                raise ValueError("Incomplete routing or changed item predictions.")


def verify_all(dev):
    for model in MODELS:
        for bench in BENCHES:
            cfg = recipe(model, bench, "wm", dev=dev)
            check_data(cfg, bench, ("train", "calibration", cfg.eval_split))
            files = features.receipt(cfg, bench)
            for name, row in files["files"].items():
                if run.dataset_hash(features.folder(cfg) / name) != row["sha256"]:
                    raise ValueError(f"Changed input features: {name}")
            for arm in ARMS:
                verify_trajectory(model, bench, arm, files, dev)

