"""Terminal greedy, all archived tasks after every committed training stage."""
from pathlib import Path
import time

import torch

from experiments.working_memory.integrity import worker_weights
from experiments.working_memory.train import checkpoint
from looplora import run
from looplora.shared_loop.vllm import attach, engine_for
from .protocol import RANK, check_data, order, read, recipe, reference, signature, sources, treatment


def verify_rows(expected, scores, calls, width):
    if set(scores) != set(expected) or set(calls) != set(expected):
        raise ValueError("Incomplete stage matrix row.")
    for task, ref in expected.items():
        actual, counter = scores[task], calls[task]
        if (not 0 <= actual["score"] <= 1 or actual["count"] != ref["count"]
                or actual["ids_sha256"] != ref["ids_sha256"]):
            raise ValueError(f"Wrong sampled test population or invalid score for {task}.")
        if ((not width and counter) or (width and (
                counter.get("projections") != width or counter.get("forwards", 0) <= 0
                or counter.get("tokens", 0) < actual["count"]))):
            raise ValueError(f"Invalid loop call counts for {task}.")


def evaluation_sources():
    return sources("experiments/shared_loop/evaluate.py", "looplora/shared_loop/vllm.py")


def restore(engine, runner, worker, cfg, state, trained, expected):
    if bool(state["bank"]) != bool(expected):
        raise ValueError("Missing or unexpected native host.")
    if state["bank"] is not None:
        engine.restore(state["bank"])
        if worker_weights(runner, cfg.model) != trained["folded_qv"]:
            raise ValueError("HF and vLLM merged Q/V weights differ.")
    elif trained["folded_qv"]:
        raise ValueError("Unexpected folded Q/V archive.")
    if engine.engine.llm_engine.has_unfinished_requests():
        raise RuntimeError("Unfinished generation before swapping factors.")
    worker.load(state["shared"])


@torch.inference_mode()
def evaluate(model, bench, arm, selected):
    cfg = recipe(model, bench, arm)
    tasks, t = order(cfg, bench), treatment(arm)
    check_data(cfg, bench, ["test"])
    directory = Path(cfg.run_dir)
    (directory / "evaluation").mkdir(exist_ok=True)
    seal = signature(cfg, bench, arm)
    if read(directory / "config.json")["signature"] != seal:
        raise ValueError("Training and evaluation signatures differ.")
    expected = reference(model, bench, cfg.method)[0]["samples"]
    width = 0 if t.kind == "single" else (48 if model == "ouro" else 24)
    engine = engine_for(cfg, len(tasks))
    runner, worker = attach(engine, cfg, t.kind, RANK)
    code = evaluation_sources()
    for stage in selected:
        if not 1 <= stage <= len(tasks):
            raise ValueError("Invalid stage.")
        start = time.monotonic()
        marker = directory / "evaluation" / f"stage-{stage}.json"
        state, trained = checkpoint(directory, stage, seal)
        identity = dict(stage=stage, training_signature=seal, checkpoint_sha256=trained["sha256"],
                        inference_sources=code, protocol="eager-historical", depth=cfg.train_depth)
        if marker.exists():
            if read(marker)["binding"] != identity:
                raise ValueError("Stale evaluation.")
            continue
        if state["shared"]["count"] != stage:
            raise ValueError("Wrong calibration step in checkpoint.")
        restore(engine, runner, worker, cfg, state, trained, t.host)
        del state
        rows_dir = directory / "predictions" / f"stage-{stage}"
        rows_dir.mkdir(exist_ok=True, parents=True)
        journal, bound = rows_dir / "scores.json", rows_dir / "binding.json"
        if (bound.exists() and read(bound) != identity) or (journal.exists() and not bound.exists()):
            raise ValueError("Stale partial scores.")
        run.write_json(bound, identity)
        counts = rows_dir / "counts.json"
        calls = read(counts) if counts.exists() else {}

        def predict(rows, depth, task):
            result = engine.predict_details(rows, depth, task)
            calls[task] = worker.check()
            run.write_json(counts, calls)
            return result

        scores = run.evaluate_scores(cfg, Path(cfg.manifest), {cfg.train_depth: tasks}, predict,
                                     journal=journal, prediction_dir=rows_dir)[str(cfg.train_depth)]
        verify_rows(expected, scores, calls, width)
        for task in tasks:
            if run.dataset_hash(rows_dir / f"{task}.json") != scores[task]["predictions_sha256"]:
                raise ValueError("Changed item predictions.")
        summary = dict(binding=identity, verified_qv=len(trained["folded_qv"]), scores=scores, calls=calls,
                       seconds=time.monotonic()-start)
        run.write_json(marker, summary)
        run.event("evaluation_complete", stage=stage, seconds=summary["seconds"],
                  average=100.*sum(v["score"] for v in scores.values())/len(tasks))
