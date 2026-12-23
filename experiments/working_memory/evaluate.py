"""Full task-grid vLLM evaluation with per-request working memory and bound checkpoints."""

from pathlib import Path
import time

import torch

from looplora import run
from looplora.memory.vllm import build_engine
from . import features, probe
from .integrity import worker_weights
from .protocol import (MODELS, check_data, digest, order, read, recipe, reference, sources)
from .train import checkpoint, signature


def verify_rows(expected, rows, routing):
    if set(rows) != set(expected) or set(routing) != set(expected):
        raise ValueError("Incomplete task grid.")
    for task, ref in expected.items():
        actual = rows[task]
        route = routing[task]
        if (not 0 <= actual["score"] <= 1 or actual["count"] != ref["count"]
                or actual["ids_sha256"] != ref["ids_sha256"] or route["requests"] != ref["count"]
                or not route["requests"] <= route["active_tokens"] <= route["scheduled_tokens"]):
            raise ValueError(f"Score, test sample or request identity mismatch for {task}.")


def rank_effect(ranked):
    """Concatenate changes in reciprocal rank, retaining task-example identity."""
    result = {}
    for sign, mode in ((-1, "zero"), (1, "nonzero")):
        for row, tokens in enumerate(ranked[mode]):
            for rank, token in enumerate(tokens, 1):
                key = (row, token)
                result[key] = result.get(key, 0.) + sign / rank
    return result


def verify_probe(expected, actual, ranked=None):
    greedy = sum(a != b for a, b in zip(actual["zero"], actual["nonzero"], strict=True))
    stats = {"greedy_changed": greedy, "changed": greedy}
    if ranked is not None:
        # A stable argmax is compatible with a changed distribution. Require that the *direction*
        # of the change agrees across backends on the same prompt, including lower-ranked tokens.
        for mode in ranked:
            for row, token, ref in zip(ranked[mode], actual[mode], expected[mode], strict=True):
                if len(row) != len(ref) or token not in row:
                    raise ValueError("Incomplete vLLM candidate list.")
        observed = rank_effect(ranked)
        ref = rank_effect(expected)
        energy = sum(v*v for v in observed.values()) * sum(v*v for v in ref.values())
        cosine = sum(v * ref.get(k, 0.) for k, v in observed.items()) / max(energy ** .5, 1e-30)
        if cosine < .5:
            raise ValueError(f"Unmatched control effect on candidate ranks: {cosine}.")
        stats["rank_delta_cosine"] = cosine
        stats["changed"] = sum(a != b for a, b in zip(ranked["zero"], ranked["nonzero"], strict=True))
    if not stats["changed"]:
        raise ValueError("No response to the nonzero control intervention.")
    for mode in ("zero", "nonzero"):
        pairs = list(zip(expected[mode], actual[mode], strict=True))
        top1 = sum(row[0] == v for row, v in pairs)
        topk = sum(v in row for row, v in pairs)
        if topk < .875 * len(pairs) or top1 < .5 * len(pairs):
            raise ValueError(f"Inconsistent {mode} first-token readouts: {top1}/{topk}/{len(pairs)}.")
        stats[mode] = {"total": len(pairs), "top1": top1, "topk": topk}
    return stats


def verify_cached(second):
    if len(second) < 2 or sum(second) < .8 * len(second):
        raise ValueError("Missing or inconsistent cached generation under a matching HF prefix.")
    return sum(second)


def canary(cfg, engine, router, files):
    path = features.folder(cfg) / "probe.json"
    if run.dataset_hash(path) != files["probe_sha256"]:
        raise ValueError("Changed HF control probe.")
    data = read(path)
    prompts = data["prompts"]
    actual, details, ranked = {}, {}, {}
    for name, ctrl in probe.controls(prompts, MODELS[cfg.model][0], cfg.device).items():
        router.configure(prompts, ctrl)
        sampling = engine.sampling_params(temperature=0., max_tokens=2, detokenize=False,
                                          ignore_eos=True, logprobs=10)
        outputs = engine.engine.generate([{"prompt_token_ids": row} for row in prompts], sampling, use_tqdm=False)
        if [out.prompt_token_ids for out in outputs] != prompts:
            raise ValueError("Development prompts reordered.")
        tokens = [list(out.outputs[0].token_ids) for out in outputs]
        tables = [out.outputs[0].logprobs[0] for out in outputs]
        ranked[name] = [sorted(table, key=lambda tok: -table[tok].logprob)[:10] for table in tables]
        actual[name] = [row[0] for row in tokens]
        details[name] = router.validate()
        second = [row[1] in ref for row, first, ref in zip(tokens, data["expected"][name],
                                                          data["next"][name], strict=True)
                  if len(row) == 2 and row[0] == first[0]]
        details[name].update(second_top10=verify_cached(second), second_total=len(second), tokens=tokens, top=ranked[name])
    stats = verify_probe(data["expected"], actual, ranked)
    run.event("development_control_check", **stats, details=details)
    return stats | {"details": details}


def evaluation_sources():
    return {**sources("evaluate", "probe"),
            "vllm_memory": run.dataset_hash(Path(__file__).parents[2] / "looplora/memory/vllm.py")}


def stage_path(directory, stage):
    return directory / "evaluation" / f"stage-{stage}.json"


@torch.no_grad()
def evaluate(model, bench, arm, dev, selected):
    cfg = recipe(model, bench, arm, dev=dev)
    tasks = order(cfg, bench)
    check_data(cfg, bench, [cfg.eval_split])
    directory = Path(cfg.run_dir)
    (directory / "evaluation").mkdir(exist_ok=True)
    files = features.receipt(cfg, bench)
    seal = signature(cfg, bench, arm, files)
    if read(directory / "config.json")["signature"] != seal:
        raise ValueError("Training and evaluation signatures differ.")
    code = evaluation_sources()
    engine, router = build_engine(cfg, len(tasks))
    if dev:
        run.write_json(directory / "canary.json", canary(cfg, engine, router, files))
    for stage in selected:
        if not 1 <= stage <= len(tasks):
            raise ValueError("Invalid stage.")
        start = time.monotonic()
        marker = stage_path(directory, stage)
        state, trained = checkpoint(directory, stage, seal)
        identity = {"stage": stage, "training_signature": seal, "checkpoint_sha256": trained["sha256"],
                    "inference_sources": code, "features_sha256": digest(files)}
        if marker.exists():
            if read(marker)["binding"] != identity:
                raise ValueError("Refusing to mix different stage weights or evaluation recipes.")
            continue
        if (state["bank"] is None) != (arm == "wm"):
            raise ValueError("Adapter mismatch.")
        if state["bank"] is not None:
            engine.restore(state["bank"])
            runner = engine.engine.llm_engine.model_executor.driver_worker.worker.model_runner
            folded = worker_weights(runner, cfg.model)
            if folded != trained["folded_qv"]:
                mismatched = [name for name in folded if folded[name] != trained["folded_qv"].get(name)]
                raise ValueError(f"Worker Q/V mismatch at stage {stage}: {mismatched}")
        elif trained["folded_qv"]:
            raise ValueError("Unexpected standalone Q/V update.")
        matrix = state["controller"].to(cfg.device)
        del state
        rows_dir = directory / "predictions" / f"stage-{stage}"
        rows_dir.mkdir(exist_ok=True, parents=True)
        journal = rows_dir / "scores.json"
        bound = rows_dir / "binding.json"
        if bound.exists() and read(bound) != identity or journal.exists() and not bound.exists():
            raise ValueError("Stale partial scores.")
        run.write_json(bound, identity)
        stats = rows_dir / "routing.json"
        routing = read(stats) if stats.exists() else {}

        def predict(rows, depth, task):
            inputs = features.eval_inputs(engine.tokenizer, cfg, task, rows)
            keys = features.load_keys(cfg, files, task, cfg.eval_split, inputs).to(cfg.device)
            router.configure(inputs, torch.nn.functional.linear(keys, matrix))
            predictions = engine.predict_details(rows, depth, task)
            routing[task] = router.validate()
            run.write_json(stats, routing)
            return predictions

        scores = run.evaluate_scores(cfg, Path(cfg.manifest), {cfg.train_depth: tasks}, predict,
                                     journal=journal, prediction_dir=rows_dir)[str(cfg.train_depth)]
        if not dev:
            expected = reference(model, bench, cfg.method)[0]["samples"]
            verify_rows(expected, scores, routing)
        for task in tasks:
            if run.dataset_hash(rows_dir / f"{task}.json") != scores[task]["predictions_sha256"]:
                raise ValueError("Changed item predictions.")
        summary = {"binding": identity, "verified_qv": len(trained["folded_qv"]), "scores": scores, "routing": routing, "seconds": time.monotonic() - start}
        run.write_json(marker, summary)
        run.event("evaluation_complete", stage=stage, seconds=summary["seconds"],
                  average=100. * sum(x["score"] for x in scores.values()) / len(tasks))

