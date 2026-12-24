"""Preflight comparisons, an anonymous held-out pass, and independent stage rescoring."""
import math
from pathlib import Path
from statistics import fmean
import time

import torch

from experiments.working_memory.train import checkpoint
from looplora import run
from looplora.shared_loop.vllm import attach, engine_for
from looplora.training import prompt_ids
from . import panel
from .evaluate import evaluation_sources, restore
from .protocol import (BENCHES, CORE, MODELS, RANK, ROOT, check_data, digest, order, read, recipe, signature,
                       sources, treatment)


def check_gradients(probes, t, stage):
    start, next_step = probes[:2]
    if start["history_norm"] != 0. or ((stage > 1 and t.strength) != (next_step["history_norm"] > 0)):
        raise ValueError(f"Wrong history gradient at stage {stage}.")
    if t.kind != "single":
        if stage == 1 and start["a"]["ce"] != 0.:
            raise ValueError("Nonzero A gradient at zero-output initialization.")
        for key in ("a", "b0", "b1"):
            if not next_step[key]["ce"] > 0.:
                raise ValueError(f"Inactive {key} after first step at {stage}.")


def preflight(arms):
    from .acceptance import close
    summary = {}
    for model in MODELS:
        for bench in BENCHES:
            base = ROOT / "preflight" / model / bench
            fit = read(base / "fit.json")
            ref = [6] if model == "inkling" else list(range(24))
            for pair in fit["cases"].values():
                for values in pair.values():
                    if "replay" in values and values["replay"]["direct_core_layers"] != ref:
                        raise ValueError("Unexpected direct replay layers.")
            common = set()
            cases = {}
            for arm in dict.fromkeys(["lag", *arms]):
                path = base / arm
                stages = read(path / "training.json")["stages"]
                commit = []
                for i in range(1, 4):
                    stats = stages[str(i)]
                    check_gradients(stats["gradient_probes"], treatment(arm), i)
                    commit.append({k: stats[k] for k in ("task", "batches_sha256", "tokens", "padded_tokens",
                                                         "example_exposures", "calibration_tokens", "count")})
                common.add(digest(commit))
                decode = read(path / "decode.json")
                probe = read(path / "probe.json")
                cases[arm] = dict(steps=commit, reads=probe["summary"], cosine=probe["first_token_rank_cosine"],
                                  singleton=decode["reload"]["single_match"], probe=digest(probe),
                                  verification=close(model, bench, arm, probe, decode))
            if len(common) != 1:
                raise ValueError("Unequal preflight batch exposure.")
            summary[f"{model}-{bench}"] = {"fit": fit, "cases": cases}
    return summary


def references():
    from experiments.working_memory.report import checked_eager, control, frozen
    from .protocol import HERE, reference
    bound = {}
    for model in MODELS:
        for bench in BENCHES:
            for label in ("lora", "inflora", "sd-lora", "final-fisher", "ours-rank8"):
                data, rec = (reference(model, bench, "sd_lora") if label == "sd-lora"
                             else control(model, bench, label))
                row = dict(archive=digest(rec), order=data["order"], frozen=digest(frozen(data)),
                           samples=digest(data["samples"]))
                if model == "ouro" and label in ("lora", "inflora"):
                    row["eager"] = digest(checked_eager(
                        HERE.parent / "working_memory/report/ouro-eager", bench, label))
                bound[f"{model}-{bench}-{label}"] = row
    return bound


def snapshots():
    from experiments.working_memory.runner import Job, worker
    from looplora.backends import model_snapshot
    result = {}
    for model in MODELS:
        cfg = recipe(model, "trace", "lag")
        _, env = worker(Job("train", model, "trace"), "GPU-000", False)
        root = Path(env.get(f"LOOPLORA_{model.upper()}_SNAPSHOT", model_snapshot(model, cfg.cache_dir)))
        hashes = {p.name: run.dataset_hash(p) for p in sorted(root.iterdir())
                  if p.is_file() and p.suffix in (".json", ".txt", ".safetensors", ".py")}
        if not {"tokenizer.json", "config.json"} <= hashes.keys() or not any(
                key.endswith(".safetensors") for key in hashes):
            raise ValueError(f"Incomplete snapshot for {model}.")
        result[model] = hashes
    return result


PROTECTED_WAVE = (*CORE, "protect-sd-lora")


def wave(arms):
    members = set(arms)
    if (not arms or len(members) != len(arms)
            or (members.intersection(PROTECTED_WAVE) and members != set(PROTECTED_WAVE))):
        raise ValueError("Keep the four primary arms and their registered SD control together.")


def lock(arms, *, create=False):
    """Freeze the full wave independently of results and before any audit/test generation."""
    wave(arms)
    arms = tuple(sorted(arms))
    path = ROOT / f"release-{digest(arms)[:16]}.json"
    if not create and not path.is_file():
        raise FileNotFoundError(path)
    def plan(model, bench, arm):
        cfg = recipe(model, bench, arm)
        return dict(signature=signature(cfg, bench, arm), manifest=run.dataset_hash(Path(cfg.manifest)))
    data = dict(arms=arms, readout="native terminal CE only", inference=evaluation_sources(),
                files=sources("experiments/shared_loop/validation.py", "experiments/shared_loop/runner.py",
                              "experiments/shared_loop/acceptance.py", "experiments/shared_loop/layer_probe.py",
                              "experiments/shared_loop/batch_probe.py",
                              "experiments/shared_loop/gap_probe.py", "experiments/shared_loop/replay_probe.py",
                              "experiments/shared_loop/controls.py", "experiments/shared_loop/panel.py",
                              "experiments/shared_loop/report.py", "experiments/shared_loop/paired.py",
                              "experiments/shared_loop/stability.py",
                              "experiments/shared_loop/sd_report.py", "experiments/fisher-paths-seed11/uncertainty.py",
                              "experiments/refinement-drift-seed11/analysis.py",
                              "experiments/refinement-drift-seed11/protocol.py",
                              "experiments/working_memory/report.py", "experiments/loop-interventions-seed11/inputs.py"),
                references=references(), snapshots=snapshots(),
                partition=panel.FROZEN, audit="greedy 192, 1856 prompt tokens",
                prompt_keys={f"{m}-{b}":run.dataset_hash(panel.PANEL/f"{b}-{m}.json")
                             for m in MODELS for b in BENCHES},
                preflight=digest(preflight(arms)),
                plans={f"{m}-{b}-{a}": plan(m, b, a) for m in MODELS for b in BENCHES for a in arms})
    if path.exists() and digest(read(path)) != digest(data):
        raise ValueError("Another release for these treatments already exists.")
    if create and not path.exists():
        run.write_json(path, data)
    return digest(data)


def anonymous(tokenizer, rows):
    """Uniform counting and truncation. No task-specific dispatch or reserved answer length."""
    raw = [prompt_ids(tokenizer, r["prompt"], 1 << 30) for r in rows]
    from looplora.training import keep_context
    prompts = [keep_context(ids, 1856) for ids in raw]
    order = sorted(range(len(prompts)), key=lambda i: digest(prompts[i]))
    return [prompts[i] for i in order], order, [len(ids)>1856 for ids in raw]


def rescore(rows, task, preds, mark):
    if (len(rows) != len(preds) or any(x["id"] != p["id"] or p["finish_reason"] not in ("length", "stop")
            or not isinstance(p["prediction"], str) for x, p in zip(rows, preds, strict=True))):
        raise ValueError("Missing, reordered, or aborted predictions.")
    expected = run.measured_score(task, rows, [p["prediction"] for p in preds])
    for key, value in expected.items():
        if (not math.isclose(value, mark[key], abs_tol=1e-10, rel_tol=0)
                if key == "score" else value != mark[key]):
            raise ValueError(f"Recomputed {task} score disagrees at {key}.")


def verify_predictions(path, cfg, scores):
    for task, score in scores.items():
        p = path / f"{task}.json"
        if run.dataset_hash(p) != score["predictions_sha256"]:
            raise ValueError(f"Changed predictions {p}.")
        data = run.evaluation_records(cfg, Path(cfg.manifest), task, cfg.train_depth)
        rescore(data, task, read(p), score)


def audit_identity(cfg, bench, arm, release):
    directory = Path(cfg.run_dir)
    seal = signature(cfg, bench, arm)
    n = len(order(cfg, bench))
    marker = read(directory / f"stage-{n}.json")
    if (marker["signature"] != seal or read(directory / "training.json")["signature"] != seal
            or marker["stage"] != n or run.dataset_hash(panel.PANEL / f"{bench}.json") != panel.FROZEN[bench]):
        raise ValueError("Wrong final training receipt or development partition.")
    return dict(stage=n, seal=seal, release=release, checkpoint=marker["sha256"],
                partition=panel.FROZEN[bench], inference=evaluation_sources())


def verify_audit_rows(record, rows, predictions):
    count = sum(len(v) for v in rows.values())
    if (record["count"] != count or len(predictions) != count or set(record["scores"]) != set(rows)
            or any(type(p["generated"]) is not int or not 0 < p["generated"] <= 192
                   or (p["finish_reason"] == "length" and p["generated"] != 192)
                   or type(p["prompt_truncated"]) is not bool
                   for p in predictions)
            or record["at_cap"] != sum(p["finish_reason"] == "length" for p in predictions)
            or record["prompt_clipped"] != sum(p["prompt_truncated"] for p in predictions)):
        raise ValueError("Invalid anonymous evaluation population or generation counters.")
    start = 0
    for task, items in rows.items():
        rescore(items, task, predictions[start:start+len(items)], record["scores"][task])
        start += len(items)
    average = 100*fmean(s["score"] for s in record["scores"].values())
    if not math.isclose(record["average"], average, abs_tol=1e-9, rel_tol=0):
        raise ValueError("Invalid anonymous evaluation average.")


def verify_inputs(record, predictions, expected, width):
    calls = record["calls"]
    if ([p["prefix_sha256"] for p in predictions] != expected or len(expected) != len(set(expected))
            or record["input_order"] != digest(sorted(expected))
            or (width and (calls.get("tokens",0) < len(predictions) or calls.get("forwards",0) <= 0
                           or calls.get("projections") != width)) or (not width and calls)):
        raise ValueError("Wrong prompt order, token identity or projection calls.")


def verify_audit(cfg, bench, arm, release):
    path = Path(cfg.run_dir)
    record = read(path / "audit.json")
    if (record["binding"] != audit_identity(cfg, bench, arm, release)
            or record["sha256"] != run.dataset_hash(path / "audit-predictions.json")):
        raise ValueError("Wrong or incomplete blind audit.")
    rows = {task: panel.rows(cfg, bench, task, part="audit") for task in order(cfg, bench)}
    predictions = read(path / "audit-predictions.json")
    verify_audit_rows(record, rows, predictions)
    samples = read(panel.PANEL/f"{bench}-{cfg.model}.json")["samples"]
    keys = [samples[t][str(r["id"])][1] for t, items in rows.items() for r in items]
    width = 0 if treatment(arm).kind == "single" else (48 if cfg.model=="ouro" else 24)
    verify_inputs(record,predictions,keys,width)


@torch.inference_mode()
def audit(model, bench, arm, release):
    cfg = recipe(model, bench, arm)
    check_data(cfg, bench, ["dev"])
    path, t = Path(cfg.run_dir), treatment(arm)
    binding = audit_identity(cfg, bench, arm, release)
    if (path / "audit.json").exists():
        verify_audit(cfg, bench, arm, release)
        return
    start = time.monotonic()
    state, marker = checkpoint(path, binding["stage"], binding["seal"])
    tasks = order(cfg, bench)
    engine = engine_for(cfg, len(tasks))
    runner, worker = attach(engine, cfg, t.kind, RANK)
    restore(engine, runner, worker, cfg, state, marker, t.host)
    rows = {task: panel.rows(cfg, bench, task, part="audit") for task in tasks}
    flat = [r for task in tasks for r in rows[task]]
    ids, permutation, clipped = anonymous(engine.tokenizer, flat)
    prefixes = [digest(p) for p in ids]
    results = engine._completions(ids, 192)
    calls = worker.check()
    values = [None] * len(flat)
    for i, result, key in zip(permutation, results, prefixes, strict=True):
        text = engine.tokenizer.decode(list(result.token_ids), skip_special_tokens=True,
                                       clean_up_tokenization_spaces=False)
        values[i] = {"id": flat[i]["id"], "prediction": text, "finish_reason": result.finish_reason,
                     "prefix_sha256":key, "prompt_truncated": clipped[i], "generated": len(result.token_ids)}
    scores, offset = {}, 0
    for name, items in rows.items():
        batch = values[offset:offset+len(items)]
        offset += len(items)
        scores[name] = run.measured_score(name, items, [r["prediction"] for r in batch])
        rescore(items, name, batch, scores[name])
    predictions = path / "audit-predictions.json"
    run.write_json(predictions, values)
    receipt = dict(binding=binding, calls=calls, scores=scores, count=len(flat), input_order=digest(prefixes),
                   average=100*fmean(x["score"] for x in scores.values()), prompt_clipped=sum(clipped),
                   at_cap=sum(x["finish_reason"] == "length" for x in values),
                   seconds=time.monotonic()-start, sha256=run.dataset_hash(predictions))
    run.write_json(path / "audit.json", receipt)
    verify_audit(cfg,bench,arm,release)
    run.event("anonymous_audit", count=len(flat), seconds=receipt["seconds"])
