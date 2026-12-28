"""Offline CE4 changes from fixed-budget proposals at static InfLoRA checkpoints."""
import argparse
from contextlib import contextmanager
import hashlib
import math
import os
from pathlib import Path
from random import Random

import torch
from torch.nn import functional as F

from experiments.long_training_retention.catalog import digest, sha
from experiments.loop_correction.prefix import SOURCE, load_backend
from looplora.depth_reuse import solve
from looplora.inflora import energy_threshold
from looplora.training import _autocast, microbatches, pack_examples, readout_losses
from .calibration import gradients, moments

MODES = ("ours", "tied", "pooled")
FRACTIONS = (1.e-5, 1.e-4)


def panel_ids(sizes, calibration):
    """A fixed train-only panel per task, disjoint from that task's calibration."""
    panel = []
    for k, (size, cal) in enumerate(zip(sizes, calibration, strict=True), 1):
        excluded = set(cal)
        if len(excluded) != len(cal) or not excluded.issubset(range(size)):
            raise ValueError("Invalid calibration IDs")
        pool = [i for i in range(size) if i not in excluded]
        if not pool:
            raise ValueError("No training rows left after calibration")
        ids = Random(101000 + k).sample(pool, min(64, len(pool)))
        panel.append(ids if k == len(sizes) else ids[:16])
    return panel


def advance(e, weights, history, rows, closed=None):
    """Rebuild the training-only statistics at the next committed boundary."""
    memory = {name: layer.subspace for name, layer in e.layers.items()}
    e.bank.restore(weights)
    # Inference snapshots clear DualGPM. Continue from the previously replayed span.
    for name, layer in e.layers.items():
        layer.subspace = memory.pop(name)
    e.stage += 1
    cov, count = e._collect(rows)
    threshold = energy_threshold(e.stage, len(e.tasks))
    e.bank.update_inflora_memory(cov, threshold)
    error = None
    if closed:
        from experiments.inflora_scaling.engine import space_stats
        error = max(abs(space_stats(cov[name], layer.subspace, threshold)["residual_energy"] -
                        closed["projections"][name]["residual_energy"]) for name, layer in e.layers.items())
        if error > 1.e-7 or closed["threshold"] != threshold:
            raise ValueError("Replayed DualGPM coverage differs")
    del cov
    e._host_memory()
    current = moments(e, rows)
    if e.stage > 1:
        for name, value in current.items():
            value.lerp_(history[name], (e.stage-1)/e.stage)
    history.update(current)
    return count, error


@contextmanager
def perturb(e, updates):
    """Apply an uncommitted low-rank branch to the corresponding loop only."""
    if updates.keys() != e.layers.keys():
        raise ValueError("Incomplete proposal")

    def patch(a, b):
        def hook(_module, args, output):
            d = e.bank.current_step()
            if not 1 <= d <= e.depth:
                raise ValueError("Invalid physical depth")
            return output + F.linear(F.linear(args[0], a[d-1]), b)
        return hook

    handles = []
    try:
        for name, (a, b) in updates.items():
            layer = e.layers[name]
            weight = layer.base.weight
            if b.shape[1]:
                handles.append(layer.register_forward_hook(patch(a.to(weight), b.to(weight))))
        yield
    finally:
        for handle in handles:
            handle.remove()


@torch.no_grad()
def score(e, panel):
    """Terminal teacher-forced CE per target token, including EOS."""
    model = e.backend.model
    if model.training or any(p.requires_grad for p in model.parameters()) or e.depth != 4:
        raise ValueError("Forecast requires a frozen four-pass evaluator")
    device = next(model.parameters()).device
    per_task = []
    for task, rows in zip(e.tasks, panel):
        tokens = sum(len(row.target_ids) for row in rows)
        total = 0.
        for part in microbatches(rows, e.cfg["micro_rows"], e.cfg["microbatch_tokens"]):
            batch = pack_examples(part, e.backend.tokenizer.pad_token_id, device)
            with _autocast(e.bank, device):
                loss, _ = readout_losses(e.backend, batch, e.depth, 0.)
            total += float(loss)
        if not tokens or not math.isfinite(total):
            raise ValueError("Missing targets or nonfinite forecast CE")
        per_task.append(dict(task=task, rows=len(rows), tokens=tokens, ce=total/tokens))
    old, new = per_task[:-1], per_task[-1]
    count = sum(x["tokens"] for x in old)
    return dict(old_ce=sum(x["tokens"]*x["ce"] for x in old)/count,
                new_ce=new["ce"], old_tokens=count, new_tokens=new["tokens"], per_task=per_task)


@torch.no_grad()
def proposals(e, history, gradient):
    """Scale every mode by the same committed response energy per projection."""
    factors = {mode: {} for mode in MODES}
    stats = {mode: {} for mode in MODES}
    for name, layer in e.layers.items():
        w = layer.base.weight if layer.merged_weight is None else layer.merged_weight
        cov, g = history[name].to(w.device), gradient[name].to(w.device)
        w = w.double()
        energy = float(((w @ cov.sum(0, dtype=w.dtype)) * w).sum())
        if not math.isfinite(energy) or energy < 0.:
            raise ValueError("Invalid historical projection energy")
        for mode in MODES:
            p = solve(g, cov, layer.subspace, mode)
            a, b = p.directions.double(), p.step.double()
            # Verify the true regularized cost after casting to the stored factors.
            gram = b.T @ b
            response = float((gram * (a @ cov.double() @ a.mT).sum(0)).sum())
            norm2 = float((gram * (a @ a.mT).sum(0)).sum())
            cost = response + p.metrics["ridge"] * norm2
            if not math.isclose(cost, float(p.gain > 0), abs_tol=1.e-5):
                raise ValueError("Incorrect proposal budget")
            cancellation = 1. - p.metrics["coherence"] if p.metrics["blocked_fraction"] else 0.
            stats[mode][name] = dict(p.metrics, energy=energy, gain=p.gain, cost=cost, norm2=norm2,
                                     cancellation=cancellation)
            factors[mode][name] = p.directions, p.step * math.sqrt(energy)
        tied, ours = (stats[m][name]["gain"] for m in ("tied", "ours"))
        if tied > ours + 1.e-8 * max(ours, 1.):
            raise ValueError("Tied gain exceeds depth-specific optimum")
    return factors, stats


def compare(e, history, gradient, panel):
    """All proposals are fixed before seeing the first held-out loss."""
    factors, stats = proposals(e, history, gradient)
    baseline = score(e, panel)
    results = []
    for mode in MODES:
        for fraction in FRACTIONS:
            updates = {key: (a, b * math.sqrt(fraction)) for key, (a, b) in factors[mode].items()}
            with perturb(e, updates):
                actual = score(e, panel)
            records = stats[mode].values()
            results.append(dict(
                mode=mode, fraction=fraction, **actual,
                budget=sum(r["energy"] * fraction for r in records),
                spent=sum(r["cost"] * r["energy"] * fraction for r in records),
                response=sum(r["response"] * r["energy"] * fraction for r in records),
                predicted_gain=sum(r["gain"] * math.sqrt(r["energy"] * fraction) for r in records),
                old_delta=actual["old_ce"] - baseline["old_ce"],
                new_delta=actual["new_ce"] - baseline["new_ce"],
            ))
    return dict(baseline=baseline, proposals=stats, results=results)


def replay_receipt(e, info, inputs):
    """Audit the reconstructed spans when reference memory statistics exist."""
    archived = info.get("closed")
    matches = None
    if archived:
        if inputs != archived["inputs"] or archived["projections"].keys() != e.layers.keys():
            raise ValueError("Inconsistent calibration replay")
        matches = 0
        for name, layer in e.layers.items():
            ref = archived["projections"][name]
            v, mode = layer.subspace.vectors, layer.subspace.mode
            available = v.size(1) if mode == "retain" else v.size(0) - v.size(1)
            if (ref["mode"], ref["available"]) != (mode, available):
                raise ValueError("Replayed DualGPM dimension or mode changed")
            key = hashlib.sha256(v.contiguous().numpy().tobytes()).hexdigest()
            matches += ref["memory"] == key
    return dict(stage=e.stage, weights=info["weights"], inputs=inputs,
                memory_matches=matches, projections=len(e.layers))


def trajectory(e, data, calibration, stages, checkpoint):
    """Yield task-k forecasts only after replaying every exit through k-1."""
    allowed = range(2, len(e.tasks)+1)
    stages = allowed if stages is None else stages
    if not stages or len(set(stages)) != len(stages) or not set(stages).issubset(allowed):
        raise ValueError("Invalid forecast stages")
    if e.stage != 0 or len(data) != len(calibration) or len(data) != len(e.tasks):
        raise ValueError("Invalid initial forecast state")
    history, replay = {}, []
    for k in range(2, max(stages)+1):
        info, weights = checkpoint(k-1)
        old_ids, new_ids = calibration[k-2:k]
        if (len(old_ids) != 128 or len(new_ids) != 128
                or info.get("calibration", digest(old_ids)) != digest(old_ids)):
            raise ValueError("Wrong calibration sample")
        inputs, error = advance(e, weights, history, [data[k-2][i] for i in old_ids], info.get("closed"))
        del weights
        replay.append(dict(replay_receipt(e, info, inputs), calibration=digest(old_ids),
                           max_residual_error=error))
        if k not in stages:
            continue
        ids = panel_ids(list(map(len, data[:k])), calibration[:k])
        rows = [data[k-1][i] for i in new_ids]
        gradient = gradients(e, rows)
        panel = [[task[i] for i in group] for task, group in zip(data[:k], ids, strict=True)]
        report = compare(e, history, gradient, panel)
        del gradient
        yield dict(stage=k, task=e.tasks[k-1], checkpoint=k-1, signature=info["signature"],
                   weights=info["weights"], calibration=digest(new_ids), calibration_rows=len(rows),
                   calibration_tokens=sum(len(row.target_ids) for row in rows), panel=ids,
                   replay=list(replay), **report)


def paths(tag, budget):
    base = Path(os.environ["DEPTH_REUSE_ROOT"]) / tag / str(budget)
    if tag == "ouro-crg" and budget == 256000:
        source = Path(os.getenv("LOOP_ADAM_ROOT", "/data0/ziyi/looplora/loop-adam-ouro-crg-101")) / "inflora-adam"
    else:
        source = base / "inflora"
    return source, base / "forecast"


def reader(folder, tag, budget, plan):
    from experiments.inflora_scaling import engine
    from experiments.loop_adam import evaluate as archived
    from experiments.ouro_crg_full_sft.common import log, read
    from .evaluate import course, stage

    expected, cuts = course(tag, "inflora", budget)
    cfg = read(folder / "manifest.json")
    if (cfg["source"] != SOURCE or cfg["deps"] != digest(engine.identity(tag))
            or cfg["schedule"] != plan.key or cfg["rank"] != 8 or cfg["lr"] != .0005):
        raise ValueError("Static InfLoRA training protocol changed")

    def checkpoint(k):
        info = (archived.stage(folder, plan, k) if folder.name == "inflora-adam"
                else stage(folder, expected, cuts, k))
        weights = torch.load(folder / f"stage-{k}.pt", weights_only=True, map_location="cpu")
        if (info["signature"] != digest(cfg) or info["calibration"] != digest(plan.cal[k-1])
                or info["factors"] != digest(engine.fingerprints(weights, False))):
            raise ValueError("Wrong InfLoRA factors or calibration")
        log("replay", stage=k, weights=info["weights"])
        return info, weights

    return checkpoint


def run(tag, stages=None, budget=256000):
    from experiments.inflora_scaling import engine, protocol
    from experiments.ouro_crg_full_sft.common import lock, log, write

    plan = protocol.plan(tag, budget)
    folder, out = paths(tag, budget)
    checkpoint = reader(folder, tag, budget, plan)
    repo = Path(__file__).resolve().parents[2]
    sources = {p: sha(repo / p) for p in ("experiments/depth_reuse/forecast.py",
               "experiments/depth_reuse/calibration.py", "experiments/depth_reuse/evaluate.py",
               "looplora/depth_reuse.py")}
    with lock(out / "forecast.lock"), load_backend(tag) as backend:
        e = engine.Learner(tag, backend, mixed=False)
        backend.model.eval()
        data = engine.train_data(tag, backend)
        for row in trajectory(e, data, plan.cal, stages, checkpoint):
            e.check_base()
            row.update(tag=tag, budget=budget, schedule=plan.key, arm=folder.name, sources=sources)
            write(out / f"stage-{row['stage']}.json", row)
            log("forecast", stage=row["stage"], task=row["task"], replay=row["replay"][-1],
                results=[{k: v for k, v in r.items() if k != "per_task"} for r in row["results"]])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tag", choices=("ouro-crg", "ouro-trace"))
    parser.add_argument("--stages", nargs="+", type=int)
    parser.add_argument("--budget", type=int, default=256000)
    run(**vars(parser.parse_args()))
