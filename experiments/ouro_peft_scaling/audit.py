"""Reconstruct training, rejudge predictions, and match independent decoding using only CPU."""

from argparse import ArgumentParser
from collections import Counter
import gzip
import json
import math
from pathlib import Path

from experiments.ouro_crg_full_sft.common import WEIGHT_SHA, digest, read, sha
from experiments.ouro_e1_order.audit import code_check, rescore
from experiments.ouro_peft_order.audit import check_calibration, valid_hash
from looplora.crg_scoring import score_crg_example
from .budget import compute, counts, load_lengths
from .evaluate import decoder
from .prefix import check_initial, is_initial, manifest_for
from .protocol import (
    ARMS, BOUNDARY, CL, CONFIG, EPOCH, GRID, HERE, MIX, N, TASKS, calibration, identity, inputs, jobs,
    marks, method, plan, require, run, signature,
)

ACTIVE = 48 * 2 * 2048 * CONFIG["rank"]


def check_manifest(arm, manifest, ref):
    env = manifest["environment"]
    code_check(env, ref)
    expected = identity(env, original=is_initial(manifest))
    sig = signature(arm, expected)
    require((manifest["arm"], manifest["version"], manifest["signature"], manifest["method"],
             manifest["deterministic"], manifest["trainable"]) ==
            (arm, expected, sig, method(arm), True, ACTIVE), "Invalid training identity")
    return sig


def check_continuity(root, ref, physical, partial):
    anchor = check_initial(root)
    path = root/"continuity.json"
    if not path.exists() and partial:
        return anchor
    data = read(path)
    code_check(data["environment"], ref)
    first = read(root/"train"/MIX/f"{BOUNDARY-500:04}.json")
    last = read(root/"train"/MIX/f"{BOUNDARY:04}.json")
    rows = [{k: u[k] for k in ("step", "batch", "ce", "grad_norm", "penalty")}
            for u in last["updates"]]
    require(data["anchor"] == anchor and data["source_resume"] == first["resume"]
            and data["code"] == sha(HERE/"continuity.py")
            and data["first"] == BOUNDARY-499 and data["last"] == BOUNDARY
            and len(rows) == 500 and data["metrics"] == digest(rows)
            and data["branches"] == last["branches"] and valid_hash(data["optimizer"])
            and len(data["rng"]) == 2 and all(map(valid_hash, data["rng"])),
            "Mixed continuation replay mismatch")
    if not partial:
        require(physical[MIX]["continuity"] == {k: data[k] for k in ("optimizer", "rng")},
                "Mixed moments or RNG differ from the 8,000-step checkpoint")
    return dict(anchor, verified_updates=len(rows), optimizer=data["optimizer"])


def train_records(root, arm, ref, lengths, physical, partial):
    folder = root/"train"/arm
    manifest = read(folder/"manifest.json")
    sig = check_manifest(arm, manifest, ref)
    suffix = None
    if arm == MIX and is_initial(manifest) and (not partial or (folder/"continuation.json").exists()):
        extended = read(folder/"continuation.json")
        require(not is_initial(extended) and extended["prefix_signature"] == sig and
                extended["prefix"] == check_initial(root), "Unbound Mixed extension")
        suffix = check_manifest(arm, extended, ref)
    parent, previous, updates, models = WEIGHT_SHA, [], [], {}
    totals = Counter()
    factors, recovered = [], []
    ours = arm != MIX
    for i, g in enumerate(marks(arm), 1):
        path = folder/f"{g:04}.json"
        if partial and not path.exists():
            break
        r = read(path)
        stage = i if ours else 1
        local = marks(arm)[0] if ours else g
        require((r["signature"], r["step"], r["arm"], r["parent"], r["optimizer_step"]) ==
                (suffix if suffix and g > BOUNDARY else sig, g, arm, parent, local),
                f"Checkpoint mismatch {path}")
        require(r["peak_bytes"] > 0 and r["seconds"] > 0 and valid_hash(r["resume"])
                and valid_hash(r["sha256"]) and r["sha256"] != parent, "Invalid checkpoint metadata")
        branches = r["branches"]
        require(len(branches) == len(set(branches)) == stage and all(map(valid_hash, branches))
                and (not ours or branches[:-1] == previous), "Historical factors changed")
        if ours or i == 1:
            require(valid_hash(r["initialization"]) and r["initialization"] != branches[-1],
                    "No adapter change")
        else:
            require(r["initialization"] is None, "Unexpected LoRA reinitialization")
        if ours:
            task, stat = TASKS[i-1], r["calibration"]
            rows = calibration(arm, task)
            require(stat["task"] == task and stat["indices"] == list(rows), "Wrong calibration")
            check_calibration(stat, sum(lengths[task][j][1] for j in rows))
            if "numerics" in stat:
                solver = stat["numerics"]
                require(solver["code"] == sha(HERE/"stable.py") and solver["calls"] == len(rows)//4+1,
                        "Unexpected decomposition path")
                for entry in solver["retries"]:
                    require(valid_hash(entry["sha256"]) and valid_hash(entry["input_sha256"]) and
                            1 <= entry["call"] <= solver["calls"] and 0 <= entry["index"] < 48 and
                            entry["rank"] == 24 and entry["shape"][-1] == 2048 and
                            0 <= entry["retained"] <= entry["trace"]*1.000001 and
                            math.isclose(entry["retained"], entry["optimal_trace"], rel_tol=1e-8),
                            "Invalid SVD recovery evidence")
                    recovered.append(entry["sha256"])
                    totals.update(svd_recoveries=1)
            totals.update(calibrations=1, calibration_rows=len(rows), calibration_tokens=stat["tokens"])
        else:
            require(r["calibration"] is None, "Unexpected calibration in Mixed")
        for step, u in zip(range(len(updates)+1, g+1), r["updates"], strict=True):
            batch = plan(arm)[step-1]
            budget = counts(batch, lengths)
            require(u["batch"] == digest(batch) and u["step"] == step and
                    all(u[k] == v for k, v in budget.items()), f"Changed batch {arm} {step}")
            require(all(math.isfinite(u[k]) and u[k] >= 0 for k in ("ce", "grad_norm", "penalty"))
                    and (stage > 1 or u["penalty"] == 0), "Invalid training diagnostics")
            totals.update(budget)
            totals.update(steps=1, nonzero_penalties=int(u["penalty"] > 0))
            updates.append(u)
        require(len(updates) == g and totals["examples"] == r["examples"], "Exposure mismatch")
        parent, previous = r["sha256"], branches
        models[g] = r
        factors.append(dict(step=g, sha256=parent, resume=r["resume"], parameters=stage*ACTIVE))
    if not partial:
        require(len(updates) == len(plan(arm)) and totals["calibrations"] == (N if ours else 0),
                f"Incomplete training {arm}")
        require([item["sha256"] for item in physical["svd"]] == recovered and
                all(0 <= item["relative_squared_error_gap"] < 1e-8 for item in physical["svd"]),
                "Numerical reconstruction check")
        require(physical["files"] == factors and len(physical["memory_sha256"]) == (N if ours else 0)
                and all(map(valid_hash, physical["memory_sha256"])), "Mismatch with checkpoint audit")
    summary = dict(totals, signature=sig, checkpoints=len(models))
    if suffix:
        summary["continuation_signature"] = suffix
    return summary, updates, models


def read_score(root, arm, budget, g, task, key, rows, ref, version, kind):
    folder = root/kind/arm/f"{g:04}"
    info = read(folder/f"{task}.json")
    code_check(info["environment"], ref)
    expected = dict(arm=arm, examples=budget, step=g, task=task, kind=kind, checkpoint=key,
                    decoder=version)
    require(info["source"] == expected and info["seconds"] > 0 and info["peak_bytes"] > 0,
            "Unmatched evaluator or checkpoint")
    if kind == "dev":
        path = folder/f"{task}.jsonl.gz"
        stats = rescore(task, rows, path)
        with gzip.open(path, "rt", encoding="utf-8") as f:
            outputs = [json.loads(line) for line in f]
    else:
        path = folder/f"{task}.json.gz"
        outputs = json.loads(gzip.decompress(path.read_bytes()))
        require(len(outputs) == len(rows) == 256 and all(isinstance(t, str) for t in outputs),
                "Invalid replay outputs")
        stats = dict(count=len(outputs), texts=digest(outputs), sha256=sha(path),
                     ids_sha256=digest([r["id"] for r in rows]))
    require(info["metrics"] == stats, f"Scoring mismatch {path}")
    return stats, outputs


def scoring(root, ref, models, partial):
    train, dev = inputs("train"), inputs("dev")
    for field in ("prompt", "id"):
        a, b = ({r[field] for rows in split.values() for r in rows} for split in (train, dev))
        require(len(a) == N*EPOCH and len(b) == N*256 and a.isdisjoint(b),
                f"Duplicate or overlapping {field} across train and dev")
    for t, data in dev.items():
        require(len(data) == 256 and all(score_crg_example(t, r["target"], r) == (True, True)
                for r in data), f"Invalid reference answer {t}")
    scores, answers, verified = {}, {}, Counter()
    decoders = {}
    for arm, b, g in jobs():
        if partial and (arm not in models or g not in models[arm]):
            continue
        rec = models[arm][g]
        original = is_initial(manifest_for(root, arm, g))
        if original not in decoders:
            decoders[original] = decoder(ref, original)
        version = decoders[original]
        require(rec["examples"] == b and len(rec["branches"]) == (1 if arm == MIX else N),
                "Not the final point for the stated budget")
        for task, rows in dev.items():
            key = arm, b, task
            for kind in ("dev", "replay"):
                if partial and not (root/kind/arm/f"{g:04}/{task}.json").exists():
                    continue
                stats, out = read_score(root, arm, b, g, task, rec["sha256"], rows, ref, version, kind)
                if kind == "dev":
                    scores[key], answers[key] = stats, out
                    verified.update(cells=1, judged=len(out), length_stops=stats["length_stops"],
                                    generated_tokens=stats["generated_tokens"])
                elif key in answers:
                    require([r["prediction"] for r in answers[key]] == out, f"Text mismatch {key}")
                    verified.update(replay_cells=1, matched_texts=len(out))
    if not partial:
        require(len(scores) == verified["cells"] == verified["replay_cells"] == 2*N*len(GRID) and
                verified["judged"] == verified["matched_texts"] == 2*N*len(GRID)*256, "Missing evaluations")
    return dict(verified, decoders={("initial" if k else "current"): v for k, v in decoders.items()}), scores, answers


def audit(root, partial=False):
    base = read(root/"train"/MIX/"manifest.json")
    ref = base["environment"]
    lengths = load_lengths(root)
    physical = {} if partial else read(root/"weights.json")
    continuity = check_continuity(root, ref, physical, partial) if is_initial(base) else None
    volumes, shares = compute(lengths)
    train, rows, models = {}, {}, {}
    for arm in ARMS:
        if partial and not (root/"train"/arm/"manifest.json").exists():
            continue
        train[arm], rows[arm], models[arm] = train_records(root, arm, ref, lengths, physical.get(arm), partial)
    for vol in volumes:
        arm, g = vol["arm"], vol["updates"]
        if partial and (arm not in rows or len(rows[arm]) < g):
            continue
        items = rows[arm][:g]
        require(sum(u["tokens"] for u in items) == vol["target_tokens"]
                and sum(u["unpadded"]-u["tokens"] for u in items) == vol["prompt_tokens"]
                and sum(u["padded"] for u in items) == vol["padded_tokens"]
                and sum(u["examples"] for u in items) == vol["examples"], "Budget check failed")
    # The first task in CL runs shares a training prefix before any history is learned.
    common = {}
    longest = CL[GRID[-1]]
    for arm in CL.values():
        if arm in rows and longest in rows and arm != longest:
            n = min(marks(arm)[0], len(rows[arm]), len(rows[longest]))
            a, b = rows[arm][:n], rows[longest][:n]
            common[arm] = dict(steps=n, identical_diagnostics=a == b)
    for stage in range(N):
        inits = {r["initialization"] for a, rs in models.items() for i, r in enumerate(rs.values())
                 if i == stage and (a != MIX or i == 0)}
        require(len(inits) <= 1, "Different initialization across budgets")
    evaluation, scores, answers = scoring(root, ref, models, partial)
    total = {k: sum(r.get(k, 0) for r in train.values()) for k in
             ("steps", "examples", "checkpoints", "calibrations", "calibration_rows")}
    if not partial:
        require(total == dict(steps=95930, examples=1535000, checkpoints=167, calibrations=100,
                              calibration_rows=12520), "Unexpected training totals")
    result = dict(total=total, train=train, first_task_comparisons=common, dev=evaluation,
                  continuity=continuity)
    return result, volumes, shares, scores, answers


if __name__ == "__main__":
    cli = ArgumentParser()
    cli.add_argument("--partial", action="store_true")
    cli.add_argument("--root", type=Path)
    args = cli.parse_args()
    result, _, _, scores, _ = audit(args.root or run(), args.partial)
    print(result["total"], result["dev"])
    for a, b, _ in jobs():
        tasks = [scores[a, b, t]["correct"] for t in TASKS if (a, b, t) in scores]
        if tasks:
            print(a, b, tasks, f"{sum(tasks)/25.6:.3f}%" if len(tasks) == N else "in progress")
