"""Verify an E1 run from its receipts and raw predictions, without a GPU.

--partial checks completed prefixes for monitoring. A release always checks
the entire expected file set, including per-example rescoring from CRG dev.
"""

from argparse import ArgumentParser
from collections import Counter
import gzip
import json
import math
import os
from pathlib import Path
import re
from zipfile import ZipFile, ZipInfo, ZIP_DEFLATED, ZIP_STORED

from experiments.ouro_crg_full_sft import common
from experiments.ouro_crg_full_sft.common import (
    ACTIVE, GATES, MANIFEST_SHA, PARAMS, SNAPSHOT_SHA, WEIGHT_SHA,
    atomic, digest, read, sha, snapshot, training_identity, verify_model, write,
)
from looplora.crg_scoring import score_crg_example

from .protocol import (
    ARMS, BATCH, CAPS, CONFIG, END, HERE, identity, inputs, jobs, load_plan, require,
)


def code_check(env, reference):
    # The training cache identity excludes decode.py. Check it explicitly,
    # even for jobs that the workers skipped because done.json existed.
    require(training_identity(env) == training_identity(reference), "Runtime mismatch")
    require(env["cuda"] == reference["cuda"] and env["gpu"] == reference["gpu"], "Hardware")
    require(env["inputs"] == dict(archive=MANIFEST_SHA, weights=WEIGHT_SHA,
                                  model_code=SNAPSHOT_SHA), "Base inputs")
    for f in ("common.py", "model.py", "train.py", "decode.py"):
        require(env["code"][f] == sha(common.HERE/f), f"Source changed: {f}")
    for f in ("backends.py", "training.py", "run.py", "crg_scoring.py", "fast_cache.py"):
        require(env["shared"][f] == sha(HERE.parents[1]/"looplora"/f), f"Source changed: {f}")


def check_update(u, g, batch):
    keys = ("step", "task", "local", "batch_sha256", "tokens", "padded")
    require(tuple(u[k] for k in keys) ==
            (g, batch.task, batch.local, batch.identity, batch.tokens, batch.padded),
            f"Batch mismatch at step {g}")
    require(all(math.isfinite(u[k]) and u[k] >= 0 for k in ("loss", "grad_norm", "seconds")),
            f"Training diagnostic at step {g}")
    if (g-1) % 300 == 0:
        require(u["gradient_parameters"] == ACTIVE and u["gradient_tensors"] == 267
                and u["nonzero_gradients"] == 267 and u["inactive"] == sorted(GATES)
                and 0 < u["global_grad_after_clip"] <= CONFIG["clip"] + 1e-5,
                f"Unexpected gradient audit at {g}")


def check_train(root, arm, plan, points, reference, files, partial):
    folder = root/"train"/arm
    files.add(folder/"config.json")
    cfg = read(folder/"config.json")
    env = cfg["environment"]
    code_check(env, reference)
    version = identity(env, ("protocol.py", "recovery.py", "train.py"))
    require((cfg["arm"], cfg["config"], cfg["version"]) == (arm, CONFIG, version),
            f"Wrong configuration for {arm}")
    cursor, parent = 0, WEIGHT_SHA
    models, totals = {}, Counter()
    for g, tasks in points.items():
        if g == 0:
            continue
        receipt = folder/f"{g:04}.json"
        if partial and not receipt.exists():
            break
        files.add(receipt)
        rec = read(receipt)
        require((rec["arm"], rec["step"], rec["optimizer_step"], rec["tasks"],
                 rec["version"], rec["parent_sha256"]) ==
                (arm, g, g, list(tasks), version, parent), f"Training chain: {arm} {g}")
        require(math.isfinite(rec["weight_norm"]) and rec["weight_norm"] > 0
                and rec["peak_bytes"] > 0, f"Checkpoint diagnostics: {arm} {g}")
        for pos, u in zip(range(cursor+1, g+1), rec["updates"], strict=True):
            check_update(u, pos, plan[pos-1])
            totals.update(steps=1, examples=BATCH, target_tokens=u["tokens"],
                          padded_tokens=u["padded"], gradient_checks=int("gradient_tensors" in u))
        cursor, parent = g, rec["model_sha256"]
        require(re.fullmatch("[0-9a-f]{64}", parent)
                and parent != WEIGHT_SHA and parent not in models.values(),
                f"Invalid or repeated checkpoint digest at {arm} {g}")
        models[(arm, g)] = parent
    if not partial:
        require(dict(totals) == dict(steps=3000, examples=48000, target_tokens=865647,
                                    padded_tokens=7337792, gradient_checks=10), "Run budget")
    return models, dict(totals, checkpoints=len(models), training_version=version)


def rescore(name, records, output):
    """Compute all published metrics directly from text and pinned dev rows."""
    cap = CAPS[name]
    with gzip.open(output, "rt", encoding="utf-8") as f:
        preds = [json.loads(line) for line in f]
    require(len(preds) == len(records) == 256, f"Bad row count: {output}")
    correct = valid = stops = tokens = 0
    for row, pred in zip(records, preds, strict=True):
        require(pred["id"] == row["id"] and isinstance(pred["prediction"], str),
                f"Wrong ID or text at {output}: {row['id']}")
        v, c = score_crg_example(name, pred["prediction"], row)
        require(pred["format_valid"] is v and pred["correct"] is c,
                f"Scoring mismatch: {output} {row['id']}")
        n, reason = pred["generated_tokens"], pred["finish_reason"]
        require(type(n) is int and 0 < n <= cap and
                (reason == "stop" or (reason == "length" and n == cap)),
                f"Generation metadata: {output} {row['id']}")
        correct += c
        valid += v
        stops += reason == "length"
        tokens += n
    return dict(score=correct/len(records), correct=correct, format_valid=valid,
                ids_sha256=digest([r["id"] for r in records]), count=len(records), cap=cap,
                generated_tokens=tokens, length_stops=stops, sha256=sha(output))


def check_dev(root, points, models, reference, files, partial):
    dev = inputs("dev")
    # Positive control for tasks with zero correct model predictions.
    references = {name: sum(score_crg_example(name, row["target"], row) == (True, True)
                            for row in rows) for name, rows in dev.items()}
    require(all(n == 256 for n in references.values()), "CRG rejected a reference answer")
    version = identity(reference, ("protocol.py", "evaluate.py"))
    scored, done_count = {}, 0
    devices, shared = Counter(), {}
    for arm, g, names in jobs(points):
        folder = root/"dev"/arm/f"{g:04}"
        path = folder/"done.json"
        if partial and not path.exists():
            continue
        files.add(path)
        done = read(path)
        code_check(done["environment"], reference)
        source = dict(arm=arm, step=g, checkpoint_sha256=models[arm, g], evaluator=version)
        require(done["source"] == source and set(done["scores"]) == set(names),
                f"Snapshot to score mapping at {arm} {g}")
        done_count += 1
        assignments = {}
        for name in names:
            record, output = folder/f"{name}.json", folder/f"{name}.jsonl.gz"
            files.update((record, output))
            task = read(record)
            require(task["source"] == source and task["task"] == name, f"Source: {record}")
            require(task["gpu"] and math.isfinite(task["elapsed"]) and task["elapsed"] > 0,
                    f"Invalid evaluation receipt: {record}")
            assignments[name] = task["gpu"]
            devices[task["gpu"]] += 1
            metrics = rescore(name, dev[name], output)
            require(metrics == task["metrics"] == done["scores"][name],
                    f"Recomputed scores/bytes differ at {record}")
            scored[arm, g, name] = metrics
        if set(assignments.values()) != {done["environment"]["gpu_uuid"]}:
            shared[f"{arm}/{g:04}"] = assignments
    n = sum(m["count"] for m in scored.values())
    if not partial:
        require((done_count, len(scored), n) == (70, 259, 66304), "Missing observations")
    return scored, dict(snapshots=done_count, cells=len(scored), rescored=n,
                        accepted_dev_references=references,
                        cells_by_gpu=dict(devices), multi_worker_snapshots=shared,
                        evaluator_version=version, decode_sha256=sha(common.HERE/"decode.py"))


def check_weights(arm, expected):
    import torch
    from safetensors import safe_open
    path = Path(os.environ["E1_STORE"])/"final"/f"{arm}.safetensors"
    require(sha(path) == expected, f"Final hash: {arm}")
    total, updated = 0, []
    with safe_open(snapshot()/"model.safetensors", "pt") as base, safe_open(path, "pt") as final:
        require(base.keys() == final.keys() and len(final.keys()) == 269, f"Model keys: {arm}")
        for key in base.keys():
            v, original = final.get_tensor(key), base.get_tensor(key)
            require(v.shape == original.shape and v.dtype == original.dtype == torch.bfloat16
                    and torch.isfinite(v).all().item(), f"Bad tensor: {arm} {key}")
            total += v.numel()
            if not torch.equal(v.view(torch.int16), original.view(torch.int16)):
                updated.append(key)
    require(total == PARAMS and updated and set(updated).isdisjoint(GATES),
            f"Wrong size, unchanged model or changed gate: {arm}")
    return dict(sha256=expected, bytes=path.stat().st_size, dtype="bfloat16",
                parameters=total, active=ACTIVE, changed_tensors=len(updated),
                gate_bitwise_unchanged=True, all_finite=True)


def check_weight_metadata(audit):
    """Validate recorded tensor checks even when the models are not available."""
    require(audit["weights_checked"] is ("weights" in audit), "Missing or extra tensor audit")
    if not audit["weights_checked"]:
        return
    require(set(audit["weights"]) == set(ARMS), "Incomplete model audit")
    for arm, info in audit["weights"].items():
        require(info["sha256"] == audit["final_sha256"][arm] != WEIGHT_SHA
                and type(info["bytes"]) is int and info["bytes"] > PARAMS*2
                and info["dtype"] == "bfloat16" and info["parameters"] == PARAMS
                and info["active"] == ACTIVE and type(info["changed_tensors"]) is int
                and 1 <= info["changed_tensors"] <= 267
                and info["gate_bitwise_unchanged"] is True and info["all_finite"] is True,
                f"Invalid tensor audit for {arm}")


def archive(root, files, dest):
    # Deterministic, strictly allowlisted. Exclude transient states, locks and model weights.
    with atomic(dest) as tmp, ZipFile(tmp, "w") as z:
        for p in sorted(files):
            item = ZipInfo(p.relative_to(root).as_posix())
            item.external_attr = 0o100644 << 16
            z.writestr(item, p.read_bytes(), ZIP_STORED if p.suffix == ".gz" else ZIP_DEFLATED)
    return dict(files=len(files), sha256=sha(dest), bytes=dest.stat().st_size)


def verify(root, *, partial=False, weights=False, pack=None):
    require(not partial or not (weights or pack), "Cannot release incomplete results")
    schedules, points = load_plan()
    train = inputs("train")
    reference = read(root/"train/seq/config.json")["environment"]
    models, files = {("base", 0): WEIGHT_SHA}, set()
    audit = dict(complete=not partial, weights_checked=weights, config=CONFIG, train={},
                 train_rows=sum(map(len, train.values())))
    for arm in ARMS:
        hashes, audit["train"][arm] = check_train(
            root, arm, schedules[arm], points[arm], reference, files, partial)
        models.update(hashes)
    scores, audit["dev"] = check_dev(root, points, models, reference, files, partial)
    if not partial:
        found = {p for d in ("train", "dev") for p in (root/d).rglob("*")
                 if p.is_file() and p.name != ".lock"}
        require(found == files, f"Unexpected file list: {found ^ files}")
        require(audit["train"]["seq"]["training_version"] ==
                audit["train"]["mix"]["training_version"], "Different training engines")
        audit["final_sha256"] = {a: models[a, END] for a in ARMS}
        audit["distinct_model_hashes"] = len(set(models.values()))
    if weights:
        verify_model()
        audit["weights"] = {a: check_weights(a, models[a, END]) for a in ARMS}
    check_weight_metadata(audit)
    if pack:
        audit["archive"] = archive(root, files, pack)
    return scores, audit


if __name__ == "__main__":
    cli = ArgumentParser()
    cli.add_argument("--partial", action="store_true", help="Check completed receipts only")
    cli.add_argument("--weights", action="store_true", help="Check both BF16 models against the base")
    cli.add_argument("--pack", type=Path, help="Write a deterministic ZIP of the audited run")
    cli.add_argument("--out", type=Path, help="Store audit JSON")
    args = cli.parse_args()
    _, result = verify(Path(os.environ["E1_RUN"]), partial=args.partial,
                       weights=args.weights, pack=args.pack)
    if args.out:
        write(args.out, result)
    print(json.dumps({k: v for k, v in result.items() if k != "config"}, indent=2))
