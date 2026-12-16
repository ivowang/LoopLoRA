"""Check the one-pass schedule against the actual updates and every generated answer."""

from argparse import ArgumentParser
from collections import Counter
import gzip
import json
import math
from pathlib import Path
import re

from experiments.ouro_crg_full_sft.common import (
    ACTIVE, GATES, WEIGHT_SHA, digest, read, sha,
)
from experiments.ouro_e1_order.audit import archive, code_check, rescore
from looplora.crg_scoring import score_crg_example
from .protocol import (
    ARMS, BATCH, BUDGET, CONFIG, DEPTH, END, STRIDE, TASKS,
    identity, inputs, jobs, load_plan, require, root,
)


def check_update(u, g, b):
    require((u["step"], u["task"], u["local"], u["batch_sha256"], u["tokens"], u["padded"])
            == (g, b.task, b.local, b.identity, b.tokens, b.padded), f"Batch changed at {g}")
    require(all(math.isfinite(u[k]) and u[k] >= 0 for k in ("loss", "grad_norm", "seconds")),
            f"Bad training diagnostics at {g}")
    expected = (g-1) % STRIDE == 0
    require(("gradient_tensors" in u) == expected, f"Gradient observation at {g}")
    if expected:
        require(u["gradient_parameters"] == ACTIVE and u["gradient_tensors"] == 267
                and u["nonzero_gradients"] == 267 and u["inactive"] == sorted(GATES)
                and 0 < u["global_grad_after_clip"] <= CONFIG["clip"] + 1e-5,
                f"Gradient coverage at {g}")


def check_train(base, arm, schedule, points, env, files, partial):
    folder = base/"train"/arm
    cfg = read(folder/"config.json")
    files.add(folder/"config.json")
    code_check(cfg["environment"], env)
    version = identity(env, "train")
    require((cfg["arm"], cfg["config"], cfg["version"]) == (arm, CONFIG, version), "Config")
    cursor, parent, models, totals = 0, WEIGHT_SHA, {}, Counter()
    for g, tasks in points.items():
        if not g:
            continue
        path = folder/f"{g:04}.json"
        if partial and not path.exists():
            break
        files.add(path)
        rec = read(path)
        require((rec["arm"], rec["step"], rec["optimizer_step"], rec["tasks"],
                 rec["version"], rec["parent_sha256"]) ==
                (arm, g, g, list(tasks), version, parent), f"Broken chain {arm}/{g}")
        require(math.isfinite(rec["weight_norm"]) and rec["weight_norm"] > 0
                and rec["peak_bytes"] > 0 and rec["gpu"] == cfg["environment"]["gpu_uuid"],
                f"Training diagnostics {arm}/{g}")
        for j, u in zip(range(cursor+1, g+1), rec["updates"], strict=True):
            check_update(u, j, schedule[j-1])
            totals.update(steps=1, examples=BATCH, target_tokens=u["tokens"],
                          padded_tokens=u["padded"], gradient_checks=int("gradient_tensors" in u))
        cursor, parent = g, rec["model_sha256"]
        require(re.fullmatch("[a-f0-9]{64}", parent) and parent != WEIGHT_SHA
                and parent not in models.values(), f"Unexpected weight digest {arm}/{g}")
        models[arm, g] = parent
    if not partial:
        require(dict(totals) == dict(BUDGET, gradient_checks=10), f"Budget {arm}")
    return models, dict(totals, checkpoints=len(models), version=version)


def answers(path):
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        return [json.loads(line) for line in stream]


def check_dev(base, points, models, env, files, partial):
    data = inputs("dev")
    positive = {t: sum(score_crg_example(t, row["target"], row) == (True, True)
                       for row in records) for t, records in data.items()}
    require(positive == dict.fromkeys(TASKS, 256), "Development reference rejected")
    scores, raw, devices = {}, {}, Counter()
    count = 0
    for arm, g, tasks in jobs(points):
        folder = base/"dev"/arm/f"{g:04}"
        path = folder/"done.json"
        if partial and not path.exists():
            continue
        files.add(path)
        done = read(path)
        code_check(done["environment"], env)  # Includes the native decoder source.
        source = dict(arm=arm, step=g, checkpoint_sha256=models[arm, g],
                      evaluator=identity(env, "evaluate"))
        require(done["source"] == source and set(done["scores"]) == set(tasks)
                and done["peak_bytes"] > 0, f"Wrong evaluation source {arm}/{g}")
        for task in tasks:
            receipt, output = folder/f"{task}.json", folder/f"{task}.jsonl.gz"
            files.update((receipt, output))
            rec = read(receipt)
            require(rec["source"] == source and rec["task"] == task and rec["gpu"]
                    and math.isfinite(rec["elapsed"]) and rec["elapsed"] > 0,
                    f"Invalid dev receipt {receipt}")
            metrics = rescore(task, data[task], output)
            require(metrics == rec["metrics"] == done["scores"][task], f"Score differs {output}")
            scores[arm, g, task] = metrics
            raw[arm, g, task] = answers(output)
            devices[rec["gpu"]] += 1
        count += 1
    n = sum(m["count"] for m in scores.values())
    if not partial:
        require((count, len(scores), n) == (30, 219, 56064), "Incomplete evaluation")
    report = dict(models=count, cells=len(scores), answers=n, cells_by_gpu=dict(devices),
                  tokens=sum(m["generated_tokens"] for m in scores.values()),
                  length_stops=sum(m["length_stops"] for m in scores.values()),
                  accepted_dev_references=positive, version=identity(env, "evaluate"),
                  decode_sha256=env["code"]["decode.py"])
    return scores, raw, report


def check_replay(base, arm, env, model_sha, raw, files):
    folder = base/"reference"/arm
    proof = read(folder/"done.json")
    files.add(folder/"done.json")
    code_check(proof["environment"], env)
    require((proof["arm"], proof["step"], proof["model_sha256"], proof["depth"], proof["version"])
            == (arm, END, model_sha, DEPTH, identity(env, "replay")), f"Replay origin {arm}")
    require(set(proof["tasks"]) == set(TASKS), f"Replay tasks {arm}")
    for t in TASKS:
        rows = raw[arm, END, t]
        ids = [r["id"] for r in rows]
        texts = [r["prediction"] for r in rows]
        path = folder/f"{t}.json"
        files.add(path)
        require(read(path) == dict(ids=ids, texts=texts), f"Replayed text differs: {arm}/{t}")
        require(proof["tasks"][t] == dict(count=256, ids_sha256=digest(ids),
                                           texts_sha256=digest(texts)), "Replay digest")
    return dict(answers=2560, sha256=sha(folder/"done.json"), version=proof["version"])


def verify(base, partial=False, pack=None):
    require(not (partial and pack), "Cannot package a partial result")
    plans, points = load_plan()
    train = inputs("train")
    require(sum(map(len, train.values())) == BUDGET["examples"], "Wrong training set size")
    env = read(base/"train/seq/config.json")["environment"]
    files, models = set(), {("base", 0): WEIGHT_SHA}
    report = dict(complete=not partial, config=CONFIG, train={})
    for arm in ARMS:
        keys, report["train"][arm] = check_train(base, arm, plans[arm], points[arm],
                                                 env, files, partial)
        models.update(keys)
    scores, raw, report["dev"] = check_dev(base, points, models, env, files, partial)
    if not partial:
        report["final_sha256"] = {arm: models[arm, END] for arm in ARMS}
        report["replay"] = {a: check_replay(base, a, env, models[a, END], raw, files) for a in ARMS}
        found = {p for p in base.rglob("*") if p.is_file() and p.name != ".lock"}
        require(found == files, f"Unexpected or missing run files: {found ^ files}")
        require(len(models) == len(set(models.values())) == 30, "Unexpected duplicate model")
    if pack:
        report["archive"] = archive(base, files, pack)
    return scores, raw, report


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--partial", action="store_true")
    cli.add_argument("--pack", type=Path)
    args = cli.parse_args()
    _, _, result = verify(root(), partial=args.partial, pack=args.pack)
    print(json.dumps({k: v for k, v in result.items() if k != "config"}, indent=2))
