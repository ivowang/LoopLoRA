"""Regrade the fixed-budget controls with their own archived mixed endpoint."""

from importlib import import_module
from pathlib import Path
from math import isclose

import numpy as np

from looplora import run
from looplora.backends import model_snapshot
from looplora.scoring import TRACE_EXACT_MATCH_TASKS, score_task
from experiments.working_memory.features import eval_inputs
from .catalog import require
from .measure import write_csv

protocol = import_module("experiments.refinement-drift-seed11.protocol")
clusters = import_module("experiments.refinement-drift-seed11.analysis").clusters
ROOT = Path(__file__).resolve().parents[1]
OUTPUT = Path(__file__).resolve().parent / "report" / "learning-gaps"
ARMS = ("lora", "inflora", "final-fisher", "ours-rank8", "ours-rank32", "without-fisher", "o-lora", "sd-lora")


def reference(model, bench, arm):
    if model != "inkling" or arm not in {"without-fisher", "final-fisher"}:
        return protocol.archive(model, bench, arm)
    doc = protocol.read(ROOT / f"inkling-fisher-ablation-seed11/report/{bench}/{arm}.json")
    return doc, doc["run"]


def readout(cfg, k, task, refs, point):
    where = Path(cfg.run_dir) / "predictions" / f"stage-{k}-depth-{cfg.train_depth}" / f"{task}.json"
    outputs = protocol.read(protocol.checked(where, point["predictions_sha256"]))
    ids = [q["id"] for q in refs]
    require(
        len(ids) == point["count"]
        and ids == [r["id"] for r in outputs]
        and protocol.digest(ids) == point["ids_sha256"],
        "Changed questions",
    )
    scores = []
    for q, r in zip(refs, outputs, strict=True):
        text = r["prediction"]
        clean = text.strip() if task.lower() in TRACE_EXACT_MATCH_TASKS else text
        score = score_task(task, [text], [q])
        trim = score_task(task, [clean], [q]) if text != clean else score
        scores.append((score * 100, trim * 100))
    out = np.asarray(scores)
    require(isclose(out[:, 0].mean(), 100 * point["score"], abs_tol=1e-8), "Nonreproducible task grade")
    return out


def first_readout(data, task, control):
    # For a binary, nonnegative metric and a verified zero total, every row is exactly zero.
    ref = (data["frozen_scores"] if "frozen_scores" in data else data["frozen_reference"]["scores"])[task]
    require(
        task in ("C-STANCE", "base_conversion")
        and ref["score"] == 0
        and ref["count"] > 0
        and all(ref[k] == control[k] for k in ("count", "ids_sha256")),
        "Check archived initial predictions",
    )
    return np.zeros(ref["count"])


def fixed(model, bench, tokenizer):
    tag = f"{model}-{bench}"
    mix = protocol.read(ROOT / f"mixed-lora-seed11/report/{tag}.json")
    base = protocol.config(mix)
    initial = protocol.archive(model, bench, "lora")[0]
    order = initial["order"]
    manifest = Path(base.manifest)
    meta = protocol.read(manifest)
    n = len(order)
    budget = mix["budget"]
    require(
        base.seed == 11
        and base.eval_split == "test"
        and base.model == model
        and base.rank == 8
        and base.train_depth == protocol.DEPTH[model]
        and base.method == "lora"
        and not base.auxiliary_depth_weight
        and mix["matrix"][str(n)] == mix["final"]
        and budget["examples"] == (35235 if bench == "trace" else 48000),
        "Wrong mixed baseline",
    )
    controls = {}
    for t in order:
        run.verify_split_hash(manifest, meta, t, "test")
        refs = run.evaluation_records(base, manifest, t, base.train_depth)
        ids = clusters(eval_inputs(tokenizer, base, t, refs))
        controls[t] = refs, ids, readout(base, n, t, refs, mix["final"][t])
    require(
        isclose(
            np.mean([m[:, 0].mean() for _, _, m in controls.values()]),
            100 * mix["metrics"]["average"],
            abs_tol=1.0e-8,
        ),
        "Mixed average",
    )
    rows = []
    for arm in ARMS:
        print(tag, arm, flush=True)
        data, record = reference(model, bench, arm)
        cfg, history = protocol.config(record), record["training"]
        require(
            order == data["order"]
            and all(
                getattr(cfg, k) == getattr(base, k)
                for k in (
                    "seed",
                    "eval_split",
                    "model",
                    "train_depth",
                    "auxiliary_depth_weight",
                    "max_length",
                    "max_new_tokens",
                )
            )
            and cfg.rank == (32 if arm == "ours-rank32" else 8)
            and [history[str(k)]["task"] for k in range(1, n + 1)] == order
            and all(
                sum(h[key] for h in history.values()) == budget[label]
                for key, label in (
                    ("example_exposures", "examples"),
                    ("updates", "updates"),
                    ("tokens", "tokens"),
                )
            ),
            "Unmatched recipe",
        )
        ref = record["matrix"]
        estimate = []
        for i, t in enumerate(order, 1):
            refs, ids, mixed = controls[t]
            frames = {k: readout(cfg, k, t, refs, ref[str(k)][t]) for k in {i, n}}
            a, p = frames[i], frames[n]
            estimate.append([a[:, 0].mean(), p[:, 0].mean()])
            pre = (
                readout(cfg, i - 1, t, refs, ref[str(i - 1)][t])[:, 0]
                if i > 1
                else first_readout(initial, t, mix["final"][t])
            )
            for j, c in enumerate(ids):
                rows.append(
                    dict(
                        tag=tag,
                        arm=arm,
                        budget=budget["examples"],
                        position=i,
                        task=t,
                        item=j,
                        cluster=int(c),
                        M=mixed[j, 0],
                        A=a[j, 0],
                        P=p[j, 0],
                        pre=pre[j],
                        trim_M=mixed[j, 1],
                        trim_A=a[j, 1],
                        trim_P=p[j, 1],
                    )
                )
        np.testing.assert_allclose(
            np.mean(estimate, 0),
            [100 * record["metrics"][k] for k in ("immediate", "average")],
            rtol=0,
            atol=1.0e-8,
        )
    return rows


def main():
    from transformers import AutoTokenizer

    rows = []
    for model in protocol.DEPTH:
        cfg = protocol.config(protocol.archive(model, "trace", "lora")[1])
        tok = AutoTokenizer.from_pretrained(
            str(model_snapshot(model, cfg.cache_dir)), local_files_only=True, trust_remote_code=model == "ouro"
        )
        for bench in protocol.BENCHMARKS:
            rows.extend(fixed(model, bench, tok))
    require(len(rows) == (7794 + 4000) * 2 * len(ARMS), "Incomplete controls")
    write_csv(OUTPUT / "fixed.csv.gz", rows)


if __name__ == "__main__":
    main()
