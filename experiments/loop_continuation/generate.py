"""Only add train-pool greedy labels. The original development generations stay immutable."""
import argparse
import gzip
import json
import os
from pathlib import Path
import time

HERE = Path(__file__).resolve().parent
LOST_WON = {"lora-adam": (742, 45), "lora-penalty": (501, 61),
            "inflora-adam": (32, 30), "inflora-penalty": (30, 31)}
ARMS = tuple(LOST_WON)
TAG = "ouro-crg"
BUDGET = 256000


def root():
    return Path(os.environ["CONTINUATION_ROOT"])


def pairs():
    return [(k, i) for k in range(1, 11) for i in range(1, min(k, 9) + 1)]


def validate(panel):
    if sorted(panel) != pairs():
        raise ValueError("Incomplete or duplicated generation panel")


def counts(rows, n_tasks=9):
    lost, won = 0, 0
    for i in range(1, n_tasks + 1):
        for a, b in zip(rows[i, i], rows[10, i], strict=True):
            if a not in (0, 1) or b not in (0, 1):
                raise ValueError("Nonbinary task score")
            lost += a > b
            won += b > a
    return lost, won


def archive(arm):
    path = HERE.parent / "loop_adam" / "records" / f"{arm}.json.gz"
    return json.loads(gzip.decompress(path.read_bytes()))


def generation_folder(arm, k, split):
    if split not in ("train", "dev"):
        raise ValueError("Unknown split")
    loc = root() / "train" if split == "train" else Path(os.environ["LOOP_ADAM_ROOT"]) / "eval"
    return loc / arm / f"stage-{k}"


def verify_labels(arm, k, i, split, rows, cell, tok):
    from experiments.loop_adam import evaluate as ref
    from experiments.long_training_retention.measure import grade
    from experiments.long_training_retention.catalog import require, sha
    src = ref.source(arm, k, cell["model"], cell["task"], i, cell["cap"], rows, cell["decoder"])
    if split == "train":
        src["kind"] = "continuation-train"
    folder = generation_folder(arm, k, split)
    meta, outputs = ref.common.verify_file(folder, src, rows)
    ref.common.check_vllm(meta, outputs, rows, tok)
    require(meta["projection_sha256"] == cell["projection_sha256"], "Folded projection mismatch")
    driver = ref.__file__ if split == "dev" else __file__
    require(meta["driver"] == sha(driver), "Generation code mismatch")
    graded = grade(cell["task"], rows, outputs, meta["score"])
    flags = [int(r["value"] == 100) for r in graded]
    require(all(r["value"] in (0, 100) for r in graded), "Unexpected partial credit")
    if split == "dev":
        keys = ("score", "sha256", "prompts", "rows_sha256", "texts")
        require(all(meta[x] == cell[x] for x in keys) and flags == cell["pass"], "Original dev mismatch")
    return flags, outputs, meta


def panel_source(arm):
    from experiments.inflora_scaling import protocol
    from experiments.loop_adam import evaluate as ref
    from experiments.long_training_retention.catalog import digest, require
    rec = archive(arm)
    plan = protocol.plan(TAG, BUDGET)
    names = list(protocol.settings(TAG)[2])
    pools = {s: protocol.inputs(TAG, s) for s in ("train", "dev")}
    require(plan.key == rec["schedule"] and names == rec["tasks"] and len(names) == 10, "Different course")
    require(all(len(pools[s]) == 10 and all(len(r) == size for r in pools[s])
                for s, size in (("dev", 256), ("train", 1600))), "Unexpected pool size")
    db = {(c["k"], c["position"]): c for c in rec["cells"]}
    validate([(c["k"], c["position"]) for c in rec["cells"] if 1 <= c["position"] <= min(9, c["k"])])
    for k in range(1, 11):
        stage = ref.stage(Path(os.environ["LOOP_ADAM_ROOT"]) / arm, plan, k)
        for i in range(1, min(9, k) + 1):
            c = db[k, i]
            require(c["model"] == stage["weights"] and c["task"] == names[i - 1] and
                    c["decoder"] == digest(rec["decoder"]), "Unmatched checkpoint or decoder")
    return pools, db


def run(arm, check_only=False):
    import torch
    from experiments.inflora_scaling import evaluate as ev
    from experiments.ouro_crg_full_sft.common import lock, write
    from experiments.long_training_retention.catalog import require, sha
    from experiments.loop_adam import evaluate as ref
    pools, db = panel_source(arm)
    decoder = ref.decoder_id(ref.decoder(ev))
    require(all(c["decoder"] == decoder for c in db.values()), "Wrong vLLM runtime")
    if check_only:
        print(arm, len(pairs()), "cells planned, input/decoder and weights verified", decoder)
        return
    require(torch.cuda.device_count() == 1 and os.environ["CUDA_VISIBLE_DEVICES"] in ("0","1","2","3"),
            "Use a single GPU from 0-3")
    source = Path(os.environ["LOOP_ADAM_ROOT"]) / arm
    out = root() / "train" / arm
    start = time.monotonic()
    logs, baseline, emitted = [], {}, {}
    with lock(out / "worker.lock"), ref.common.engines(TAG, "vllm", ev) as (backend, worker):
        for k in range(1, 11):
            path = source / f"stage-{k}.pt"
            require(sha(path) == db[k, 1]["model"], "Changed model file")
            state = torch.load(path, map_location="cpu", weights_only=True)
            with ref.common.installed(backend, worker, state, "inflora", 4) as folded:
                for i in range(1, min(9, k) + 1):
                    c = db[k, i]
                    require(folded == c["projection_sha256"], "Different Q/V weights")
                    baseline[k, i], _, _ = verify_labels(
                        arm, k, i, "dev", pools["dev"][i-1], c, backend.tokenizer)
                    rows = pools["train"][i-1]
                    folder = generation_folder(arm, k, "train")
                    if not (folder / (c["task"] + ".json")).exists():
                        src = ref.source(arm, k, c["model"], c["task"], i, c["cap"], rows, decoder)
                        src["kind"] = "continuation-train"
                        torch.cuda.reset_peak_memory_stats()
                        then = time.monotonic()
                        items, extra = ref.common.generate_vllm(backend, worker, rows, c["cap"])
                        extra.update(elapsed=time.monotonic()-then, projection_sha256=folded,
                                     gpu=str(torch.cuda.get_device_properties(0).uuid),
                                     driver=sha(__file__), peak=torch.cuda.max_memory_allocated(),
                                     hardware=torch.cuda.get_device_name(), torch=str(torch.__version__))
                        ref.common.store_file(folder, src, rows, items, extra)
                    flags, _, meta = verify_labels(arm, k, i, "train", rows, c, backend.tokenizer)
                    emitted[k, i] = flags
                    row = dict(k=k, i=i, task=c["task"], seconds=meta["elapsed"], calls=meta["calls"],
                               gpu=meta["gpu"], prompts=meta["prompts"], driver=meta["driver"],
                               peak=meta["peak"], n=len(rows), correct=sum(flags), output=meta["sha256"])
                    logs.append(row)
                    print(json.dumps(row), flush=True)
    validate(emitted)
    validate(baseline)
    require(counts(baseline) == LOST_WON[arm], "Dev retention changed")
    write(out / "complete.json", dict(arm=arm, cells=logs, decoder=decoder, dev=counts(baseline),
                                     train=counts(emitted), elapsed=time.monotonic()-start))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("arm", choices=ARMS)
    cli.add_argument("--check-only", action="store_true")
    run(**vars(cli.parse_args()))
