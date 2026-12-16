"""Full SFT with a single continuous AdamW trajectory and asynchronous read-only evaluation."""

from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
import math
import os
from pathlib import Path
import random
import shutil
import time

import torch

from experiments.ouro_crg_full_sft.common import (
    ACTIVE, WEIGHT_SHA, environment, lock, log, read, sha, verify_model, write,
)
from experiments.ouro_crg_full_sft.model import FullSFT, encoded, save_state
from .protocol import (
    ARMS, BATCH, CONFIG, DEPTH, END, LR, SEED, identity, inputs, load_plan, locations, require,
)
from .recovery import capture, check_optimizer, restore, save


def materialize(sft, schedule):
    data = {task: encoded(sft.backend.tokenizer, records) for task, records in inputs("train").items()}
    groups = []
    for b in schedule:
        examples = [data[b.task][j] for j in b.indices]
        require(sum(len(x.target_ids) for x in examples) == b.tokens
                and BATCH*max(len(x.ids) for x in examples) == b.padded,
                f"Tokenization differs: {b.task} batch {b.local}")
        groups.append(examples)
    return groups


def room_for_snapshot(folder):
    # Bound the producer backlog when many tasks finish within a few updates.
    folder.mkdir(parents=True, exist_ok=True)
    while (len(list(folder.glob("*.safetensors"))) >= 6
           or shutil.disk_usage(folder).free < 7 * 1024**3):
        time.sleep(2)


def publish(state, info):
    arm, g = info["arm"], info["step"]
    receipt, path, dest = locations(arm, g)
    if g != END:
        room_for_snapshot(path.parent)
    if receipt.exists():
        # A restart can repeat a segment after the last full-state backup. Never
        # silently splice a different trajectory into already decoded observations.
        old = read(receipt)
        def trace(updates):
            return [{k: x for k, x in u.items() if k != "seconds"} for u in updates]
        require(all(old[k] == info[k] for k in ("arm", "step", "version", "parent_sha256", "tasks"))
                and trace(old["updates"]) == trace(info["updates"]), "Diverged segment")
        from tempfile import TemporaryDirectory
        with TemporaryDirectory(dir=path.parent) as tmp:
            check = Path(tmp)/path.name
            require(save_state(state, check) == old["model_sha256"], "Diverged model")
            if not path.exists() and not (dest/"done.json").exists():
                check.replace(path)
        return old["model_sha256"]
    info["model_sha256"] = save_state(state, path)
    write(receipt, info)
    log("published", arm=arm, step=g, count=len(info["tasks"]), sha256=info["model_sha256"])
    return info["model_sha256"]


def train(arm):
    verify_model()
    schedules, points = load_plan()
    batches = schedules[arm]
    run, store = (Path(os.environ[k]) for k in ("E1_RUN", "E1_STORE"))
    env = environment()
    version = identity(env, ("protocol.py", "recovery.py", "train.py"))
    config = run/"train"/arm/"config.json"
    if config.exists():
        require(read(config)["version"] == version, "Training code or environment changed")
    else:
        write(config, dict(config=CONFIG, arm=arm, version=version, environment=env))
    recovery = store/"recovery"/f"{arm}.pt"
    final, model, _ = locations(arm, END)
    if final.exists():
        require(sha(model) == read(final)["model_sha256"], "Changed final model")
        log("already_complete", arm=arm)
        return

    random.seed(SEED)
    torch.manual_seed(SEED)
    sft = FullSFT(DEPTH)
    groups = materialize(sft, batches)
    inactive = {k: v.detach().clone() for k, v in sft.inactive.items()}
    # The ONLY optimizer initialization. Evaluation happens on separate model copies.
    sft.begin(LR)
    start, parent = 0, WEIGHT_SHA
    if recovery.exists():
        start, parent = restore(sft, recovery, arm, version)
        receipt = read(locations(arm, start)[0])
        require(start in (1200, 2400) and receipt["model_sha256"] == parent,
                "Inconsistent recovery origin")
    log("train_begin", arm=arm, start=start, gpu=env["gpu_uuid"], version=version)
    torch.cuda.reset_peak_memory_stats()
    current, weight_job, backup = [], None, None
    with ThreadPoolExecutor(max_workers=2) as io:
        for g in range(start+1, END+1):
            b = batches[g-1]
            tick = time.monotonic()
            loss, norm, audit = sft.step(groups[g-1], audit=(g-1) % 300 == 0)
            if audit:
                require(audit["gradient_parameters"] == ACTIVE and
                        audit["nonzero_gradients"] == len(sft.master), "Gradient coverage")
            require(math.isfinite(loss) and math.isfinite(norm), "Nonfinite step")
            current.append(dict(step=g, task=b.task, local=b.local, batch_sha256=b.identity,
                                tokens=b.tokens, padded=b.padded, loss=loss, grad_norm=norm,
                                seconds=time.monotonic()-tick, **audit))
            if g == 1 or g % 25 == 0:
                log("update", arm=arm, step=g, task=b.task, local=b.local, loss=loss, norm=norm)
            if backup and backup.done():
                backup.result()
                backup = None
            if g not in points[arm]:
                continue
            if weight_job:
                parent = weight_job.result()
            require(all(torch.equal(t, inactive[k]) for k, t in sft.inactive.items()),
                    "Inactive exit gate changed")
            info = dict(arm=arm, step=g, optimizer_step=check_optimizer(sft, g),
                        version=version, gpu=env["gpu_uuid"], parent_sha256=parent,
                        tasks=list(points[arm][g]), updates=current, weight_norm=sft.check(),
                        peak_bytes=torch.cuda.max_memory_allocated())
            current = []
            cpu_state = {k: v.detach().cpu().contiguous() for k, v in sft.model.state_dict().items()}
            weight_job = io.submit(publish, cpu_state, info)
            del cpu_state
            if g in (1200, 2400):
                if backup:
                    backup.result()
                # A checkpoint intended for restart includes FP32 optimizer state and RNG.
                parent = weight_job.result()
                backup = io.submit(save, capture(sft, arm, g, version, parent), recovery)
        last = weight_job.result()
        if backup:
            backup.result()
    sft.end()
    log("training_complete", arm=arm, step=END, sha256=last)


if __name__ == "__main__":
    cli = ArgumentParser()
    cli.add_argument("arm", choices=ARMS)
    arm = cli.parse_args().arm
    with lock(Path(os.environ["E1_RUN"])/"train"/arm/".lock"):
        train(arm)
