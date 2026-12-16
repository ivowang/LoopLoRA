"""One continuous, full-parameter AdamW run. Save FP32 masters at 500 and 1,000."""

from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
import math
from pathlib import Path
import random
from tempfile import TemporaryDirectory
import time

import torch

from experiments.ouro_crg_full_sft.common import (
    ACTIVE, WEIGHT_SHA, environment, lock, log, read, sha, verify_model, write,
)
from experiments.ouro_crg_full_sft.model import FullSFT, save_state
from experiments.ouro_e1_order.recovery import capture, check_optimizer, restore, save
from experiments.ouro_e1_order.train import materialize, room_for_snapshot
from .protocol import (
    ARMS, CONFIG, DEPTH, END, LR, SEED, STRIDE, identity, load_plan, locations, require,
    root, store,
)


def publish(state, info):
    arm, g = info["arm"], info["step"]
    receipt, path, dest = locations(arm, g)
    if g != END:
        room_for_snapshot(path.parent)
    if receipt.exists():
        # If the process restarted, only accept the already-scored prefix when
        # both its entire update trace and recomputed model agree exactly.
        old = read(receipt)
        keys = ("arm", "step", "optimizer_step", "version", "parent_sha256", "tasks")

        def trace(record):
            return [{k: v for k, v in u.items() if k != "seconds"} for u in record["updates"]]

        require(all(old[k] == info[k] for k in keys) and trace(old) == trace(info),
                "Restart differs from recorded prefix")
        path.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=path.parent) as tmp:
            candidate = Path(tmp)/path.name
            require(save_state(state, candidate) == old["model_sha256"], "Diverged weights")
            if not path.exists() and (g == END or not (dest/"done.json").exists()):
                candidate.replace(path)
        return old["model_sha256"]
    info["model_sha256"] = save_state(state, path)
    write(receipt, info)
    log("published", arm=arm, step=g, count=len(info["tasks"]), sha256=info["model_sha256"])
    return info["model_sha256"]


def train(arm):
    verify_model()
    schedules, events = load_plan()
    batches, points = schedules[arm], events[arm]
    env = environment()
    version = identity(env, "train")
    config = root()/"train"/arm/"config.json"
    if config.exists():
        require(read(config)["version"] == version, "Training code or runtime changed")
    else:
        write(config, dict(config=CONFIG, arm=arm, version=version, environment=env))
    recovery = store()/"recovery"/f"{arm}.pt"
    random.seed(SEED)
    torch.manual_seed(SEED)
    sft = FullSFT(DEPTH)
    groups = materialize(sft, batches)
    gates = {k: v.detach().clone() for k, v in sft.inactive.items()}
    sft.begin(LR)
    start, parent = 0, WEIGHT_SHA
    if recovery.exists():
        start, parent = restore(sft, recovery, arm, version)
        receipt, model, _ = locations(arm, start)
        require(start in (END//2, END) and read(receipt)["model_sha256"] == parent,
                "Inconsistent recovery point")
        if start == END:
            require(sha(model) == parent, "Changed final weights")
            log("already_complete", arm=arm)
            return
    log("train_begin", arm=arm, start=start, gpu=env["gpu_uuid"], version=version)
    torch.cuda.reset_peak_memory_stats()
    current, writer, backup = [], None, None
    with ThreadPoolExecutor(max_workers=2) as io:
        for g in range(start+1, END+1):
            batch = batches[g-1]
            tick = time.monotonic()
            loss, norm, audit = sft.step(groups[g-1], audit=(g-1) % STRIDE == 0)
            if audit:
                require(audit["gradient_parameters"] == ACTIVE and
                        audit["nonzero_gradients"] == len(sft.master), "Gradient coverage")
            require(math.isfinite(loss) and math.isfinite(norm), "Nonfinite update")
            current.append(dict(step=g, task=batch.task, local=batch.local,
                                batch_sha256=batch.identity, tokens=batch.tokens, padded=batch.padded,
                                loss=loss, grad_norm=norm, seconds=time.monotonic()-tick, **audit))
            if g == 1 or g % 25 == 0:
                log("update", arm=arm, step=g, task=batch.task, local=batch.local,
                    loss=loss, norm=norm)
            if backup and backup.done():
                backup.result()
                backup = None
            if g not in points:
                continue
            if writer:
                parent = writer.result()
            require(all(torch.equal(v, gates[k]) for k, v in sft.inactive.items()),
                    "Inactive exit gate changed")
            info = dict(arm=arm, step=g, optimizer_step=check_optimizer(sft, g),
                        version=version, gpu=env["gpu_uuid"], parent_sha256=parent,
                        tasks=list(points[g]), updates=current, weight_norm=sft.check(),
                        peak_bytes=torch.cuda.max_memory_allocated())
            current = []
            state = {k: v.detach().cpu().contiguous() for k, v in sft.model.state_dict().items()}
            writer = io.submit(publish, state, info)
            del state
            if g in (END//2, END):
                if backup:
                    backup.result()
                parent = writer.result()
                backup = io.submit(save, capture(sft, arm, g, version, parent), recovery)
        backup.result()
    sft.end()
    log("training_complete", arm=arm, step=END, sha256=parent)


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("arm", choices=ARMS)
    arm = cli.parse_args().arm
    with lock(root()/"train"/arm/".lock"):
        train(arm)
