"""Train three PEFT strategies on the same immutable, preformed E1 batches."""

from argparse import ArgumentParser
import hashlib
import math
import time

import torch

from experiments.ouro_crg_full_sft.common import (
    WEIGHT_SHA, atomic, digest, environment, lock, log, read, sha, verify_model, write,
)
from experiments.ouro_crg_full_sft.model import encoded, load
from looplora.lora import LoRAAdapter
from looplora.shared_fisher import calibrate_shared
from looplora.training import AdapterBank, METHODS, _autocast, pack_examples, readout_losses
from .protocol import (
    ARMS, BATCH, CAL_BATCH, DEPTH, LAMBDA, LR, PASSES, RANK, SEED, SKETCH, TASKS, WIDTH,
    calibration, identity, inputs, locations, method, plans, require, run, store, stride,
)

ACTIVE = 48 * 2 * 2048 * RANK


def factors(bank):
    # Inference uses no history, even at an intra-task observation. Do not commit
    # or freeze the active branch until the task is complete.
    return {k: {s: LoRAAdapter.export(p) for s, p in layer.parts.items()}
            for k, layer in bank.layers.items()}


def hashes(state):
    """Stable per-branch identities across serialization and the two adapter classes."""
    n = len(next(iter(state.values()))["all"]["branches"])
    require(n > 0 and len(state) == 48, "Missing adapter")
    checks = [hashlib.sha256() for _ in range(n)]
    for key, value in sorted(state.items()):
        require(set(value) == {"all"}, "Unexpected slice")
        for h, branch in zip(checks, value["all"]["branches"], strict=True):
            h.update(key.encode())
            for name, shape in (("a", (RANK, 2048)), ("b", (2048, RANK))):
                w = branch[name]
                require(w.dtype == torch.float32 and w.shape == shape and torch.isfinite(w).all(),
                        "Invalid factor")
                h.update(w.contiguous().numpy().tobytes())
    return [h.hexdigest() for h in checks]


def save(path, state):
    with atomic(path) as tmp:
        torch.save(state, tmp)
    return sha(path)


def materialize(backend, arm, schedule):
    train = inputs("train")
    data = {task: encoded(backend.tokenizer, records) for task, records in train.items()}
    groups = []
    for b in schedule:
        group = [data[b.task][j] for j in b.indices]
        require(sum(len(x.target_ids) for x in group) == b.tokens and
                BATCH * max(len(x.ids) for x in group) == b.padded <= 8192, "Tokenization mismatch")
        groups.append(group)
    cal = {}
    if arm[0] == "o":
        cal = {t: encoded(backend.tokenizer, records) for t, records in calibration(train).items()}
    return groups, cal


def activate(bank, stage):
    torch.manual_seed(SEED * 1009 + stage)
    bank.start_task(RANK)
    bank.backend.model.train()
    params = [p for p in bank.backend.model.parameters() if p.requires_grad]
    actual = {id(p) for part in bank.parts() for p in part.branches[-1].parameters()}
    require(len(params) == 96 and {id(p) for p in params} == actual and
            sum(p.numel() for p in params) == ACTIVE and all(p.dtype == torch.float32 for p in params)
            and all(len(p.branches) == stage for p in bank.parts()), "Unexpected trainable factors")
    opt = torch.optim.AdamW(params, lr=LR, weight_decay=0., fused=True)
    return params, opt


def update(bank, group, n_tgt, params, optimizer, stage):
    """The rank-8 static path of train_stage with caller-supplied batches and optimizer."""
    optimizer.zero_grad(set_to_none=True)
    batch = pack_examples(group, bank.backend.tokenizer.pad_token_id, "cuda")
    with _autocast(bank, "cuda"):
        main, _ = readout_losses(bank.backend, batch, DEPTH, 0.)
    (main / n_tgt).backward()
    penalty = 0.
    if bank.method.uses_shared_fisher and stage > 1:
        reg = LAMBDA * bank.penalty() / (stage-1)
        require(reg.requires_grad, "Detached history penalty")
        reg.backward()
        penalty = reg.detach().item()
    require(all(p.grad is not None for p in params), "Missing adapter gradient")
    norm = torch.nn.utils.clip_grad_norm_(params, 1., error_if_nonfinite=True)
    optimizer.step()
    ce = main.detach().item() / n_tgt
    require(math.isfinite(ce) and math.isfinite(penalty), "Non-finite loss")
    return dict(ce=ce, penalty=penalty, grad_norm=float(norm))


def check_optimizer(opt, expected):
    states = list(opt.state.values())
    require(len(states) == 96 and {int(s["step"]) for s in states} == {expected},
            "Unexpected optimizer step")


def calibrate(bank, data, stage):
    bank.finish_task()
    stat = calibrate_shared(bank, data, device="cuda", depth=DEPTH, seed=SEED*1009+stage+7,
                            micro_batch=CAL_BATCH, width=WIDTH, sketch_rank=SKETCH,
                            readout_depths=PASSES)
    require(stat["tokens"] == sum(len(x.target_ids) for x in data)
            and stat["rank"] == SKETCH and all(len(p.history) == stage for p in bank.parts()),
            "Invalid calibration")
    return stat


def train(arm):
    verify_model()
    schedule, points = plans()[arm]
    ours, n = arm[0] == "o", stride(arm)
    env = environment()
    manifest, backup = run()/"train"/arm/"manifest.json", store()/"resume"/arm
    version = identity(env)
    signature = digest([version, arm, [b.identity for b in schedule]])
    if manifest.exists():
        require(read(manifest)["signature"] == signature, "Training identity mismatch")
    else:
        write(manifest, dict(arm=arm, signature=signature, version=version, environment=env,
                             method=method(arm), trainable=ACTIVE))
    parent, previous, start, committed = WEIGHT_SHA, [], 0, None
    for g in points:
        record, path, _ = locations(arm, g)
        if record.exists():
            row = read(record)
            require(row["signature"] == signature and row["parent"] == parent and
                    row["step"] == g and row["sha256"] == sha(path), "Broken checkpoint chain")
            parent = row["sha256"]
            if row["resume"]:
                start, committed = g, row
                previous = row["branches"]
    if start == len(schedule):
        log("already_complete", arm=arm)
        return
    log("loading", arm=arm, start=start, gpu=env["gpu_uuid"])
    backend = load(DEPTH, training=True)
    backend.model.requires_grad_(False)
    base = [(p, p._version) for p in backend.model.parameters()]
    bank = AdapterBank(backend, METHODS[method(arm)], DEPTH, 2.)
    groups, cal = materialize(backend, arm, schedule)
    params, opt = None, None
    parent = WEIGHT_SHA if not committed else committed["sha256"]
    if committed:
        checkpoint = backup/f"{start:04}.pt"
        require(sha(checkpoint) == committed["resume"], "Invalid backup")
        state = torch.load(checkpoint, weights_only=True, map_location="cpu")
        require(state["step"] == start and state["signature"] == signature and
                hashes(state["bank"]) == previous, "Invalid recovery state")
        bank.restore(state["bank"])
        if not ours:
            params, opt = activate(bank, 1)
            opt.load_state_dict(state["optimizer"])
            check_optimizer(opt, start)
        torch.set_rng_state(state["cpu"])
        torch.cuda.set_rng_state(state["cuda"])
        del state
    torch.cuda.reset_peak_memory_stats()
    updates = []
    tick = time.monotonic()
    for g in range(start+1, len(schedule)+1):
        b = schedule[g-1]
        stage = 1 + (g-1)//n if ours else 1
        if g == 1 or (ours and b.local == 1):
            params, opt = activate(bank, stage)
            init = hashes(factors(bank))
            require(init[:-1] == (previous if ours else []), "Frozen branch changed at start")
            log("active", arm=arm, step=g, stage=stage, initialization=init[-1], params=ACTIVE)
        metrics = update(bank, groups[g-1], b.tokens, params, opt, stage)
        updates.append(dict(step=g, task=b.task, local=b.local, batch=b.identity, tokens=b.tokens,
                            padded=b.padded, **metrics))
        if g == start+1 or g % 25 == 0:
            log("update", arm=arm, step=g, task=b.task, local=b.local, **metrics,
                peak_mib=torch.cuda.max_memory_allocated()//2**20)
        if g not in points:
            continue
        check_optimizer(opt, b.local if ours else g)
        cal_stats = None
        if ours and b.local == n:
            log("calibrate", arm=arm, step=g, task=b.task)
            cal_stats = calibrate(bank, cal[b.task], stage)
        weights = factors(bank)
        branch_ids = hashes(weights)
        require(len(branch_ids) == stage and (not ours or branch_ids[:-1] == previous),
                "Historical LoRA factors changed")
        require(all(p._version == v and not p.requires_grad and p.grad is None for p, v in base),
                "Backbone changed")
        record, path, _ = locations(arm, g)
        # Keep a full restart point at every tenth, with optimizer for plain and
        # calibrated memory for ours. Intra-task files are inference only.
        resume = None
        if g % n == 0:
            resume = save(backup/f"{g:04}.pt", dict(
                signature=signature, step=g, bank=bank.export() if ours else weights,
                optimizer=None if ours else opt.state_dict(), cpu=torch.get_rng_state(),
                cuda=torch.cuda.get_rng_state()))
            previous = branch_ids
        info = dict(arm=arm, step=g, signature=signature, parent=parent,
                    tasks=list(points[g]), updates=updates, branches=branch_ids,
                    optimizer_step=b.local if ours else g, calibration=cal_stats, resume=resume,
                    peak_bytes=torch.cuda.max_memory_allocated(), gpu=env["gpu_uuid"],
                    seconds=time.monotonic()-tick)
        if record.exists():
            old = read(record)
            require(not resume and all(old[k] == info[k] for k in (
                "signature", "step", "parent", "updates", "tasks", "branches", "optimizer_step")),
                "Replay diverged from published observation")
            parent = old["sha256"]
        else:
            parent = save(path, weights)
            write(record, dict(**info, sha256=parent))
        log("snapshot", arm=arm, step=g, tasks=len(points[g]), branches=len(branch_ids),
            seconds=round(info["seconds"], 2), calibration=cal_stats)
        updates = []
        tick = time.monotonic()
    log("complete", arm=arm, steps=len(schedule), sha256=parent)


if __name__ == "__main__":
    cli = ArgumentParser()
    cli.add_argument("arm", choices=ARMS)
    arg = cli.parse_args()
    with lock(run()/"locks"/f"train-{arg.arm}"):
        train(arg.arm)
