"""Train one complete run. Evaluation reads immutable snapshots in a separate process."""

from argparse import ArgumentParser
import os
import time

import torch

from experiments.ouro_crg_full_sft.common import (
    WEIGHT_SHA, digest, environment, lock, log, read, sha, verify_model, write,
)
from experiments.ouro_crg_full_sft.model import encoded, load
from experiments.ouro_peft_order.train import (
    ACTIVE, activate, calibrate, check_optimizer, factors, hashes, save, update,
)
from looplora.training import AdapterBank, METHODS
from .prefix import check_initial, is_initial
from .protocol import (
    ARMS, BOUNDARY, CONFIG, DEPTH, MIX, SEED, TASKS, calibration, identity, inputs, locations,
    marks, method, plan, require, run, signature, validate,
)


def restored(arm, sig, initial_sig=None):
    """Only resume a contiguous prefix, including a verified 8k boundary if provided."""
    last, parent = None, WEIGHT_SHA
    seen_gap = False
    for step in marks(arm):
        rec, path, _, backup = locations(arm, step)
        if not rec.exists():
            seen_gap = True
            continue
        info = read(rec)
        wanted = initial_sig if initial_sig and step <= BOUNDARY else sig
        require(not seen_gap and (info["arm"], info["signature"], info["parent"], info["step"],
                info["sha256"], info["resume"]) == (arm, wanted, parent, step, sha(path), sha(backup)),
                f"Checkpoint chain {arm} {step}")
        last, parent = info, info["sha256"]
    return last


def restore_mixed(bank, state, step):
    params, opt = activate(bank, 1)
    opt.load_state_dict(state["optimizer"])
    check_optimizer(opt, step)
    actual = opt.state_dict()
    expected = state["optimizer"]
    require(actual["param_groups"] == expected["param_groups"] and
            set(actual["state"]) == set(expected["state"]) and
            all(torch.equal(parts[k].cpu(), expected["state"][i][k])
                for i, parts in actual["state"].items() for k in ("step", "exp_avg", "exp_avg_sq")),
            "AdamW state changed on restore")
    require(hashes(factors(bank)) == hashes(state["bank"]), "Mixed adapter reset on restore")
    return params, opt


def train(arm):
    require(os.getenv("CUBLAS_WORKSPACE_CONFIG") == CONFIG["cublas_workspace"],
            "Run with CUBLAS_WORKSPACE_CONFIG=:4096:8")
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(SEED)
    verify_model()
    validate()
    env = environment()
    ours = arm != MIX
    batches, points = plan(arm), marks(arm)
    version = identity(env)
    sig = signature(arm, version)
    manifest = run()/"train"/arm/"manifest.json"
    initial_sig, extra = None, {}
    if arm == MIX and manifest.exists() and is_initial(read(manifest)):
        anchor = check_initial(run(), run().parent/"logs")
        old = read(manifest)
        prior = identity(env, original=True)
        initial_sig = signature(arm, prior)
        require(old["version"] == prior and old["signature"] == initial_sig, "Changed 128k prefix")
        extra = dict(prefix=anchor, prefix_signature=initial_sig)
        manifest = manifest.with_name("continuation.json")
    if manifest.exists():
        meta = read(manifest)
        require(meta["signature"] == sig and all(meta[k] == v for k, v in extra.items()),
                "Changed plan or implementation")
    else:
        write(manifest, dict(arm=arm, signature=sig, version=version, environment=env,
                             method=method(arm), trainable=ACTIVE,
                             deterministic=torch.are_deterministic_algorithms_enabled(), **extra))
    committed = restored(arm, sig, initial_sig)
    start = committed["step"] if committed else 0
    require(not initial_sig or start >= BOUNDARY, "Missing mixed anchor")
    if start == len(batches):
        log("already_complete", arm=arm)
        return
    log("loading", arm=arm, start=start, gpu=env["gpu_uuid"], total=len(batches))
    backend = load(DEPTH, training=True)
    backend.model.requires_grad_(False)
    base = [(p, p._version) for p in backend.model.parameters()]
    bank = AdapterBank(backend, METHODS[method(arm)], DEPTH, 2.)
    data = {t: encoded(backend.tokenizer, records) for t, records in inputs("train").items()}
    params, opt, previous, parent = None, None, [], WEIGHT_SHA
    if committed:
        previous, parent = committed["branches"], committed["sha256"]
        state = torch.load(locations(arm, start)[3], weights_only=True, map_location="cpu")
        require(state["step"] == start and state["signature"] == committed["signature"] and
                hashes(state["bank"]) == previous, "Invalid recovery state")
        bank.restore(state["bank"])
        if not ours:
            params, opt = restore_mixed(bank, state, start)
        torch.set_rng_state(state["cpu"])
        torch.cuda.set_rng_state(state["cuda"])
        del state
    torch.cuda.reset_peak_memory_stats()
    tick = time.monotonic()
    updates = []
    exposure = sum(map(len, batches[:start]))
    init = None
    for g in range(start+1, len(batches)+1):
        batch = batches[g-1]
        stage = (g-1)//points[0]+1 if ours else 1
        local = (g-1) % points[0]+1 if ours else g
        if local == 1:
            params, opt = activate(bank, stage)
            ids = hashes(factors(bank))
            require(ids[:-1] == previous, "Changed historical branch")
            init = ids[-1]
            log("active", arm=arm, stage=stage, step=g, initialization=init, params=ACTIVE)
        group = [data[t][i] for t, i in batch]
        nt = sum(len(r.target_ids) for r in group)
        padded = len(group) * max(len(r.ids) for r in group)
        require(padded <= 8192 and nt > 0, "Batch too large or empty supervision")
        metrics = update(bank, group, nt, params, opt, stage)
        exposure += len(batch)
        updates.append(dict(step=g, batch=digest(batch), examples=len(batch), tokens=nt,
                            unpadded=sum(len(r.ids) for r in group), padded=padded, **metrics))
        if g == start+1 or g % 25 == 0:
            log("update", arm=arm, step=g, examples=exposure, stage=stage, **metrics,
                peak_mib=torch.cuda.max_memory_allocated()//2**20)
        if g not in points:
            continue
        check_optimizer(opt, local)
        cal = None
        if ours:
            task = TASKS[stage-1]
            indices = calibration(arm, task)
            log("calibrate", arm=arm, step=g, task=task, count=len(indices))
            cal = calibrate(bank, [data[task][j] for j in indices], stage)
            cal.update(task=task, indices=list(indices))
        weights = factors(bank)
        ids = hashes(weights)
        require(len(ids) == stage and (not ours or ids[:-1] == previous), "Historical branch changed")
        require(all(p._version == v and not p.requires_grad and p.grad is None for p, v in base),
                "Backbone changed")
        rec, path, _, backup = locations(arm, g)
        resume = save(backup, dict(signature=sig, step=g, bank=bank.export() if ours else weights,
                                    optimizer=None if ours else opt.state_dict(),
                                    cpu=torch.get_rng_state(), cuda=torch.cuda.get_rng_state()))
        key = save(path, weights)
        seconds = time.monotonic()-tick
        write(rec, dict(arm=arm, step=g, examples=exposure, signature=sig, parent=parent,
                        updates=updates, branches=ids, initialization=init, optimizer_step=local,
                        calibration=cal, resume=resume, sha256=key, gpu=env["gpu_uuid"],
                        peak_bytes=torch.cuda.max_memory_allocated(), seconds=seconds))
        log("snapshot", arm=arm, step=g, examples=exposure, branches=len(ids), seconds=round(seconds, 2))
        previous, parent, updates, init = ids, key, [], None
        tick = time.monotonic()
    log("complete", arm=arm, steps=len(batches), sha256=parent)


if __name__ == "__main__":
    cli = ArgumentParser()
    cli.add_argument("arm", choices=ARMS)
    args = cli.parse_args()
    with lock(run()/"locks"/f"train-{args.arm}"):
        train(args.arm)
