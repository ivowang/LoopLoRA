"""A single terminal-depth CE / synchronous GRPO trajectory. Checkpoints are atomic."""

import argparse
import fcntl
import gzip
import json
import os
import time

import torch

from .common import atomic, digest, encode, manifest, root, sha, subset, write
from .policy import Policy, Scheduled, DOMAINS, grpo, advantages
from .decode import Decoder
from .scoring import score

ARMS = ("seq-sft", "mixed-sft", "seq-rl", "mixed-rl")
STEPS = (64, 128, 192)
GROUP = 8


def recipe(arm):
    if arm not in (*ARMS, "warm"):
        raise ValueError(arm)
    rl = arm.endswith("-rl")
    return dict(
        rank=8,
        depth=4,
        seed=101,
        group=GROUP if rl else 1,
        objective="grpo" if rl else "ce",
        lr=5.0e-5 if rl else 2.0e-4,
        warmup=8,
        max_norm=1.0,
        betas=[0.9, 0.95],
        wd=0.01,
        eps=1.0e-8,
        kl=0.01 if rl else 0.0,
        clip=0.2 if rl else 0.0,
        batch=12,
        limit=1024,
        adapter_seed=101 if arm == "warm" else 102,
        cap=4864 if rl else 4096,
    )


def schedule(arm, rows):
    size = 384 if arm == "warm" else 768
    order = "mixed" if arm == "warm" else arm.split("-")[0]
    domains = {d: [r for r in rows if r["domain"] == d] for d in DOMAINS}
    if len(set(r["uid"] for r in rows)) != 3 * size or any(len(x) != size for x in domains.values()):
        raise ValueError("Invalid task schedule")
    return [[domains[d][i] for d, i in b] for b in Scheduled(order, size)]


def micro(rows, cap):
    batch, tokens = [], 0
    for row in rows:
        size = len(row["p"]) + len(row["a"]) - 1
        if size > cap:
            raise ValueError("Oversized input")
        if tokens + size > cap:
            yield batch
            batch, tokens = [], 0
        batch.append(row)
        tokens += size
    if batch:
        yield batch


def batches(flags):
    x = torch.tensor(flags, dtype=torch.float32)
    if not len(x) or len(x) % GROUP:
        raise ValueError("Incomplete group")
    r = x.view(-1, GROUP).sum(-1)
    return dict(
        mixed=int(((r > 0) & (r < GROUP)).sum()) / len(r),
        all_wrong=int((r == 0).sum()) / len(r),
        all_right=int((r == GROUP).sum()) / len(r),
        reward=int(x.sum()) / len(x),
    )


def update(policy, opt, rows, rl, cap, beta=0.01, clip=0.2, max_norm=1.0):
    """One optimizer update including all prompts and draws, with no discarded groups."""
    opt.zero_grad(set_to_none=True)
    inv = 1.0 / len(rows)
    stats = []
    events = []

    def mark(name):
        if torch.device(policy.device).type == "cuda":
            event = torch.cuda.Event(enable_timing=True)
            event.record()
            events.append((name, event))

    for b in micro(rows, cap):
        pairs = [(r["p"], r["a"]) for r in b]
        lengths = [len(a) for _, a in pairs]
        n = sum(lengths)
        weights = torch.tensor([inv / k for k in lengths for _ in range(k)], device=policy.device)
        if rl:
            old = torch.tensor([v for r in b for v in r["old"]], device=policy.device)
            adv = torch.tensor([r["adv"] for r in b for _ in r["a"]], device=policy.device)
            if old.numel() != n or any(len(r["a"]) != len(r["old"]) for r in b):
                raise ValueError("Token and behavior logp alignment error")
            mark("reference_s")
            with torch.no_grad():
                reference = policy.logps(pairs, reference=True)
        mark("forward_s")
        lp = policy.logps(pairs, recompute=rl)
        if rl:
            loss, kl, clipped = grpo(lp, old, reference, adv, beta, clip)
        else:
            loss = -lp
        partial = (loss * weights).sum()
        mark("backward_s")
        partial.backward()
        mark(None)
        with torch.no_grad():
            numbers = [partial.detach(), -lp.sum()]
            if rl:
                numbers += [kl.sum(), clipped.sum(), (lp - old).abs().sum(), -old.sum()]
            stats.append(torch.stack(numbers))
        del lp, loss, partial
    mark("optimizer_s")
    grad = torch.nn.utils.clip_grad_norm_(policy.parameters(), max_norm, error_if_nonfinite=True)
    total = torch.stack(stats).sum(0)
    if not torch.isfinite(total).all().item():
        raise FloatingPointError("Nonfinite loss statistic")
    opt.step()
    policy.refold()
    mark(None)
    vals = total.tolist()
    tokens = sum(len(r["a"]) for r in rows)
    metrics = dict(
        loss=vals[0],
        token_ce=vals[1] / tokens,
        grad=float(grad),
        micro=len(stats),
        tokens=tokens,
        inputs=sum(len(r["p"]) + len(r["a"]) - 1 for r in rows),
    )
    if rl:
        metrics.update(
            kl=vals[2] / tokens,
            clipped=vals[3] / tokens,
            behavior_mae=vals[4] / tokens,
            sampled_entropy=vals[5] / tokens,
        )
    if events:
        events[-1][1].synchronize()
        for (name, t0), (_, t1) in zip(events, events[1:]):
            if name:
                metrics[name] = metrics.get(name, 0.0) + t0.elapsed_time(t1) * 0.001
    return metrics


def timings():
    torch.cuda.synchronize()
    return time.perf_counter()


def roll(policy, decoder, prompts, path, limit):
    start = timings()
    decoder.update(policy)
    sync = timings()
    outputs = decoder.generate(
        [(x["uid"], x["p"]) for x in prompts], "rl", group=GROUP, limit=limit, temp=1.0, logps=True
    )
    draw = timings()
    score(prompts, outputs, decoder.tok, group=GROUP)
    end = timings()
    flags = [x["score"] for x in outputs]
    adv = advantages(torch.tensor(flags).view(-1, GROUP)).flatten().tolist()
    rows = [
        dict(p=prompts[i // GROUP]["p"], a=x["ids"], old=x["old"], adv=a)
        for i, (x, a) in enumerate(zip(outputs, adv, strict=True))
    ]
    meta = dict(
        **batches(flags),
        sync_s=sync - start,
        generate_s=draw - sync,
        judge_s=end - draw,
        truncation=sum(x["end"] == "length" for x in outputs) / len(outputs),
        malformed=sum(x["status"] == "invalid_answer" for x in outputs) / len(outputs),
        empty=sum(x["empty"] for x in outputs) / len(outputs),
        domains={
            d: batches([flag for i, flag in enumerate(flags) if prompts[i // GROUP]["domain"] == d])
            for d in sorted(set(x["domain"] for x in prompts))
        },
    )
    with atomic(path) as tmp:
        with gzip.open(tmp, "wt", compresslevel=1) as f:
            f.write(encode(outputs) + "\n")
    meta["rollout"] = sha(path)
    return rows, meta


def dump_state(path, obj):
    with atomic(path) as tmp:
        torch.save(obj, tmp)


def read_state(path):
    return torch.load(path, map_location="cpu", weights_only=True)


def fingerprint(policy):
    import hashlib

    h = hashlib.sha256()
    for k in ("a", "b"):
        h.update(getattr(policy, k).detach().cpu().numpy().tobytes())
    return h.hexdigest()


@torch.no_grad()
def displacement(policy):
    """Separate proposed adapter changes from the deployed BF16 perturbation."""
    pieces = []
    for i, (base, active) in enumerate(zip(policy.base, policy.effective, strict=True)):
        delta = policy.b[i] @ policy.a[i]
        bq, bk, bv = base.chunk(3)
        aq, ak, av = active.chunk(3)
        pieces.append(
            torch.stack(
                [
                    bq.float().square().sum() + bv.float().square().sum(),
                    (aq.float() - bq).square().sum() + (av.float() - bv).square().sum(),
                    delta.square().sum(),
                    (aq != bq).sum() + (av != bv).sum(),
                    (ak != bk).sum(),
                ]
            )
        )
    norm, change, full, count, keys = torch.stack(pieces).sum(0).tolist()
    if keys != 0:
        raise ValueError("Unexpected change to K projection")
    return dict(
        bf16_ratio=(change / norm) ** 0.5,
        raw_ratio=(full / norm) ** 0.5,
        changed_qv=count / (len(policy.base) * 2 * 2048 * 2048),
    )


def run_dir(arm):
    return root() / "runs" / arm


def checkpoint(arm, step):
    return run_dir(arm) / f"step-{step:03d}.pt"


def execute(arm):
    from .common import verified_corpus

    receipt = verified_corpus()
    conf = recipe(arm)
    folder = run_dir(arm)
    warm = arm == "warm"
    rl = arm.endswith("-rl")
    corpus = subset("warm" if warm else "train")
    steps = schedule(arm, corpus)
    order = digest([[r["uid"] for r in batch] for batch in steps])
    if not warm and order != manifest()["schedule"][arm.split("-")[0]]:
        raise ValueError("Frozen training order changed")
    parent = None if warm else checkpoint("warm", 96)
    if not warm and not (run_dir("warm") / "complete.json").is_file():
        raise RuntimeError("Missing common starting policy")
    if (
        parent
        and sha(parent) != json.loads((run_dir("warm") / "complete.json").read_text())["checkpoint"]
    ):
        raise ValueError("Common starting policy changed")
    decoder = Decoder() if rl else None
    policy = Policy(
        os.environ["BASE_MODEL"], warm=None if warm else read_state(parent), seed=conf["adapter_seed"]
    )
    signature = dict(
        arm=arm,
        settings=conf,
        corpus=digest(manifest()),
        model=receipt["base_weights"],
        verifier=receipt["verifier"],
        order=order,
        warm=None if warm else sha(parent),
        initial=fingerprint(policy),
        inputs=len(corpus),
        steps=len(steps),
    )
    cfg = folder / "config.json"
    if cfg.exists() and json.loads(cfg.read_text()) != signature:
        raise ValueError("Cannot resume with a different configuration")
    write(cfg, signature)
    opt = torch.optim.AdamW(
        policy.parameters(),
        lr=conf["lr"],
        betas=tuple(conf["betas"]),
        eps=conf["eps"],
        weight_decay=conf["wd"],
        fused=True,
    )
    last = folder / "latest.pt"
    start = 0
    if last.exists():
        saved = read_state(last)
        if saved["signature"] != signature:
            raise ValueError("Mismatched training state")
        start = saved["step"]
        policy.restore(saved["adapter"])
        opt.load_state_dict(saved["optimizer"])
        if any(int(opt.state[p]["step"]) != start for p in policy.parameters()):
            raise ValueError("Invalid optimizer counter")
        del saved
    if (folder / "complete.json").exists():
        if start != len(steps):
            raise ValueError("Incomplete checkpoint with completed journal")
        return
    launch = timings()
    print("launch", arm, start, signature, flush=True)
    for step, prompts in enumerate(steps[start:], start + 1):
        tick = timings()
        torch.cuda.reset_peak_memory_stats()
        lr = conf["lr"] * min(1.0, step / conf["warmup"])
        opt.param_groups[0]["lr"] = lr
        row = dict(
            arm=arm,
            step=step,
            lr=lr,
            prompts=[x["uid"] for x in prompts],
            counts={d: sum(r["domain"] == d for r in prompts) for d in DOMAINS},
        )
        if rl:
            rows, info = roll(
                policy, decoder, prompts, folder / "replies" / f"{step:03d}.json.gz", conf["limit"]
            )
            row.update(info)
        else:
            rows = prompts
        before = timings()
        row.update(
            update(policy, opt, rows, rl, conf["cap"], conf["kl"], conf["clip"], conf["max_norm"])
        )
        after = timings()
        row.update(learn_s=after - before, peak_gib=torch.cuda.max_memory_allocated() / 1024**3)
        if step in (1, 2, 4, 8) or step % 16 == 0:
            row.update(displacement(policy))
        if any(int(opt.state[p]["step"]) != step for p in policy.parameters()):
            raise ValueError("Lost optimizer state")
        if (step in STEPS and not warm) or step == len(steps):
            snapshot = checkpoint(arm, step)
            dump_state(snapshot, policy.state_dict())
            row.update(checkpoint=sha(snapshot), adapter=fingerprint(policy))
        row["step_s"] = timings() - tick
        row["timestamp"] = time.time()
        write(folder / "steps" / f"{step:03d}.json", row)
        dump_state(
            last,
            dict(
                signature=signature, step=step, optimizer=opt.state_dict(), adapter=policy.state_dict()
            ),
        )
        print(
            arm,
            step,
            round(timings() - launch, 1),
            {
                k: round(v, 6) if isinstance(v, float) else v
                for k, v in row.items()
                if k not in {"arm", "step", "prompts", "domains", "rollout", "adapter"}
            },
            flush=True,
        )
    ledger = [
        json.loads((folder / "steps" / f"{s:03d}.json").read_text()) for s in range(1, len(steps) + 1)
    ]
    if order != digest([r["prompts"] for r in ledger]):
        raise ValueError("Different realized prompt order")
    write(
        folder / "complete.json",
        dict(
            signature=signature,
            steps=digest(ledger),
            adapter=fingerprint(policy),
            checkpoint=sha(checkpoint(arm, len(steps))),
        ),
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("arm", choices=("warm", *ARMS))
    arm = parser.parse_args().arm
    folder = run_dir(arm)
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / "run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        execute(arm)


if __name__ == "__main__":
    main()
