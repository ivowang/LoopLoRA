"""Score the prescribed checkpoints and independently reproduce their decoded text."""

from argparse import ArgumentParser
from contextlib import ExitStack
import gc
import gzip
import json
import time
from types import SimpleNamespace

from experiments.ouro_crg_full_sft.common import (
    CONTEXT, atomic, digest, environment, lock, log, read, sha, verify_model, write,
)
from .prefix import initial_sources, is_initial, manifest_for
from .protocol import (
    ARMS, CAPS, CONFIG, DEPTH, GRID, HERE, MIX, SEED, TASKS, identity, inputs, jobs, locations,
    method, require, run, signature, source,
)


def decoder(env, original=False):
    code = source([
        HERE/"evaluate.py", HERE.parent/"ouro_peft_order/replay.py",
        HERE.parent/"ouro_e1_order/evaluate.py", HERE.parent/"ouro_crg_full_sft/decode.py",
    ])
    return digest([identity(env, original), initial_sources(code) if original else code])


def prepare(arm, budget, step, env, replay):
    import torch
    from experiments.ouro_crg_full_sft.model import load
    from experiments.ouro_peft_order.replay import merge
    from experiments.ouro_peft_order.train import hashes
    from looplora.training import AdapterBank, METHODS

    rec, path, _, _ = locations(arm, step)
    info, manifest = read(rec), manifest_for(run(), arm, step)
    require(not is_initial(manifest), "Published answers must be retained with their original decoder")
    n = 1 if arm == MIX else len(TASKS)
    key = sha(path)
    require((info["arm"], info["examples"], info["step"], info["sha256"], len(info["branches"])) ==
            (arm, budget, step, key, n) and
            info["signature"] == manifest["signature"] == signature(arm, identity(env)), "Wrong checkpoint")
    state = torch.load(path, weights_only=True, map_location="cpu")
    require(hashes(state) == info["branches"], "Wrong adapters")
    torch.manual_seed(SEED)
    backend = load(DEPTH)
    if replay:
        # A separate fresh base, FP32 B@A added directly to all 48 Q/V weights.
        merge(backend, state, n)
    else:
        bank = AdapterBank(backend, METHODS[method(arm)], DEPTH, 2.)
        if arm != MIX:
            for parts in state.values():
                parts["all"]["history"] = []
        bank.restore(state)
        bank.set_folded(True)
        require(set(state) == set(bank.layers) and all(layer._merged_base is not None
                for layer in bank.layers.values()), "Unmerged adapter")
    backend.model.eval()
    require(not any(p.requires_grad for p in backend.model.parameters()), "Unfrozen parameter")
    return backend, key


def regenerate(backend, task, rows, output):
    from looplora.run import EVAL_TOKENS, generate_batched
    require(CAPS[task] == EVAL_TOKENS[task] and len(rows) == 256, "Replay policy mismatch")
    cfg = SimpleNamespace(max_new_tokens=0, max_length=CONTEXT, eval_cache_gib=0.,
                          eval_batch=CONFIG["eval_batch"], device="cuda")
    texts = generate_batched(backend, rows, cfg, DEPTH, task)
    require(len(texts) == len(rows), "Missing replay texts")
    with atomic(output) as tmp:
        tmp.write_bytes(gzip.compress(json.dumps(texts, ensure_ascii=False).encode(), mtime=0))
    return dict(count=len(texts), texts=digest(texts), ids_sha256=digest([r["id"] for r in rows]),
                sha256=sha(output))


def score_point(job, data, env, replay, tasks):
    import torch
    from experiments.ouro_crg_full_sft.decode import EVAL_BATCH
    from experiments.ouro_e1_order.evaluate import decode_task

    arm, budget, step = job
    rec, _, dev, _ = locations(arm, step)
    require(EVAL_BATCH == CONFIG["eval_batch"], "Evaluation batch changed")
    kind = "replay" if replay else "dev"
    folder = run()/kind/arm/f"{step:04}"
    require(replay or folder == dev, "Dev path mismatch")
    original = is_initial(manifest_for(run(), arm, step))
    source_id, version = read(rec)["sha256"], decoder(env, original)
    backend = None
    for t in tasks:
        point, output = folder/f"{t}.json", folder/f"{t}.jsonl.gz"
        if replay:
            output = folder/f"{t}.json.gz"
        details = dict(arm=arm, examples=budget, step=step, task=t, kind=kind,
                       checkpoint=source_id, decoder=version)
        with ExitStack() as stack:
            try:
                stack.enter_context(lock(run()/"locks"/f"{kind}-{arm}-{step}-{t}"))
            except BlockingIOError:
                continue
            if point.exists():
                info = read(point)
                require(info["source"] == details and sha(output) == info["metrics"]["sha256"],
                        f"Stale evaluation: {point}")
                continue
            if backend is None:
                backend, key = prepare(arm, budget, step, env, replay)
                require(key == source_id, "Changed checkpoint")
            torch.cuda.reset_peak_memory_stats()
            start = time.monotonic()
            log("decoding", **details)
            stats = (regenerate if replay else decode_task)(backend, t, data[t], output)
            seconds = time.monotonic()-start
            write(point, dict(source=details, metrics=stats, environment=env, seconds=seconds,
                              peak_bytes=torch.cuda.max_memory_allocated()))
            log("scored", arm=arm, examples=budget, kind=kind, task=t, seconds=round(seconds, 2),
                correct=stats.get("correct"), peak_mib=torch.cuda.max_memory_allocated()//2**20)
            torch.cuda.empty_cache()


def main():
    import torch
    cli = ArgumentParser()
    cli.add_argument("--replay", action="store_true", help="Use a fresh merge and run.generate_batched")
    cli.add_argument("--available", action="store_true", help="Skip checkpoints not yet written")
    cli.add_argument("--arm", choices=ARMS)
    cli.add_argument("--budget", type=int, choices=GRID)
    cli.add_argument("--tasks", nargs="+", choices=TASKS)
    cli.add_argument("--shared", action="store_true", help="Reserve at least 27 percent for another job")
    args = cli.parse_args()
    selected = [(a, b, s) for a, b, s in jobs() if (not args.arm or a == args.arm)
                and (not args.budget or b == args.budget)]
    require(selected, "No requested grid point")
    if args.shared:
        torch.cuda.set_per_process_memory_fraction(.73)
    verify_model()
    data, env = inputs("dev"), environment()
    for job in selected:
        if args.available and not locations(job[0], job[2])[0].exists():
            continue
        score_point(job, data, env, args.replay, args.tasks or TASKS)
        gc.collect()
        torch.cuda.empty_cache()
    log("worker_complete", replay=args.replay)


if __name__ == "__main__":
    main()
