"""Native d=4 greedy dev scoring. One atomic receipt per snapshot and task."""

from argparse import ArgumentParser
from contextlib import contextmanager, ExitStack
import time

import torch

from experiments.ouro_crg_full_sft.common import (
    WEIGHT_SHA, digest, environment, lock, log, read, sha, verify_model, write,
)
from experiments.ouro_crg_full_sft.decode import EVAL_BATCH
from experiments.ouro_crg_full_sft.model import load
from experiments.ouro_e1_order.evaluate import decode_task
from looplora.training import AdapterBank, METHODS
from .protocol import (
    CONFIG, DEPTH, HERE, SEED, identity, inputs, jobs, locations, method, require,
    plans, run, source, stride,
)
from .train import hashes


def decoder_id(env):
    return digest([identity(env), source([HERE/"evaluate.py",
                   HERE.parent/"ouro_e1_order/evaluate.py",
                   HERE.parent/"ouro_crg_full_sft/decode.py"])])


def checkpoint(arm, step):
    if arm == "base":
        require(step == 0, "Bad base step")
        return WEIGHT_SHA, None
    rec, path, _ = locations(arm, step)
    row = read(rec)
    manifest = read(rec.parent/"manifest.json")
    _, points = plans()[arm]
    require(row["signature"] == manifest["signature"] and row["tasks"] == list(points[step])
            and len(row["branches"]) == (1+(step-1)//stride(arm) if arm[0] == "o" else 1)
            and (row["arm"], row["step"], row["sha256"]) == (arm, step, sha(path)),
            f"Changed PEFT checkpoint: {arm} {step}")
    state = torch.load(path, weights_only=True, map_location="cpu")
    require(hashes(state) == row["branches"], "Incorrect factors")
    return row["sha256"], state


@contextmanager
def adapted(backend, arm, step):
    """Fold from the untouched base; always detach all wrappers on exit."""
    key, state = checkpoint(arm, step)
    if state is None:
        yield key
        return
    targets = list(backend.targets())
    originals = [getattr(t.parent, t.attribute) for t in targets]
    versions = [layer.weight._version for layer in originals]
    bank = None
    try:
        bank = AdapterBank(backend, METHODS[method(arm)], DEPTH, 2.)
        if bank.method.uses_shared_fisher:
            for parts in state.values():
                parts["all"]["history"] = []
        bank.restore(state)
        bank.set_folded(True)
        backend.model.eval()
        require(all(layer._merged_base is not None for layer in bank.layers.values())
                and not any(p.requires_grad for p in backend.model.parameters()), "Fold failed")
        yield key
    finally:
        for t, layer in zip(targets, originals, strict=True):
            setattr(t.parent, t.attribute, layer)
        if bank is not None:
            # The bound read_step callback on every wrapper points back to
            # the bank. Break the cycle before allocating the next merged Q/V.
            bank.layers.clear()
        require(versions == [layer.weight._version for layer in originals], "Changed backbone")


def completed(point, output, rec, version, arm, g, task):
    if not point.exists():
        return False
    saved = read(point)
    expected = read(rec)["sha256"] if g else WEIGHT_SHA
    require((saved["arm"], saved["step"], saved["task"], saved["decoder"], saved["source"])
            == (arm, g, task, version, expected) and saved["metrics"]["sha256"] == sha(output),
            f"Stale dev point: {point}")
    return True


def order():
    # Prioritize fixed endpoints and the common base. Assign costly cells first.
    for arm, g, names in sorted(jobs(), key=lambda x: (
            x[0] != "base" and x[1] != stride(x[0])*10, x[1], x[0])):
        for task in sorted(names, key=CONFIG["caps"].get, reverse=True):
            yield arm, g, task


def worker(shared=False, available=False, base_only=False):
    verify_model()
    env = environment()
    version = decoder_id(env)
    require(EVAL_BATCH == CONFIG["eval_batch"], "Wrong decode batch")
    write(run()/"workers"/f"{version}-{env['gpu_uuid']}.json", dict(decoder=version, environment=env))
    torch.manual_seed(SEED)
    data = inputs("dev")
    backend = load(DEPTH)
    todo = [(a, g, t) for a, g, t in order() if (not base_only or a == "base")]
    with ExitStack() as model:
        current = None
        while todo:
            progress = False
            for job in todo.copy():
                arm, g, t = job
                rec, _, dest = locations(arm, g)
                point, output = dest/f"{t}.json", dest/f"{t}.jsonl.gz"
                if completed(point, output, rec, version, arm, g, t):
                    todo.remove(job)
                    continue
                # Memory headroom while a trainer shares the GPU. This leaves
                # one task for dedicated workers, keeping its batch size fixed.
                if shared and t == "string_manipulation":
                    continue
                if g and not rec.exists():
                    continue
                with ExitStack() as cell:
                    try:
                        cell.enter_context(lock(run()/"locks"/f"{arm}-{g}-{t}"))
                    except BlockingIOError:
                        continue
                    if completed(point, output, rec, version, arm, g, t):
                        todo.remove(job)
                        continue
                    if current != (arm, g):
                        model.close()
                        weight = model.enter_context(adapted(backend, arm, g))
                        current = arm, g
                    torch.cuda.reset_peak_memory_stats()
                    start = time.monotonic()
                    log("decoding", arm=arm, step=g, task=t)
                    stats = decode_task(backend, t, data[t], output)
                    seconds = time.monotonic()-start
                    write(point, dict(arm=arm, step=g, task=t, source=weight, metrics=stats,
                                      decoder=version, gpu=env["gpu_uuid"], seconds=seconds,
                                      peak_bytes=torch.cuda.max_memory_allocated()))
                    log("scored", arm=arm, step=g, task=t, seconds=round(seconds, 2))
                    if shared:
                        torch.cuda.empty_cache()
                    todo.remove(job)
                    progress = True
                    break
            if not progress and todo:
                if available or (shared and all(t == "string_manipulation" for a, g, t in todo)):
                    break
                time.sleep(4)
    log("worker_end", remaining=len(todo), shared=shared, available=available)


if __name__ == "__main__":
    cli = ArgumentParser()
    cli.add_argument("--available", action="store_true", help="Drain only unlocked, ready cells")
    cli.add_argument("--shared", action="store_true", help="Leave the largest task for a solo GPU")
    cli.add_argument("--base-only", action="store_true")
    args = cli.parse_args()
    worker(args.shared, args.available, args.base_only)
