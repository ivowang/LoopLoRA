"""Independently materialize each final Q/V weight and re-decode through run.py."""

from argparse import ArgumentParser
import gc
from pathlib import Path
from types import SimpleNamespace

from experiments.ouro_crg_full_sft.common import (
    CONTEXT, digest, environment, lock, log, read, sha, verify_model, write,
)
from .protocol import (
    ARMS, CAPS, CONFIG, DEPTH, RANK, SEED, inputs, locations, require, run, store, stride,
)


def merge(backend, state, count):
    """Bypass AdapterBank, its restore code, and its fold cache."""
    import torch

    seen = set()
    with torch.no_grad():
        for target in backend.targets():
            name = target.name
            layer = getattr(target.parent, target.attribute)
            require(isinstance(layer, torch.nn.Linear) and name not in seen, "Expected a bare Q/V weight")
            seen.add(name)
            pairs = state[name]["all"]["branches"]
            require(len(pairs) == count and all(b["a"].shape[0] == RANK for b in pairs),
                    "Wrong number or rank of updates")
            a = torch.cat([b["a"] for b in pairs], dim=0).to(layer.weight.device)
            b = torch.cat([b["b"] for b in pairs], dim=1).to(layer.weight.device)
            layer.weight.copy_((layer.weight.float() + b @ a).to(layer.weight.dtype))
    require(seen == set(state), "Incomplete Q/V merge")


def replay(arm, data):
    import torch
    from experiments.ouro_crg_full_sft.model import load
    from looplora.run import EVAL_TOKENS, generate_batched

    end = stride(arm)*10
    record, path, _ = locations(arm, end)
    meta = read(record)
    require((meta["arm"], meta["step"], meta["sha256"]) == (arm, end, sha(path)), "Bad final model")
    cfg = SimpleNamespace(max_new_tokens=0, max_length=CONTEXT, eval_cache_gib=0.,
                          eval_batch=CONFIG["eval_batch"], device="cuda")
    # Prior backends register bound forward hooks. Collect their cycles before
    # allocating a fresh base for the next arm in this process.
    gc.collect()
    torch.cuda.empty_cache()
    torch.manual_seed(SEED)
    backend = load(DEPTH)
    merge(backend, torch.load(path, map_location="cpu", weights_only=True), 10 if arm[0] == "o" else 1)
    folder = run()/"replay"/arm
    env, code = environment(), sha(Path(__file__))
    for task, rows in data.items():
        receipt, output = folder/f"{task}.json", store()/"replay"/arm/f"{task}.json"
        require(CAPS[task] == EVAL_TOKENS[task] and len(rows) == 256, "Incorrect reference rows")
        common = dict(arm=arm, step=end, task=task, source=meta["sha256"], code=code, depth=DEPTH,
                      count=len(rows), ids_sha256=digest([row["id"] for row in rows]))
        if receipt.exists():
            saved = read(receipt)
            require(all(saved[k] == v for k, v in common.items()) and
                    saved["texts"] == digest(read(output)), "Stale replay")
            continue
        texts = generate_batched(backend, rows, cfg, DEPTH, task)
        require(len(texts) == len(rows), "Missing decoded text")
        write(output, texts)
        write(receipt, dict(**common, environment=env, texts=digest(texts)))
        log("replayed", arm=arm, step=end, task=task, count=len(texts))


if __name__ == "__main__":
    cli = ArgumentParser()
    cli.add_argument("arms", nargs="+", choices=ARMS)
    args = cli.parse_args()
    verify_model()
    data = inputs("dev")
    for arm in args.arms:
        with lock(run()/"locks"/f"replay-{arm}"):
            replay(arm, data)
