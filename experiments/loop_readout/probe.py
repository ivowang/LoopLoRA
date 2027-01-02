"""Separate logit probe. The main greedy classifier and caches are not modified."""

import argparse
import fcntl
from pathlib import Path
import os
import time
from unittest.mock import patch
import numpy as np
import torch
import torch.nn.functional as F

from experiments.posttraining.audit import require
from experiments.posttraining.common import digest, sha, write, verified_corpus
from experiments.posttraining.decode_check import tensor_sha
from experiments.posttraining.evaluate import parse as pilot_parse, ensure_weights
from experiments.posttraining.formatting import table, one
from experiments.posttraining.policy import Policy
from experiments.posttraining.records import read
from experiments.posttraining.train import checkpoint, read_state, fingerprint
from experiments.order_scale.train import warm_path, code
from experiments.order_scale.design import path
from experiments.order_scale.evaluate import model_settings, parse
from .design import choose, spec, K, pack
from .inputs import get, save_array, target, flattened, CAP


def approval():
    val = os.environ.get("CUDA_VISIBLE_DEVICES")
    require(val in ("0", "1", "2", "3"), "Use one approved physical GPU")
    return val


def weights(key):
    if "@" in key:
        r, t = parse(key)
        w = model_settings(key)
        return path(r, t, "checkpoint"), w["fingerprint"], w["qkv"]
    ref = one(table("folded-weights"), point=key)
    arm, t = pilot_parse(key, "dev", 4)
    w = ensure_weights(arm, t)
    require(
        w["warm"] == ref["warm_sha"]
        and (w["adapter"] or w["warm"]) == ref["checkpoint_sha"],
        "Different pilot weights",
    )
    return (checkpoint(arm, t) if t else None), ref["adapter_sha"], ref["qkv_sha"]


def trace(policy, norm, ids, sizes, positions):
    # Retain only output positions at the four final calls to exactly the same RMSNorm.
    last = []
    original = norm.apply

    def observed(x, w):
        y = original(x, w)
        if w is policy.norm:
            last.append(y.index_select(0, positions))
        return y

    with patch.object(norm, "apply", staticmethod(observed)):
        policy.hidden(ids, sizes, 4)
    require(len(last) == 4, "Four terminal norms required")
    return last


@torch.no_grad()
def score_batch(policy, norm, rows, letters, check=False):
    sizes = list(map(len, rows))
    ids = torch.as_tensor(np.concatenate(rows), device=policy.device, dtype=torch.long)
    pos = torch.as_tensor(np.cumsum(sizes) - 1, device=policy.device, dtype=torch.long)
    allowed = torch.as_tensor(letters, device=policy.device, dtype=torch.long)
    last = trace(policy, norm, ids, sizes, pos)
    values = []
    for d, h in enumerate(last, 1):
        logits = F.linear(h, policy.head).index_select(1, allowed)
        require(logits.dtype == torch.bfloat16, "Head precision changed")
        if check:
            own = policy.hidden(ids, sizes, d).index_select(0, pos)
            require(
                torch.equal(own, h)
                and torch.equal(
                    F.linear(own, policy.head).index_select(1, allowed), logits
                ),
                "Mismatch against an independent native-depth forward",
            )
        values.append(logits)
    return torch.stack(values).float().cpu().numpy()


def validate_result(kind, z):
    require(
        z.shape == spec(kind) and z.dtype == np.float32 and np.isfinite(z).all(),
        "Incomplete readout",
    )
    # BF16 widened to FP32 must have zero low bits.
    require(not (z.view(np.uint32) & 0xFFFF).any(), "Unexpected head rounding")


def settings(kind, key, model, adapter, qkv):
    d = target() / kind
    return dict(
        version=digest([code(), sha(Path(__file__))]),
        key=key,
        panel=kind,
        prompts=sha(d / "cache.json"),
        batch=CAP,
        model=model,
        adapter=adapter,
        qkv=qkv,
    )


def verified(kind, key, base_sha):
    d = target() / kind
    meta = read(d / (key + ".json"))
    _, adapter, qkv = weights(key)
    require(
        settings(kind, key, base_sha, adapter, qkv) == meta["settings"]
        and meta["device"] in ("0", "1", "2", "3"),
        "Wrong checkpoint",
    )
    p = d / (key + ".npz")
    require(meta["logits"] == sha(p) and len(meta["checked"]) == 3, "Changed logits")
    with np.load(p, allow_pickle=False) as data:
        z = data["z"]
    validate_result(kind, z)
    return z


def probe(policy, initial, base_sha, key, kind, arrays):
    d = target() / kind
    receipt = d / (key + ".json")
    if receipt.exists():
        verified(kind, key, base_sha)
        print("verified", kind, key, flush=True)
        return
    device = approval()
    ckpt, adapter, qkv = weights(key)
    policy.restore(read_state(ckpt) if ckpt else initial)
    require(
        (ckpt is None or fingerprint(policy) == adapter)
        and tensor_sha(policy.effective) == qkv,
        "Unmatched folding",
    )
    cfg = settings(kind, key, base_sha, adapter, qkv)
    from experiments.peft_replication.ouro import _Norm

    flat, off, letters = arrays
    plan = list(pack(off, CAP))
    anchors = sorted({0, len(plan) // 2, len(plan) - 1})
    result = np.full((4, len(off) - 1, K), np.nan, np.float32)
    torch.cuda.synchronize()
    start = time.monotonic()
    for i, b in enumerate(plan):
        require(np.isnan(result[:, b]).all(), "Repeated prompts")
        x = score_batch(
            policy, _Norm, flattened(flat, off, b), letters, check=i in anchors
        )
        result[:, b] = x
        if i == 0 or (i + 1) % 128 == 0:
            print(
                "probe",
                kind,
                key,
                i + 1,
                len(plan),
                round(time.monotonic() - start, 2),
                flush=True,
            )
    elapsed = time.monotonic() - start
    require(tensor_sha(policy.effective) == qkv, "Changed QKV")
    z = result.reshape(spec(kind))
    validate_result(kind, z)
    p = d / (key + ".npz")
    save_array(p, z=z)
    write(
        receipt,
        dict(
            settings=cfg,
            logits=sha(p),
            checked=anchors,
            batches=len(plan),
            device=device,
            tokens=len(flat),
            seconds=elapsed,
        ),
    )
    require(np.array_equal(verified(kind, key, base_sha), z), "Changed local file")
    print(
        "complete",
        kind,
        key,
        len(flat),
        round(elapsed, 2),
        round(len(flat) / elapsed),
        flush=True,
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("panel", choices=("shift", "cross"))
    parser.add_argument("keys", nargs="+")
    args = parser.parse_args()
    names = choose(args.keys)
    approval()
    arrays = get(args.panel)
    base_sha = verified_corpus()["base_weights"]
    policy = Policy(os.environ["BASE_MODEL"], warm=read_state(warm_path()), seed=102)
    initial = {k: v.detach().clone() for k, v in policy.state_dict().items()}
    for key in names:
        with (target() / args.panel / (key + ".lock")).open("a") as guard:
            fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
            probe(policy, initial, base_sha, key, args.panel, arrays)


if __name__ == "__main__":
    main()
