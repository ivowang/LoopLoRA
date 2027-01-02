"""Use the existing BF16 per-loop probe on strictly held-out permutations."""

import argparse
import fcntl
from pathlib import Path
import os
import time
import numpy as np
import torch

from experiments.posttraining.audit import require, tokenizer
from experiments.posttraining.common import digest, sha, write, verified_corpus
from experiments.posttraining.decode import prompt_ids
from experiments.posttraining.decode_check import tensor_sha
from experiments.posttraining.policy import Policy
from experiments.posttraining.records import read
from experiments.posttraining.train import read_state, fingerprint
from experiments.order_scale.train import warm_path
from . import probe, permutation, inputs
from .design import K, N_CAL, N_TEST, choose, pack, offsets
from .inputs import CAP, target, save_array, flattened

PANEL = "held-out"
SHAPE = (4, N_TEST, permutation.COUNT, K)


def version():
    return dict(
        source=digest(
            [
                sha(Path(__file__)),
                sha(Path(permutation.__file__)),
                inputs.data_version("shift"),
            ]
        ),
        source_manifest=sha(target() / "shift" / "cache.json"),
        shape=list(SHAPE),
    )


def check_ids(ids, off, letters):
    require(
        ids.dtype == np.int32
        and ids.ndim == 1
        and ids.min() >= 0
        and off.shape == (N_TEST * permutation.COUNT + 1,)
        and off[-1] == len(ids)
        and np.array_equal(letters, inputs.get("shift")[2]),
        "Invalid permutation prompt cache",
    )
    require(
        sum(len(b) for b in pack(off, CAP)) == N_TEST * permutation.COUNT,
        "Incomplete permutation batches",
    )
    return inputs.signature(ids, off, letters)


def build():
    require(
        os.environ.get("CUDA_VISIBLE_DEVICES") == "", "Use CPU for input preparation"
    )
    tok = tokenizer()
    flat, old, letters = inputs.get("shift")
    raw, sel = inputs.selected()
    require(
        read(target() / "shift" / "cache.json")["selection"] == digest(sel),
        "The selection has changed",
    )
    seqs = []
    order = []
    for i in range(N_CAL, N_CAL + N_TEST):
        row = raw[sel[i]]
        existing = flattened(flat, old, np.arange(i * K, (i + 1) * K))
        seqs.extend(
            permutation.encode_new(row, existing, lambda msg: prompt_ids(tok, msg))
        )
        order.append(permutation.permutations(row["question_id"]).tolist())
    ids, off = offsets(seqs)
    cfg = dict(
        **version(),
        selection=digest(sel),
        order=digest(order),
        prompts=check_ids(ids, off, letters),
    )
    d = target() / PANEL
    if (d / "cache.json").is_file():
        require(read(d / "cache.json") == cfg, "Changed input manifest")
        get()
    else:
        save_array(d / "inputs.npz", ids=ids, off=off, letters=letters)
        write(d / "cache.json", cfg)
    print(
        "distinct inputs",
        len(seqs),
        len(ids),
        len(list(pack(off, CAP))),
        max(np.diff(off)),
        cfg["prompts"][:12],
    )


def get():
    d = target() / PANEL
    cfg = read(d / "cache.json")
    require(version().items() <= cfg.items(), "Changed code or panel")
    with np.load(d / "inputs.npz", allow_pickle=False) as raw:
        arrays = tuple(raw[k] for k in ("ids", "off", "letters"))
    require(check_ids(*arrays) == cfg["prompts"], "Changed prompt array")
    return arrays


def settings(key, base_sha):
    ckpt, adapter, qkv = probe.weights(key)
    stamp = probe.settings(PANEL, key, base_sha, adapter, qkv)
    return ckpt, dict(
        **stamp, extension=version(), original=sha(target() / "shift" / (key + ".json"))
    )


def verified(key, base_sha):
    d = target() / PANEL
    a = read(d / (key + ".json"))
    p = d / (key + ".npz")
    _, cfg = settings(key, base_sha)
    require(
        a["settings"] == cfg
        and a["device"] in ("0", "1", "2", "3")
        and a["logits"] == sha(p)
        and a["checks"] == [0, a["batches"] // 2, a["batches"] - 1]
        and a["seconds"] > 0,
        "Stale held-out receipt",
    )
    with np.load(p, allow_pickle=False) as q:
        z = q["z"]
    require(
        z.shape == SHAPE
        and z.dtype == np.float32
        and np.isfinite(z).all()
        and not (z.view(np.uint32) & 0xFFFF).any(),
        "Broken held-out logits",
    )
    return z


def run(policy, initial, base_sha, key, arrays):
    from experiments.peft_replication.ouro import _Norm

    device = probe.approval()
    d = target() / PANEL
    receipt = d / (key + ".json")
    probe.verified("shift", key, base_sha)
    if receipt.is_file():
        verified(key, base_sha)
        print("verified", PANEL, key)
        return
    path, cfg = settings(key, base_sha)
    policy.restore(read_state(path) if path else initial)
    require(
        tensor_sha(policy.effective) == cfg["qkv"]
        and (path is None or fingerprint(policy) == cfg["adapter"]),
        "Changed model or adapter",
    )
    ids, off, letters = arrays
    batches = list(pack(off, CAP))
    checks = [0, len(batches) // 2, len(batches) - 1]
    result = np.full((4, len(off) - 1, K), np.nan, np.float32)
    start = time.monotonic()
    for i, b in enumerate(batches):
        require(np.isnan(result[:, b]).all(), "Repeated held-out prompt")
        result[:, b] = probe.score_batch(
            policy, _Norm, flattened(ids, off, b), letters, check=i in checks
        )
    seconds = time.monotonic() - start
    require(
        np.isfinite(result).all() and tensor_sha(policy.effective) == cfg["qkv"],
        "Missing data or changed model",
    )
    z = result.reshape(SHAPE)
    p = d / (key + ".npz")
    save_array(p, z=z)
    write(
        receipt,
        dict(
            settings=cfg,
            device=device,
            logits=sha(p),
            tokens=len(ids),
            seconds=seconds,
            batches=len(batches),
            checks=checks,
        ),
    )
    require(np.array_equal(verified(key, base_sha), z), "Stored readouts differ")
    print("verified", PANEL, key, round(seconds, 2), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("build", "pilot", "main"))
    cfg = p.parse_args()
    if cfg.mode == "build":
        build()
    else:
        probe.approval()
        require(torch.cuda.device_count() == 1, "Expose exactly one assigned device")
        arrays = get()
        base_sha = verified_corpus()["base_weights"]
        policy = Policy(
            os.environ["BASE_MODEL"], warm=read_state(warm_path()), seed=102
        )
        initial = {k: v.detach().clone() for k, v in policy.state_dict().items()}
        for key in choose([cfg.mode]):
            with (target() / PANEL / (key + ".lock")).open("a") as guard:
                fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
                run(policy, initial, base_sha, key, arrays)
