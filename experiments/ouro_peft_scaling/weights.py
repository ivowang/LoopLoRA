"""Read every physical checkpoint and restart file on CPU, including Fisher memory."""

from argparse import ArgumentParser
import hashlib
import math

import torch

from experiments.ouro_crg_full_sft.common import read, sha, verify_model, write
from experiments.ouro_peft_order.train import ACTIVE, hashes
from experiments.ouro_peft_order.weights import TARGETS, history, optimizer
from .budget import load_lengths, tokenize
from .continuity import moments, tensor_key
from .prefix import is_initial
from .protocol import (
    ARMS, BOUNDARY, MIX, TASKS, calibration, locations, marks, require, run, store,
)


def check_svd(path, entry):
    """Check the FP32 result against independent FP64 Gram eigenvalues."""
    require(sha(path) == entry["sha256"], "Modified SVD record")
    state = torch.load(path, map_location="cpu", weights_only=True)
    x, y = state["input"], state["output"]
    require(x.dtype == y.dtype == torch.float32 and
            hashlib.sha256(x.contiguous().numpy().tobytes()).hexdigest() == entry["input_sha256"],
            "Wrong SVD evidence")
    require(list(x.shape) == entry["shape"] and list(y.shape) == [entry["rank"], x.shape[-1]],
            "Wrong SVD sketch dimensions")
    scale = float(x.abs().max()) or 1.
    require(scale == entry["scale"], "Sketch scale")
    x, y = x.double()/scale, y.double()/scale
    # ||X.T X - Y.T Y||_F^2 calculated with small matrices for a short, wide X.
    gram = x @ x.T
    values = torch.linalg.eigvalsh(gram)
    tail = values[:-len(y)].square().sum()
    actual = gram.square().sum() + (y @ y.T).square().sum() - 2*(x @ y.T).square().sum()
    relative_error = float((actual-tail).abs()/gram.square().sum().clamp_min(1.))
    require(relative_error < 1e-8 and math.isclose(float(y.square().sum()) * scale**2,
            entry["retained"], rel_tol=1e-5), "Suboptimal recovered Fisher approximation")
    return dict(sha256=entry["sha256"], relative_squared_error_gap=relative_error)


def inspect(arm, lengths, partial=False):
    memory, traces, checked, svd = [], [], [], []
    continuity = None
    for i, step in enumerate(marks(arm), 1):
        rec, path, _, backup = locations(arm, step)
        if partial and not rec.exists():
            break
        info = read(rec)
        require((sha(path), sha(backup)) == (info["sha256"], info["resume"]), f"Hash mismatch {arm} {step}")
        state = torch.load(path, weights_only=True, map_location="cpu")
        saved = torch.load(backup, weights_only=True, map_location="cpu")
        require(set(state) == set(saved["bank"]) == TARGETS and
                hashes(state) == info["branches"] == hashes(saved["bank"]), "Q/V mismatch")
        require(saved["step"] == step and saved["signature"] == info["signature"] and
                all(saved[k].dtype == torch.uint8 and saved[k].numel() for k in ("cpu", "cuda")),
                "Invalid restart information")
        for item in state.values():
            require(set(item["all"]) == {"branches"} and
                    all(set(p) == {"a", "b"} and torch.count_nonzero(p["b"]) > 0
                        for p in item["all"]["branches"]), "Empty or unexpected adapter")
        if arm == MIX:
            optimizer(saved["optimizer"], step)
            if step == BOUNDARY and is_initial(read(rec.parent/"manifest.json")):
                continuity = dict(optimizer=moments(saved["optimizer"]),
                                  rng=[tensor_key(saved[k]) for k in ("cpu", "cuda")])
                if not partial or (run()/"continuity.json").exists():
                    replay = read(run()/"continuity.json")
                    require(all(replay[k] == v for k, v in continuity.items()),
                            "Mixed optimizer or RNG does not match replay")
            require(len(info["branches"]) == 1 and all(
                torch.count_nonzero(s[k]) > 0 for s in saved["optimizer"]["state"].values()
                for k in ("exp_avg", "exp_avg_sq")), "Missing mixed optimizer state")
        else:
            t = TASKS[i-1]
            cal = info["calibration"]
            nt = sum(lengths[t][j][1] for j in calibration(arm, t))
            require(len(info["branches"]) == i and saved["optimizer"] is None and cal["tokens"] == nt,
                    "Invalid serial checkpoint")
            for entry in cal.get("numerics", {}).get("retries", []):
                file = store()/"numerics"/arm/entry["file"]
                svd.append(check_svd(file, entry))
            traces.append(cal["captured_trace_sum"])
            new = history(saved["bank"], i, traces)
            require(new[:-1] == memory, "Altered Fisher memory")
            memory = new
        checked.append(dict(step=step, sha256=info["sha256"], resume=info["resume"],
                            parameters=len(info["branches"])*ACTIVE))
    result = dict(files=checked, memory_sha256=memory, svd=svd)
    if continuity:
        result["continuity"] = continuity
    return result


if __name__ == "__main__":
    cli = ArgumentParser()
    cli.add_argument("--partial", action="store_true")
    args = cli.parse_args()
    verify_model()
    lengths = load_lengths(run())
    require(lengths == {t: r["lengths"] for t, r in tokenize()["tasks"].items()},
            "Original tokenizer disagrees")
    result = {}
    for arm in ARMS:
        result[arm] = inspect(arm, lengths, args.partial)
        print(arm, len(result[arm]["files"]), "snapshots and restart states verified")
    if not args.partial:
        write(run()/"weights.json", result)
