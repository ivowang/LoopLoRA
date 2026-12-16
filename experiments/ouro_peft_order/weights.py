"""Offline CPU checks of physical factor files, resume state, and calibration token counts."""

from argparse import ArgumentParser
import hashlib
import math

import torch
from tokenizers import Tokenizer

from experiments.ouro_crg_full_sft.common import (
    read, sha, snapshot, verify_model, write,
)
from .protocol import (
    ARMS, LR, SEED, SKETCH, TASKS, calibration, inputs, locations, plans, require, run, store, stride,
)
from .train import ACTIVE, hashes


TARGETS = {f"core.{i}.{p}_proj" for p in ("q", "v") for i in range(24)}


def history(state, count, trace):
    signatures = [hashlib.sha256() for _ in range(count)]
    totals = [0.] * count
    for name in sorted(TARGETS):
        columns = state[name]["all"]["history"]
        require(len(columns) == count, "Missing calibration columns")
        for i, w in enumerate(columns):
            require(w.dtype == torch.float32 and w.shape == (2048, SKETCH)
                    and torch.isfinite(w).all(), "Invalid Fisher memory")
            signatures[i].update(w.contiguous().numpy().tobytes())
            totals[i] += w.double().square().sum().item()
    require(all(math.isclose(x, y, rel_tol=1e-5) for x, y in zip(totals, trace, strict=True)),
            "Fisher factor squared norm vs captured trace")
    return [h.hexdigest() for h in signatures]


def optimizer(state, step):
    group, = state["param_groups"]
    require(group["lr"] == LR and group["betas"] == (.9, .999) and group["eps"] == 1e-8
            and group["weight_decay"] == 0 and group["fused"] and not group["amsgrad"]
            and group["params"] == list(range(96)) and set(state["state"]) == set(group["params"]),
            "Unexpected AdamW parameter group")
    for i, s in state["state"].items():
        require(int(s["step"]) == step and set(s) == {"step", "exp_avg", "exp_avg_sq"},
                "Optimizer step or moments missing")
        for kind in ("exp_avg", "exp_avg_sq"):
            w = s[kind]
            require(w.dtype == torch.float32 and w.shape == ((8, 2048) if i % 2 == 0 else (2048, 8))
                    and torch.isfinite(w).all(), "Optimizer moment")
            if kind == "exp_avg_sq":
                require((w >= 0).all(), "Negative squared moment")


def check(arm, partial, counts):
    n, ours = stride(arm), arm.startswith("o")
    cumulative, latest = [], []
    info = dict(factors_checked=0, backups_checked=0)
    for step in plans()[arm][1]:
        rec, path, _ = locations(arm, step)
        if partial and not rec.exists():
            break
        row = read(rec)
        require(sha(path) == row["sha256"], f"Changed factors {path}")
        factors = torch.load(path, map_location="cpu", weights_only=True)
        require(set(factors) == TARGETS and hashes(factors) == row["branches"], "Factor identity")
        for layer in factors.values():
            require(set(layer["all"]) == {"branches"} and
                    all(set(p) == {"a", "b"} for p in layer["all"]["branches"]),
                    "Inference snapshot contains extraneous state")
        info["factors_checked"] += 1
        if step % n:
            continue
        number = step//n
        backup = store()/"resume"/arm/f"{step:04}.pt"
        require(sha(backup) == row["resume"], f"Changed restart point {backup}")
        saved = torch.load(backup, map_location="cpu", weights_only=True)
        require(saved["signature"] == row["signature"] and saved["step"] == step
                and all(saved[k].dtype == torch.uint8 and saved[k].numel() for k in ("cpu", "cuda"))
                and set(saved["bank"]) == TARGETS and hashes(saved["bank"]) == row["branches"],
                "Restart point differs from inference")
        if ours:
            require(saved["optimizer"] is None and row["calibration"]["tokens"] ==
                    counts[TASKS[number-1]], "Calibration target count")
            cumulative.append(row["calibration"]["captured_trace_sum"])
            columns = history(saved["bank"], number, cumulative)
            require(columns[:-1] == latest, "Past calibration columns changed")
            latest = columns
        else:
            optimizer(saved["optimizer"], step)
        info.update(backups_checked=number, last_step=step, last_sha256=row["sha256"],
                    parameter_count=len(row["branches"])*ACTIVE, memory_sha256=latest)
    return info


def relative_l2(g):
    def vector(arm):
        state = torch.load(locations(arm, g)[1], map_location="cpu", weights_only=True)
        return torch.cat([state[k]["all"]["branches"][0][p].flatten().double()
                          for k in sorted(TARGETS) for p in ("a", "b")])
    a, b = vector("m1"), vector("m3")
    return dict(step=g, unequal=int((a != b).sum()), count=a.numel(),
                relative_l2=float((a-b).norm()/b.norm()))


def validate(partial=False):
    torch.set_num_threads(2)
    verify_model()
    tok = Tokenizer.from_file(str(snapshot()/"tokenizer.json"))
    counts = {t: sum(1+len(tok.encode(r["target"], add_special_tokens=False).ids)
                     for r in records) for t, records in calibration(inputs("train")).items()}
    require(sum(counts.values()) == 23348, "Calibration training examples")
    result = dict(seed=SEED, calibration_tokens=counts, arms={})
    for arm in ARMS:
        result["arms"][arm] = check(arm, partial, counts)
    result["mixed_common_prefix"] = [relative_l2(g) for g in (300, 600, 900)
                                     if not partial or all(locations(m, g)[0].is_file() for m in ("m1", "m3"))]
    return result


if __name__ == "__main__":
    cli = ArgumentParser()
    cli.add_argument("--partial", action="store_true")
    args = cli.parse_args()
    results = validate(args.partial)
    if not args.partial:
        write(run()/"weights.json", results)
    print({a: (r["factors_checked"], r["backups_checked"]) for a, r in results["arms"].items()})
    print(results["mixed_common_prefix"])
