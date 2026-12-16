"""Read every physical checkpoint and restart file on CPU, including Fisher memory."""

from argparse import ArgumentParser
import torch

from experiments.ouro_crg_full_sft.common import read, sha, verify_model, write
from experiments.ouro_peft_order.train import ACTIVE, hashes
from experiments.ouro_peft_order.weights import TARGETS, history, optimizer
from .budget import load_lengths, tokenize
from .protocol import (
    ARMS, MIX, TASKS, calibration, locations, marks, require, run,
)


def inspect(arm, lengths, partial=False):
    memory, traces, checked = [], [], []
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
            require(len(info["branches"]) == 1 and all(
                torch.count_nonzero(s[k]) > 0 for s in saved["optimizer"]["state"].values()
                for k in ("exp_avg", "exp_avg_sq")), "Missing mixed optimizer state")
        else:
            t = TASKS[i-1]
            cal = info["calibration"]
            nt = sum(lengths[t][j][1] for j in calibration(arm, t))
            require(len(info["branches"]) == i and saved["optimizer"] is None and cal["tokens"] == nt,
                    "Invalid serial checkpoint")
            traces.append(cal["captured_trace_sum"])
            new = history(saved["bank"], i, traces)
            require(new[:-1] == memory, "Altered Fisher memory")
            memory = new
        checked.append(dict(step=step, sha256=info["sha256"], resume=info["resume"],
                            parameters=len(info["branches"])*ACTIVE))
    return dict(files=checked, memory_sha256=memory)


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
