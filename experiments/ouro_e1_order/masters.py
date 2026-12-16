"""Verify the saved FP32 recovery state without doing any additional updates."""

from argparse import ArgumentParser
import os
from pathlib import Path
from tempfile import TemporaryDirectory

from experiments.ouro_crg_full_sft.common import ACTIVE, GATES, read, sha, snapshot, verify_model, write
from .protocol import ARMS, CONFIG, require


def check(arm, scratch):
    import torch
    from safetensors import safe_open
    from experiments.ouro_crg_full_sft.model import save_state

    store = Path(os.environ["E1_STORE"])
    run = Path(os.environ["E1_RUN"])
    full = torch.load(store/"recovery"/f"{arm}.pt", mmap=True, map_location="cpu", weights_only=True)
    step = full["global_step"]
    require(step == 2400 and full["arm"] == arm, "Wrong recovery point")
    receipt = read(run/"train"/arm/f"{step:04}.json")
    require(full["identity"] == receipt["version"] and
            full["parent"] == receipt["model_sha256"], "Wrong parent")
    end = store/"final"/f"{arm}.safetensors"
    final_hash = sha(end)
    require(final_hash == read(run/"train"/arm/"3000.json")["model_sha256"], "Final model")
    params = full["master"]
    optimizer = full["adamw"]
    group, = optimizer["param_groups"]
    require(group["lr"] == CONFIG["rate"] and list(group["betas"]) == CONFIG["betas"]
            and group["eps"] == CONFIG["eps"] and group["weight_decay"] == 0
            and group["fused"] and group["params"] == list(range(267)), "Recovery optimizer")
    require(len(optimizer["state"]) == len(params) == 267, "Recovery size")
    state, exact, rounded, last = {}, [], [], []
    with safe_open(snapshot()/"model.safetensors", "pt") as base, safe_open(end, "pt") as final:
        require(set(base.keys()) == set(params).union(GATES), "Recovery keys")
        require(sum(v.numel() for v in params.values()) == ACTIVE, "Recovery parameter count")
        for i, (name, value) in enumerate(params.items()):
            opt = optimizer["state"][i]
            original = base.get_tensor(name)
            require(value.dtype == torch.float32 and value.shape == original.shape and
                    torch.isfinite(value).all().item(), f"Master tensor: {name}")
            require(int(opt["step"].item()) == step, f"AdamW step: {name}")
            for field in ("exp_avg", "exp_avg_sq"):
                require(opt[field].dtype == torch.float32 and opt[field].shape == value.shape,
                        f"Moment shape: {name}")
            state[name] = value.bfloat16()
            if torch.equal(value, original.float()):
                exact.append(name)
            if torch.equal(state[name], original):
                rounded.append(name)
            if torch.equal(final.get_tensor(name), original):
                last.append(name)
        for name in GATES:
            state[name] = base.get_tensor(name)
        with TemporaryDirectory(dir=scratch) as folder:
            regenerated = save_state(state, Path(folder)/"restored.safetensors")
    require(regenerated == receipt["model_sha256"], "Recovery does not reproduce observed weights")
    return dict(arm=arm, step=step, checkpoint_sha256=regenerated, final_sha256=final_hash,
                master_tensors=len(params), master_parameters=ACTIVE, adamw_state_count=267,
                fp32_unchanged=exact, bf16_unchanged_at_recovery=rounded,
                bf16_unchanged_at_end=last)


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("arm", choices=ARMS)
    cli.add_argument("--scratch", type=Path, required=True)
    cli.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()
    verify_model()
    report = check(args.arm, args.scratch)
    write(args.out, report)
    print(args.arm, report["step"], len(report["fp32_unchanged"]), len(report["bf16_unchanged_at_end"]))
