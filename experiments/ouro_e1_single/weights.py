"""Validate both full-precision optimizers, their saved weights and exact BF16 casts on CPU."""

from argparse import ArgumentParser
from pathlib import Path

from experiments.ouro_crg_full_sft.common import (
    ACTIVE, GATES, PARAMS, WEIGHT_SHA, read, sha, snapshot, verify_model, write,
)
from .protocol import ARMS, CONFIG, END, locations, require, store


def inspect(arm):
    import torch
    from safetensors import safe_open

    verify_model()
    receipt, path, _ = locations(arm, END)
    meta = read(receipt)
    expected = meta["model_sha256"]
    require(expected == sha(path) != WEIGHT_SHA, "Final model digest")
    recovery = store()/"recovery"/f"{arm}.pt"
    full = torch.load(recovery, map_location="cpu", weights_only=True)
    require((full["global_step"], full["arm"], full["identity"], full["parent"]) ==
            (END, arm, meta["version"], expected), "Endpoint optimizer is unrelated")
    params, optimizer = full["master"], full["adamw"]
    group, = optimizer["param_groups"]
    require(group["lr"] == CONFIG["rate"] and list(group["betas"]) == CONFIG["betas"]
            and group["eps"] == CONFIG["eps"] and group["weight_decay"] == 0
            and group["fused"] and group["params"] == list(range(267)), "AdamW config")
    require(len(optimizer["state"]) == len(params) == 267, "Recovery state count")
    require(sum(v.numel() for v in params.values()) == ACTIVE, "FP32 master size")
    fp32_same, bf16_same = [], []
    with safe_open(snapshot()/"model.safetensors", "pt") as base, safe_open(path, "pt") as end:
        require(set(base.keys()) == set(params).union(GATES) == set(end.keys()), "Model keys")
        for name in end.keys():
            original, final = base.get_tensor(name), end.get_tensor(name)
            require(final.dtype == original.dtype == torch.bfloat16 and original.shape == final.shape
                    and torch.isfinite(final).all().item(), f"Invalid BF16 {name}")
            if name in GATES:
                require(torch.equal(original.view(torch.int16), final.view(torch.int16)), "Gate")
            elif torch.equal(original, final):
                bf16_same.append(name)
        for i, (name, value) in enumerate(params.items()):
            opt = optimizer["state"][i]
            orig = base.get_tensor(name)
            require(value.dtype == torch.float32 and value.shape == orig.shape
                    and torch.isfinite(value).all().item(), f"Invalid master {name}")
            require(torch.equal(value.bfloat16().view(torch.int16),
                                end.get_tensor(name).view(torch.int16)), f"BF16 mismatch {name}")
            if torch.equal(value, orig.float()):
                fp32_same.append(name)
            require(opt["step"].item() == END, f"Lost AdamW state {name}")
            for key in ("exp_avg", "exp_avg_sq"):
                m = opt[key]
                require(m.shape == value.shape and m.dtype == torch.float32
                        and torch.isfinite(m).all().item(), f"Invalid moment {name}/{key}")
            require(opt["exp_avg_sq"].min().item() >= 0, "Negative second moment")
    return dict(arm=arm, step=END, model_sha256=expected, model_bytes=path.stat().st_size,
                recovery_bytes=recovery.stat().st_size, master_tensors=len(params),
                active_parameters=ACTIVE, bf16_parameters=PARAMS, finite=True, synced=True,
                moments=2*len(optimizer["state"]), exact_gates=list(GATES),
                unchanged_fp32=sorted(fp32_same), unchanged_bf16=sorted(bf16_same))


def validate(info, arm, expected):
    require((info["arm"], info["step"], info["model_sha256"]) == (arm, END, expected),
            "Model origin")
    require(info["model_bytes"] > 2*PARAMS and info["recovery_bytes"] > 12*ACTIVE
            and info["active_parameters"] == ACTIVE and info["bf16_parameters"] == PARAMS
            and info["master_tensors"] == 267 and info["moments"] == 534
            and info["finite"] is True and info["synced"] is True and info["exact_gates"] == list(GATES)
            and set(info["unchanged_fp32"]).issubset(info["unchanged_bf16"])
            and len(info["unchanged_bf16"]) < 267, "Invalid weight checks")


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("arm", choices=ARMS)
    cli.add_argument("out", type=Path)
    args = cli.parse_args()
    proof = inspect(args.arm)
    validate(proof, args.arm, read(locations(args.arm, END)[0])["model_sha256"])
    write(args.out, proof)
    print(args.arm, "same as base after training", len(proof["unchanged_fp32"]), "FP32",
          len(proof["unchanged_bf16"]), "BF16", proof["model_sha256"])
