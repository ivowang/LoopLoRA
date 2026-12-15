"""Extra real-model control for BPTT and tensorwise FP32 restoration, isolated from training."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from safetensors import safe_open

from .common import (DEPTHS, TASKS, environment, log, rows, sha, verify_data, verify_model, write)
from .model import FullSFT, encoded, save_state


def verify(root, depth, scratch):
    verify_data(root)
    verify_model()
    torch.manual_seed(11)
    sft = FullSFT(depth)
    sft.begin(5e-6)
    batch = encoded(sft.backend.tokenizer, rows(root, TASKS[2], "train")[:16])
    exits = []

    def remember(_module, _inputs, output):
        output.retain_grad()
        exits.append(output)

    with sft.model.model.norm.register_forward_hook(remember):
        loss, norm, audit = sft.step(batch, audit=True)
    sft.end()
    if len(exits) != depth or any(x.grad is None for x in exits):
        raise ValueError("Truncated backward pass at a recurrent output")
    grads = torch.stack([v.grad.float().norm() for v in exits])
    if not (torch.isfinite(grads) & (grads > 0)).all():
        raise ValueError("Invalid gradient at a recurrent output")
    del exits
    scratch.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=scratch) as tmp:
        path = Path(tmp)/"probe.safetensors"
        fingerprint = save_state(sft.master, path)
        with safe_open(path, framework="pt", device="cpu") as file, torch.no_grad():
            for name, value in sft.master.items():
                if not torch.equal(value.cpu(), file.get_tensor(name)):
                    raise ValueError("Saved master tensor differs")
                value.zero_()
            sft.sync()
            sft.restore(path)
            for name, value in sft.master.items():
                if not torch.equal(value.cpu(), file.get_tensor(name)):
                    raise ValueError("Restored master tensor differs")
                if not torch.equal(value.bfloat16(), sft.params[name]):
                    raise ValueError("Restored BF16 copy differs")
        if sha(path) != fingerprint:
            raise ValueError("Modified master file")
    item = dict(depth=depth, gradients_by_round=grads.tolist(), loss=loss, norm=norm, audit=audit,
                fp32_restored=len(sft.master), bf16_synced=len(sft.params),
                master_sha256=fingerprint, environment=environment())
    write(root/"preflight"/f"bptt-d{depth}.json", item)
    log("bptt_validated", depth=depth, grads=grads.tolist(), restored=len(sft.master))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("depth", type=int, choices=DEPTHS)
    cli.add_argument("--scratch", type=Path, required=True)
    args = cli.parse_args()
    verify(args.root, args.depth, args.scratch)
