"""Exact mid-run recovery. A BF16 evaluation snapshot cannot resume training."""

from pathlib import Path
import random
from tempfile import TemporaryDirectory

import torch

from experiments.ouro_crg_full_sft.common import atomic, environment, log, verify_model, write
from experiments.ouro_crg_full_sft.model import FullSFT, encoded
from .protocol import DEPTH, LR, SEED, inputs, load_plan, require


def check_optimizer(sft, step):
    opt = sft.optimizer
    group, = opt.param_groups
    require(len(opt.state) == len(sft.master) and group["lr"] == LR and
            group["betas"] == (.9, .999) and group["eps"] == 1e-8 and
            group["weight_decay"] == 0 and group["fused"], "AdamW configuration changed")
    counters = torch.stack([opt.state[w]["step"] for w in sft.master.values()])
    require(bool((counters == step).all()), f"AdamW state lost at {step}")
    return int(step)


def capture(sft, arm, g, identity, parent):
    """Make a detached CPU copy, including the moments and the cursor, for the writer."""
    check_optimizer(sft, g)
    opt = sft.optimizer.state_dict()
    for key, values in opt["state"].items():
        opt["state"][key] = {k: t.detach().cpu().clone() if not t.is_cuda else t.detach().cpu()
                             for k, t in values.items()}
    return dict(arm=arm, global_step=g, identity=identity, parent=parent,
                cpu_rng=torch.get_rng_state(), cuda_rng=torch.cuda.get_rng_state(),
                py_rng=random.getstate(), adamw=opt,
                master={k: w.detach().cpu() for k, w in sft.master.items()})


def save(payload, path):
    with atomic(path) as tmp:
        torch.save(payload, tmp)
    log("resume_saved", step=payload["global_step"], bytes=path.stat().st_size)


@torch.no_grad()
def restore(sft, path, arm, identity):
    payload = torch.load(path, weights_only=True, map_location="cpu")
    require((payload["arm"], payload["identity"]) == (arm, identity), "Incompatible state")
    require(list(sft.master) == list(payload["master"]), "Parameter order mismatch")
    for key, w in sft.master.items():
        value = payload["master"][key]
        require(w.shape == value.shape and w.dtype == value.dtype, f"Bad master: {key}")
        w.copy_(value)
    sft.sync()
    sft.optimizer.load_state_dict(payload["adamw"])
    random.setstate(payload["py_rng"])
    torch.set_rng_state(payload["cpu_rng"])
    torch.cuda.set_rng_state(payload["cuda_rng"])
    g = check_optimizer(sft, payload["global_step"])
    return g, payload["parent"]


def probe(directory):
    """Exercise the real snapshot path and check the next full update against a live control."""
    random.seed(SEED)
    torch.manual_seed(SEED)
    sft = FullSFT(DEPTH)
    sft.begin(LR)
    records = inputs("train")
    batches = load_plan()[0]["seq"]
    groups = [encoded(sft.backend.tokenizer, [records[b.task][j] for j in b.indices])
              for b in (batches[299], batches[300])]
    with TemporaryDirectory(dir=directory) as tmp:
        checkpoint = Path(tmp)/"probe.pt"
        sft.step(groups[0])
        save(capture(sft, "probe", 1, "check", "base"), checkpoint)
        reference = sft.step(groups[1], audit=True)
        want = capture(sft, "probe", 2, "check", "check")
        sft.end()
        sft.begin(LR)
        require(restore(sft, checkpoint, "probe", "check") == (1, "base"), "Wrong cursor")
        actual = sft.step(groups[1], audit=True)
        got = capture(sft, "probe", 2, "check", "check")
        require(reference == actual, "Loss or gradient changed across restore")
        for k, v in want["master"].items():
            require(torch.equal(got["master"][k], v), f"Master changed: {k}")
        for i, expected in want["adamw"]["state"].items():
            for field in ("step", "exp_avg", "exp_avg_sq"):
                require(torch.equal(got["adamw"]["state"][i][field], expected[field]),
                        f"Optimizer changed: {i}/{field}")
        for k in ("cpu_rng", "cuda_rng"):
            require(torch.equal(got[k], want[k]), f"RNG changed: {k}")
        require(got["py_rng"] == want["py_rng"], "Python RNG changed")
        return dict(device=environment(), loss=reference[0], grad_norm=reference[1],
                    audit=actual[2], masters_exact=len(got["master"]),
                    adamw_states_exact=len(got["adamw"]["state"]), rng_exact=True,
                    change_of_task=True, bytes=checkpoint.stat().st_size)


if __name__ == "__main__":
    import sys
    verify_model()
    result = probe(sys.argv[1])
    write(Path(sys.argv[2]), result)
    log("restore_validated", masters=result["masters_exact"], moments=result["adamw_states_exact"])
