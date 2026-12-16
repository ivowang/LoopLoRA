"""Re-execute the last 500 published Mixed updates in memory to test resume fidelity."""

import hashlib
import os
from pathlib import Path

import torch

from experiments.ouro_crg_full_sft.common import digest, environment, log, read, sha, verify_model, write
from experiments.ouro_crg_full_sft.model import encoded, load
from experiments.ouro_peft_order.train import factors, hashes, update
from looplora.training import AdapterBank, METHODS
from .prefix import check_initial
from .protocol import (
    BOUNDARY, CONFIG, DEPTH, MIX, SEED, identity, inputs, locations, plan,
    require, run, signature,
)
from .train import restore_mixed


def tensor_key(x):
    return hashlib.sha256(x.detach().cpu().contiguous().numpy().tobytes()).hexdigest()


def moments(state):
    keys = {}
    for i, part in sorted(state["state"].items()):
        keys[str(i)] = {k: tensor_key(part[k]) for k in ("step", "exp_avg", "exp_avg_sq")}
    require(len(keys) == 96, "Missing optimizer state")
    return digest([state["param_groups"], keys])


def main():
    verify_model()
    require(os.environ["CUBLAS_WORKSPACE_CONFIG"] == CONFIG["cublas_workspace"], "cuBLAS config")
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(SEED)
    env = environment()
    anchor = check_initial(run(), run().parent/"logs")
    begin = BOUNDARY-500
    initial, last = [], []
    for step, result in [(begin, initial), (BOUNDARY, last)]:
        rec, path, _, resume = locations(MIX, step)
        r = read(rec)
        require((r["sha256"], r["resume"], r["step"]) == (sha(path), sha(resume), step),
                "Unexpected checkpoint")
        state = torch.load(resume, map_location="cpu", weights_only=True)
        require(r["signature"] == state["signature"] == signature(MIX, identity(env, original=True))
                and state["step"] == step and hashes(state["bank"]) == r["branches"], "Mixed state")
        result.extend([r, state])
    start, saved = initial
    end, expected = last
    require(start["sha256"] == end["parent"], "Broken chain")
    model = load(DEPTH, training=True)
    model.model.requires_grad_(False)
    bank = AdapterBank(model, METHODS["lora"], DEPTH, 2.)
    data = {t: encoded(model.tokenizer, rs) for t, rs in inputs("train").items()}
    bank.restore(saved["bank"])
    params, opt = restore_mixed(bank, saved, begin)
    torch.set_rng_state(saved["cpu"])
    torch.cuda.set_rng_state(saved["cuda"])
    measured = []
    for step, u in zip(range(begin+1, BOUNDARY+1), end["updates"], strict=True):
        batch = plan(MIX)[step-1]
        group = [data[t][i] for t, i in batch]
        tokens = sum(len(r.target_ids) for r in group)
        require((u["step"], u["batch"], u["tokens"]) == (step, digest(batch), tokens), "Data stream")
        stats = update(bank, group, tokens, params, opt, 1)
        require(all(u[k] == v for k, v in stats.items()), f"Diagnostic divergence at {step}")
        measured.append(dict(step=step, batch=digest(batch), **stats))
        if step == begin+1 or step % 50 == 0:
            log("checked", step=step)
    branches = hashes(factors(bank))
    optimizer = moments(opt.state_dict())
    require(branches == end["branches"] and optimizer == moments(expected["optimizer"]),
            "Factor or moment mismatch")
    rng = [tensor_key(torch.get_rng_state()), tensor_key(torch.cuda.get_rng_state())]
    require(rng == [tensor_key(expected[k]) for k in ("cpu", "cuda")], "RNG mismatch")
    write(run()/"continuity.json", dict(first=begin+1, last=BOUNDARY, anchor=anchor,
          source_resume=start["resume"], metrics=digest(measured), branches=branches,
          optimizer=optimizer, rng=rng, environment=env, code=sha(Path(__file__))))
    log("checked_continuation", updates=len(measured), optimizer=optimizer, branches=branches)


if __name__ == "__main__":
    main()
