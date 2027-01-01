"""Only synthetic text and nonoptimized weights. Never reads training data."""

import argparse
import gc
import json
import os

import torch

from .decode import Decoder, prompt_ids
from .policy import Policy, flatten, token_logps


def metrics(current, behavior):
    d = (current - behavior).float().detach()
    if not torch.isfinite(d).all().item():
        raise FloatingPointError("Nonfinite comparison")
    return dict(
        bias=float(d.mean()),
        mae=float(d.abs().mean()),
        max=float(d.abs().max()),
        p95=float(d.abs().quantile(0.95)),
        clipped=float(((d.exp() - 1).abs() > 0.2).float().mean()),
    )


def preflight(depth):
    from transformers import AutoModelForCausalLM

    path = os.environ["BASE_MODEL"]
    decoder = Decoder(depth)
    policy = Policy(path)
    prompts = [
        (str(j), prompt_ids(decoder.tok, text))
        for j, text in enumerate(
            [
                "What is the sum of 6 and 5?",
                "Write a short story about a forest.",
                "Explain the role of loops in Python.",
                "List seven surprising facts about plants.",
                "Give two ways of computing the average of 5 numbers.",
                "Write a poem about a mountain.",
            ]
        )
    ]
    info = dict(depth=depth)
    torch.manual_seed(121)
    for label in ("base", "perturbed", "restored"):
        with torch.no_grad():
            if label == "perturbed":
                policy.b.normal_(std=0.12)
            if label == "restored":
                policy.b.zero_()
            policy.refold()
            decoder.update(policy)
            samples = decoder.generate(prompts, "preflight", group=2, limit=64, logps=True)
            rows = [(prompts[j // 2][1], s["ids"]) for j, s in enumerate(samples)]
            lp = torch.tensor([x for s in samples for x in s["old"]], device="cuda")
            local = policy.logps(rows, depth)
            ref = policy.logps(rows, depth, reference=True)
            info[label] = {
                **metrics(current=local, behavior=lp),
                "tokens": len(lp),
                "vs_base_mae": float((local - ref).abs().mean()),
            }
            if label == "base":
                original = samples
            if label == "restored":
                info["deterministic_reload"] = original == samples
        print(label, info[label], flush=True)
    hf = (
        AutoModelForCausalLM.from_pretrained(
            path, trust_remote_code=True, dtype=torch.bfloat16, attn_implementation="sdpa"
        )
        .cuda()
        .eval()
    )
    hf.model.total_ut_steps = depth
    with torch.no_grad():
        lps = []
        for row in rows:
            ids, pos, gold, _ = flatten([row])
            h = hf.model(torch.tensor([ids], device="cuda"), use_cache=False)[0].last_hidden_state
            lps.append(token_logps(h[0, pos], hf.lm_head.weight, torch.tensor(gold, device="cuda")))
        info["hf"] = metrics(local, torch.cat(lps))
        info["vllm_hf"] = metrics(lp, torch.cat(lps))
    del hf
    gc.collect()
    torch.cuda.empty_cache()
    with torch.no_grad():
        policy.b.normal_(std=0.005)
    policy.refold()
    for rec in (False, True):
        policy.zero_grad(set_to_none=True)
        loss = -policy.logps(rows, depth, recompute=rec).mean()
        loss.backward()
        grads = torch.cat([p.grad.flatten() for p in policy.parameters()])
        if not rec:
            g1 = grads.detach()
        else:
            info["gradient_cos"] = float(torch.nn.functional.cosine_similarity(g1, grads, dim=0))
    print(json.dumps(info, allow_nan=False), flush=True)
    if (
        info["base"]["mae"] > 0.12
        or info["perturbed"]["mae"] > 0.12
        or info["hf"]["mae"] > 0.12
        or info["perturbed"]["vs_base_mae"] < 0.1
        or info["gradient_cos"] < 0.99
        or info["restored"]["vs_base_mae"] != 0
        or not info["deterministic_reload"]
    ):
        raise RuntimeError("Numerical verification failed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--depth", type=int, default=4)
    preflight(parser.parse_args().depth)
