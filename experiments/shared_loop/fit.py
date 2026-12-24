"""Discardable optimizer, repeated-batch, and nonzero-gradient replay checks on training data."""
from pathlib import Path

import torch
from torch.nn import functional as F

from experiments.working_memory.protocol import native_backend
from looplora import run
from looplora.training import _autocast, pack_examples, target_logits
from .protocol import ROOT, check_data, order, recipe, signature, sources
from .train import Learner, _flatten


def fit_signature(model, bench):
    return {**sources("experiments/shared_loop/fit.py"),
            **{a: signature(recipe(model, bench, a, dev=True), bench, a) for a in ("native-lora", "lag")}}


def fit_one(backend, cfg, arm, items, steps, compare):
    learner = Learner(backend, cfg, arm)
    learner.begin([], 1, {})
    groups, params = learner.groups()
    opt = torch.optim.AdamW(groups, weight_decay=0., fused=torch.device(cfg.device).type == "cuda")
    batch = pack_examples(items, backend.tokenizer.pad_token_id, cfg.device)
    initial = _flatten(params)
    info = {"losses": [], "accuracy": [], "gradients": [], "lengths": [len(x.ids) for x in items]}

    def forward():
        opt.zero_grad(set_to_none=True)
        with learner.hooks.bind(batch.attention), _autocast(learner, cfg.device):
            scores, targets = target_logits(backend, batch, cfg.train_depth)
            loss = F.cross_entropy(scores.float(), targets)
        return loss, (scores.argmax(1) == targets).float().mean(), scores.detach()

    for i in range(steps+1):
        torch.manual_seed(cfg.seed + i)
        loss, correct, scores = forward()
        info["losses"].append(float(loss.detach()))
        info["accuracy"].append(float(correct))
        if i == 0:
            start = F.log_softmax(scores.float(), dim=-1)
        if i == 1:
            info["first_step_norm"] = float((_flatten(params)-initial).norm())
            info["first_kl"] = float(F.kl_div(F.log_softmax(scores.float(), dim=-1), start,
                                                reduction="batchmean", log_target=True))
            del start
        del scores
        if i == steps:
            break
        loss.backward()
        if compare and i == 2:
            saved = learner.hooks.blocks
            # All Inkling blocks would retain a separate BF16 reconstruction of
            # the frozen experts at every call. Exercise all passes of one
            # physical layer while the other packed layers stay checkpointed.
            selected = [min(saved)] if cfg.model == "inkling" else sorted(saved)
            direct = {k: (block, fn, False if k in selected else flag)
                      for k, (block, fn, flag) in saved.items()}
            grad = _flatten(params, grad=True)
            learner.hooks.blocks = direct
            try:
                torch.manual_seed(cfg.seed+i)
                plain, _, logits = forward()
                plain.backward()
                del logits
                delta = _flatten(params, grad=True)-grad
                info["replay"] = {"direct_core_layers": selected, "ce_error": abs(float((plain-loss).detach())),
                                  "max_gradient_error": float(delta.abs().max()),
                                  "relative_gradient_error": float(delta.norm()/grad.norm().clamp_min(1e-10))}
                if info["replay"]["ce_error"] > 1e-5 or info["replay"]["relative_gradient_error"] > 1e-4:
                    raise ValueError(f"Different core gradients on replay: {info['replay']}")
            finally:
                learner.hooks.blocks = saved
        norm = torch.nn.utils.clip_grad_norm_(params, 1., error_if_nonfinite=True)
        info["gradients"].append(float(norm))
        opt.step()
    learner.hooks.remove()
    if learner.bank:
        for t in backend.targets():
            setattr(t.parent, t.attribute, learner.bank.layers[t.name].base)
    return info


def fit(model, bench):
    cfg = recipe(model, bench, "lag", dev=True)
    full = recipe(model, bench, "lag")
    check_data(full, bench, ["train"])
    folder = ROOT / "preflight" / model / bench
    folder.mkdir(parents=True, exist_ok=True)
    cases = {}
    with native_backend(cfg, training=True) as (backend, _):
        for index in (0, 2):
            task = order(full, bench)[index]
            pool = run.encode_split(backend, Path(full.manifest), task, "train", full.train_cap, full.max_length)
            pool.sort(key=lambda e: len(e.ids))
            items = pool[:2] if index == 0 else [pool[-1]]
            for arm in ("native-lora", "lag"):
                case = fit_one(backend, cfg, arm, items, 32, compare=index == 0)
                cases.setdefault(task, {})[arm] = case
                run.event("fit", task=task, arm=arm, start=case["losses"][0], end=case["losses"][-1],
                          replay=case.get("replay"))
    good = True
    for task, pair in cases.items():
        ratio = pair["lag"]["first_step_norm"] / pair["native-lora"]["first_step_norm"]
        good &= .1 <= ratio <= 10 and all(v["losses"][0] > v["losses"][-1] for v in pair.values())
    run.write_json(folder / "fit.json", dict(binding=fit_signature(model, bench), cases=cases, passed=good))
    if not good:
        raise ValueError("Inspect paired optimizer smoke test.")
