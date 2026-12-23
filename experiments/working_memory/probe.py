"""Development-only control interventions shared by the HF and generation probes."""
from pathlib import Path

import torch

from looplora import run
from looplora.memory.runtime import TrainingHooks
from looplora.training import Encoded, pack_examples


def controls(ids, hidden, device):
    generator = torch.Generator(device="cpu").manual_seed(131)
    unique = {tuple(x): None for x in ids}
    for key in unique:
        unique[key] = torch.randn(3 * hidden, generator=generator)
    codes = torch.stack([unique[tuple(x)] for x in ids]).to(device)
    return {"zero": torch.zeros_like(codes), "nonzero": codes}


@torch.no_grad()
def native(backend, cfg, prompts, hidden):
    if cfg.eval_split != "dev":
        raise ValueError("The synthetic probe requires development prompts.")
    hooks = TrainingHooks(cfg.model, backend.model.model, cfg.train_depth)
    result = {"prompts": prompts, "expected": {}, "next": {}}
    for label, all_codes in controls(prompts, hidden, cfg.device).items():
        first, second = [], []
        for tokens, code in zip(prompts, all_codes, strict=True):
            ids = list(tokens)
            for target in (first, second):
                batch = pack_examples([Encoded(ids, [])], backend.tokenizer.pad_token_id, cfg.device)
                active = torch.arange(len(ids), device=cfg.device)[None] >= len(tokens) - 1
                with hooks.bind(code[None], active):
                    out = backend.hidden(batch.ids, batch.attention, cfg.train_depth)
                    top = backend.project(out[0, -1:]).float().topk(10, dim=-1).indices[0].tolist()
                target.append(top)
                ids.append(top[0])
        result["expected"][label] = first
        result["next"][label] = second
    hooks.remove()
    # Check exact identity against a hook-free execution at the prompt's last token.
    for tokens, top in zip(prompts, result["expected"]["zero"], strict=True):
        batch = pack_examples([Encoded(tokens, [])], backend.tokenizer.pad_token_id, cfg.device)
        hidden = backend.hidden(batch.ids, batch.attention, cfg.train_depth)[0, -1:]
        if backend.project(hidden).float().topk(10, dim=-1).indices[0].tolist() != top:
            raise ValueError("Zero controller changed HF greedy logits ordering.")
    path = Path(cfg.run_dir).parent / "features" / "probe.json"
    run.write_json(path, result)

