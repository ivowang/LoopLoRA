"""Real-model preflight of data, readout, gradient coverage and exact restore."""

import argparse
from pathlib import Path
import time

import torch
from torch.nn import functional as F

from looplora.training import pack_examples, target_logits
from .common import (ACTIVE, DEPTHS, TASKS, environment, log, rows, sha, verify_data,
                     verify_model, write)
from .model import FullSFT, encoded, save_state, teacher


def probe(root, depth):
    data_python = verify_data(root)
    verify_model()
    sft = FullSFT(depth)
    proxy = sft.backend
    model = proxy.model
    dev = encoded(proxy.tokenizer, rows(root, TASKS[2], "dev")[:4])
    batch = pack_examples(dev, proxy.tokenizer.pad_token_id, "cuda")
    model.eval()
    with torch.no_grad():
        logits, gold = target_logits(proxy, batch, depth)
        api = model(input_ids=batch.ids, attention_mask=batch.attention, exit_at_step=depth-1,
                    use_cache=False).logits[:, :-1][batch.labels[:, 1:] != -100]
        torch.testing.assert_close(logits, api, rtol=0, atol=0)
        expected = F.cross_entropy(api.float(), gold, reduction="sum").item()
        teacher_nll = sum(x for x, _ in teacher(proxy, dev, depth))
        if abs(teacher_nll-expected) > 1e-3:
            raise ValueError("Inconsistent causal NLL")
    sft.begin(5e-6)
    old = {k: v.detach().clone() for k, v in sft.inactive.items()}
    receipt = []
    for task in (TASKS[0], TASKS[2], TASKS[8]):
        examples = encoded(proxy.tokenizer, rows(root, task, "train"))
        longest = sorted(examples, key=lambda x: -len(x.ids))[:16]
        torch.cuda.reset_peak_memory_stats()
        start = time.monotonic()
        loss, grad, audit = sft.step(longest, audit=True)
        if audit["gradient_parameters"] != ACTIVE or audit["nonzero_gradients"] != len(sft.params):
            raise ValueError("Inadequate full-SFT gradient coverage")
        receipt.append(dict(task=task, padded_length=len(longest[0].ids), loss=loss, grad=grad,
                            seconds=time.monotonic()-start, peak_bytes=torch.cuda.max_memory_allocated(),
                            **audit))
        log("step", **receipt[-1])
    sft.end()
    for k, v in old.items():
        torch.testing.assert_close(sft.inactive[k], v, rtol=0, atol=0)
    post = teacher(proxy, dev, depth)
    checkpoint = root / "preflight" / f"restore-d{depth}.safetensors"
    digest = save_state(sft.master, checkpoint)
    with torch.no_grad():
        for v in sft.master.values():
            v.zero_()
        sft.sync()
    sft.restore(checkpoint)
    if post != teacher(proxy, dev, depth) or digest != sha(checkpoint):
        raise ValueError("Nonidentical reloaded model or teacher NLL")
    checkpoint.unlink()
    return dict(depth=depth, data_python=data_python, data_sha256=sha(root / "crg/manifest.json"),
                device=environment(), reference_nll=expected, teacher_nll=teacher_nll,
                api_max_abs_error=0., restore_identical=True, steps=receipt)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("depth", type=int, choices=DEPTHS)
    args = cli.parse_args()
    result = probe(args.root, args.depth)
    write(args.root / "preflight" / f"d{args.depth}.json", result)
    log("passed", depth=args.depth)
