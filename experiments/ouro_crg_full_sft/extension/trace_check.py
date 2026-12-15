"""Stress-test long TRACE batches and compare greedy decoding with the repository on development data."""

import argparse
from pathlib import Path

import torch
from looplora.training import microbatches, pack_examples, target_logits

from ..audit import require
from ..common import BATCH, digest, log, read, sha, verify_model, write
from ..model import FullSFT, encoded, load
from ..verify_pilot import gradient_check
from .trace_data import DEPTHS, ORDER, dev_rows, rows, verify_data
from .trace_io import runtime
from .trace_runtime import DEV_CAPACITY, EVAL_CAPACITY, predict, step


def train_test(root, depth):
    sft = FullSFT(depth)
    limit = read(root/"trace-inputs.json")["limit"]
    checks = []
    sft.begin(5e-6)
    for task in ("C-STANCE", "MeetingBank", "ScienceQA", "20Minuten"):
        data = encoded(sft.backend.tokenizer, rows(root, task, "train"))
        # Every group has 16 examples. The long tasks exercise gradient accumulation.
        key = (lambda e: len(e.target_ids)) if task == "ScienceQA" else (lambda e: len(e.ids))
        samples = sorted(data, key=key, reverse=True)[:BATCH]
        grouped = list(microbatches(samples, BATCH, limit))
        torch.cuda.reset_peak_memory_stats()
        grads = []

        def record(module, inputs, out):
            out.register_hook(lambda g: grads.append(g.detach().float().norm()))

        with sft.model.model.norm.register_forward_hook(record):
            item = step(sft, grouped, audit=True)
        grad = torch.stack(grads)
        gradient_check(item)
        require(len(grads) == len(grouped)*depth and (torch.isfinite(grad) & (grad > 0)).all(),
                "Missing gradients at a recurrent readout")
        item.update(task=task, peak_bytes=torch.cuda.max_memory_allocated(), recurrent_grads=grad.tolist())
        log("trace_long_batch", depth=depth, task=task, micro=item["padded"], peak=item["peak_bytes"])
        checks.append(item)
    sft.check()
    sft.end()
    return checks


def inference_test(root, depth):
    backend = load(depth)
    tokenizer = backend.tokenizer
    batch = pack_examples(encoded(tokenizer, dev_rows(root, ORDER[0])[:4]), tokenizer.pad_token_id, "cuda")
    with torch.inference_mode():
        logits, _ = target_logits(backend, batch, depth)
        raw = backend.model(input_ids=batch.ids, attention_mask=batch.attention,
                            exit_at_step=depth-1, use_cache=False).logits
        torch.testing.assert_close(logits, raw[:, :-1][batch.labels[:, 1:] != -100], rtol=0, atol=0)
        del logits, raw
    checks = []
    for task in ORDER:
        n = 12 if task in ("MeetingBank", "20Minuten") else 16
        examples = sorted(dev_rows(root, task), key=lambda x: len(tokenizer.encode(
            x["prompt"], add_special_tokens=False)))[-n:]
        torch.cuda.reset_peak_memory_stats()
        result, sizes = predict(backend, task, examples, depth, EVAL_CAPACITY, parity=True)
        item = dict(task=task, count=len(result), ids_sha256=digest([x["id"] for x in examples]),
                    predictions_sha256=digest([x["prediction"] for x in result]), batches=sizes,
                    peak_bytes=torch.cuda.max_memory_allocated())
        checks.append(item)
        log("trace_parity", depth=depth, **item)
    return checks


def run(root, depth):
    verify_data(root)
    verify_model()
    env = runtime("trace_check.py")
    train = train_test(root, depth)
    torch.cuda.empty_cache()
    parity = inference_test(root, depth)
    checks = dict(depth=depth, train=train, parity=parity, environment=env,
                  schedule_sha256=sha(root/"trace-inputs.json"), readout_max_error=0,
                  dev_capacity=DEV_CAPACITY, test_capacity=EVAL_CAPACITY)
    write(root/f"checks/d{depth}.json", checks)
    log("trace_check_done", depth=depth, matched=sum(x["count"] for x in parity))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("depth", type=int, choices=DEPTHS)
    args = cli.parse_args()
    run(args.root, args.depth)
