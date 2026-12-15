"""Shared TRACE training and inference kernels for the pilot and final trajectories."""

import math
import random
import time
from types import SimpleNamespace

import torch
import torch.nn.functional as F

from looplora.run import EVAL_TOKENS, generate_batched
from looplora.training import batch_groups, microbatches, pack_examples, prompt_ids, target_logits
from ..audit import require
from ..common import BATCH, CONTEXT, SEED, digest, log, read, stage_seed
from ..decode import truncate
from ..model import encoded, teacher
from .trace_data import CAPS, EPOCHS, ORDER, PILOT_EPOCHS, PILOT_TRAIN, rows

DEV_CAPACITY = 16_384
EVAL_CAPACITY = 24_576
EVAL_BATCH = 64


def step(sft, batches, *, audit=False):
    """Accumulate the full effective batch before clipping. Sub-batches may have different sizes."""
    params = list(sft.master.values())
    nt = sum(len(x.target_ids) for group in batches for x in group)
    require(sft.model.training and sft.optimizer is not None and nt > 0, "Expected training mode")
    sft.optimizer.zero_grad(set_to_none=True)
    total = torch.zeros((), device="cuda")
    for subset in batches:
        batch = pack_examples(subset, sft.backend.tokenizer.pad_token_id, "cuda")
        logits, targets = target_logits(sft.backend, batch, sft.depth)
        loss = F.cross_entropy(logits.float(), targets, reduction="sum") / nt
        total += loss.detach()
        loss.backward()
        del logits, targets, loss
        require(all(p.grad is None for p in sft.inactive.values()), "Adaptive gate used")
        for key, p in sft.params.items():
            require(p.grad is not None, f"Missing full-SFT gradient at {key}")
            master = sft.master[key]
            if master.grad is None:
                master.grad = p.grad.float()
            else:
                master.grad.add_(p.grad)
            p.grad = None
    norm = torch.nn.utils.clip_grad_norm_(params, 1., error_if_nonfinite=True)
    if not torch.isfinite(total):
        raise FloatingPointError("Nonfinite TRACE loss")
    details = {}
    if audit:
        norms = torch.stack(torch._foreach_norm([p.grad for p in params])).tolist()
        details = dict(nonzero_gradients=sum(x > 0 for x in norms), gradient_tensors=len(norms),
                       gradient_parameters=sum(p.grad.numel() for p in params), inactive=sorted(sft.inactive),
                       global_grad_after_clip=math.sqrt(sum(x*x for x in norms)))
    sft.optimizer.step()
    sft.optimizer.zero_grad(set_to_none=True)
    sft.sync()
    return dict(loss=float(total), grad_norm=float(norm), tokens=nt,
                padded=[max(len(x.ids) for x in part)*len(part) for part in batches], **details)


def train_stage(sft, root, seed, stage, lr, *, pilot=False):
    task, depth = ORDER[stage-1], sft.depth
    evidence = read(root/"trace-inputs.json")
    limit, spec = evidence["limit"], evidence["tasks"][task]["train"]
    samples = rows(root, task, "train")
    epochs = PILOT_EPOCHS if pilot else EPOCHS
    if pilot:
        require(seed == SEED and stage <= 3, "Pilot uses seed 11 and tasks 1 through 3")
        samples = samples[:PILOT_TRAIN]
    expected = spec["pilot"] if pilot else spec["plans"][str(seed)]
    examples = encoded(sft.backend.tokenizer, samples)
    ids = digest([x["id"] for x in samples])
    require(ids == spec["pilot_ids_sha256" if pilot else "ids_sha256"], "Unexpected training records")
    if not pilot:
        require(digest([(len(x.ids), len(x.target_ids)) for x in examples]) == spec["lengths_sha256"],
                "Training tokenization changed")
    numbers = {id(x): j for j, x in enumerate(examples)}
    rng_seed = stage_seed(seed, stage)
    rng = random.Random(rng_seed)
    torch.manual_seed(rng_seed)
    torch.cuda.reset_peak_memory_stats()
    start = time.monotonic()
    sft.begin(lr)
    trace, schedule, history = [], [], []
    for epoch in range(1, epochs+1):
        begin = len(trace)
        for group in batch_groups(examples, BATCH, rng):
            schedule.append([numbers[id(x)] for x in group])
            result = step(sft, list(microbatches(group, BATCH, limit)), audit=not trace)
            item = dict(step=len(trace)+1, epoch=epoch, **result)
            trace.append(item)
            if len(trace) == 1 or len(trace) % 20 == 0:
                log("trace_step", depth=depth, seed=seed, stage=stage, task=task, pilot=pilot,
                    lr=lr, **item, seconds=time.monotonic()-start)
        require(sorted(i for group in schedule[begin:] for i in group) == list(range(len(examples))),
                "Incomplete TRACE epoch")
        batch = trace[begin:]
        sup = sum(x["tokens"] for x in batch)
        history.append(dict(epoch=epoch, tokens=sup, loss=math.fsum(x["tokens"]*x["loss"] for x in batch)/sup))
    weight_norm = sft.check()
    sft.end()
    budgets = [(x["tokens"], x["padded"]) for x in trace]
    actual = dict(updates=len(trace), example_exposures=epochs*len(examples),
                  schedule_sha256=digest(schedule), step_budgets_sha256=digest(budgets),
                  tokens=sum(x[0] for x in budgets), padded_tokens=sum(sum(x[1]) for x in budgets),
                  microbatches=sum(len(x[1]) for x in budgets), max_micro=max(max(x[1]) for x in budgets))
    require(actual == expected, f"Training does not match independently computed plan for {task}")
    return dict(depth=depth, seed=seed, stage=stage, task=task, lr=lr, pilot=pilot, epochs=history,
                train_examples=len(samples), train_ids_sha256=ids, shuffle_seed=rng_seed, **actual,
                step_records=trace, clipped_steps=sum(x["grad_norm"] > 1 for x in trace),
                seconds=time.monotonic()-start, weight_norm=weight_norm, peak_bytes=torch.cuda.max_memory_allocated())


def groups(inputs, cap, capacity):
    """Identical prompt batches for all four depths, with the repository's longest-candidate rule."""
    order = sorted(range(len(inputs)), key=lambda i: len(inputs[i]))
    pos = 0
    while pos < len(order):
        block = order[pos:pos+EVAL_BATCH]
        size = max(1, capacity//(len(inputs[block[-1]])+cap))
        block = block[:size]
        yield block
        pos += len(block)


@torch.inference_mode()
def predict(backend, task, examples, depth, capacity, *, parity=False):
    tok = backend.tokenizer
    cap = CAPS[task]
    require(not backend.model.training and backend.model.config.total_ut_steps == depth
            and backend.model.model.total_ut_steps == depth and cap == EVAL_TOKENS[task]
            and backend.model.generation_config.eos_token_id == tok.eos_token_id, "Wrong decode settings")
    prompts = [prompt_ids(tok, x["prompt"], CONTEXT-cap) for x in examples]
    result = [None]*len(prompts)
    sizes = []
    for block in groups(prompts, cap, capacity):
        width = max(len(prompts[i]) for i in block)
        pads = [width-len(prompts[i]) for i in block]
        ids = [[tok.pad_token_id]*n+prompts[i] for i, n in zip(block, pads, strict=True)]
        masks = [[0]*n+[1]*(width-n) for n in pads]
        sizes.append((width, len(block)))
        tokens = backend.generate(torch.tensor(ids, device="cuda"), torch.tensor(masks, device="cuda"),
                                  depth, cap)
        for i, seq in zip(block, tokens.tolist(), strict=True):
            out, reason = truncate(seq, tok.eos_token_id)
            require(reason == "stop" or len(out) == cap, "Short generation without EOS")
            result[i] = dict(id=examples[i]["id"], generated_tokens=len(out), finish_reason=reason,
                             prediction=tok.decode(out, skip_special_tokens=True, clean_up_tokenization_spaces=False))
    if parity:
        cfg = SimpleNamespace(max_length=CONTEXT, max_new_tokens=0, device="cuda", eval_batch=EVAL_BATCH,
                              eval_cache_gib=capacity*backend.cache_bytes_per_token(depth)/2**30)
        expected = generate_batched(backend, examples, cfg, depth, task)
        require([x["prediction"] for x in result] == expected, "TRACE generation differs from repository")
    return result, sizes


def score_predictions(backend, depth, task, examples, *, pilot=False):
    capacity = DEV_CAPACITY if pilot else EVAL_CAPACITY
    generated, batches = predict(backend, task, examples, depth, capacity)
    pairs = encoded(backend.tokenizer, examples)
    scored = []
    for group in microbatches(pairs, BATCH, 8192):
        scored.extend(teacher(backend, group, depth))
    for pred, (loss, tokens) in zip(generated, scored, strict=True):
        pred.update(nll_sum=loss, tokens=tokens)
    return generated, batches
