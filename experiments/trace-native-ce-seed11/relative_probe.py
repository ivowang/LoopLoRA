"""Measure and verify relative indexing and frozen-input autograd on one Inkling card."""

from argparse import ArgumentParser
from contextlib import nullcontext
import os
from pathlib import Path
import random
from statistics import median
from time import monotonic
from unittest.mock import patch

import torch

from looplora.deferred import _read_json
from looplora.run import dataset_hash, encode_split, event, write_json
from looplora.training import AdapterBank, METHODS, batch_groups, microbatches, pack_examples, readout_losses
from . import inkling_relative_bias as bias, storage_preflight as replay
from .packed_training import admit


def ref(table):
    positions = torch.arange(table.size(2), device=table.device)
    distance = positions[:, None] - positions[None, :]
    mask = (distance < 0) | (distance >= table.size(3))
    indices = distance.clamp(0, table.size(3) - 1).expand(*table.shape[:2], -1, -1)
    return table.gather(-1, indices).masked_fill(mask, 0.)


def timed(call):
    torch.cuda.synchronize()
    start = monotonic()
    value = call()
    torch.cuda.synchronize()
    return value, monotonic() - start


def microtest(batch, length):
    torch.manual_seed(1289)
    table = torch.randn(batch, length, 24, 1024, device="cuda", dtype=torch.bfloat16)
    table[0, 0, 0, 0] = -0.
    grad = torch.randn(batch, 24, length, length + 1, device="cuda", dtype=torch.bfloat16)[..., :-1]
    grad[0, 1, 0, 0] = -0.
    if length == 1024:
        # Every finite BF16 bit pattern falls in the valid triangle, including
        # subnormals, both signed zeros and both signs of the largest magnitude.
        patterns = torch.arange(65536, dtype=torch.int32).to(torch.int16)
        finite = patterns[(patterns & 0x7f80) != 0x7f80].view(torch.bfloat16).reshape(255, 256).cuda()
        table[0, -255:, 0, :256] = finite
        grad[0, 0, -255:, :256] = finite
    src = table.transpose(1, 2).requires_grad_()
    timings = {"native": [], "direct": []}
    for mode in ("native", "direct", "native", "direct", "direct", "native"):
        fn = ref if mode == "native" else bias.RelativeBias.apply
        out, forward = timed(lambda: fn(src))
        (g,), backward = timed(lambda: torch.autograd.grad(out, src, grad))
        if not timings[mode]:
            if mode == "native":
                expected = out.detach(), g.detach()
            else:
                for actual, target in zip((out, g), expected, strict=True):
                    if (actual.stride() != target.stride()
                            or not torch.equal(actual.view(torch.int16), target.view(torch.int16))):
                        raise ValueError(f"Relative-bias output or gradient mismatch for {batch}x{length}.")
                del expected
        timings[mode].append([forward, backward])
        del out, g
    return {key: {"forward": median(t[0] for t in pairs[1:]), "backward": median(t[1] for t in pairs[1:])}
            for key, pairs in timings.items()}


def timed_backward(backend, batch, mode, tokens, warmup):
    context = nullcontext({}) if mode == "native" else bias.optimized(backend, detach=mode == "both")
    backend.model.zero_grad(set_to_none=True)
    torch.cuda.reset_peak_memory_stats()
    torch.manual_seed(298)
    native, logits = backend.postprocess_logits, []

    def capture(outputs):
        values = native(outputs)
        logits.append(replay.tensor_record(values))
        return values

    hook = patch.object(backend, "postprocess_logits", capture) if warmup else nullcontext()
    with context as counts, hook:
        (loss, _), forward = timed(lambda: readout_losses(backend, batch, 3, 0.))
        _, backward = timed(lambda: (loss / tokens).backward())
    if warmup and len(logits) != 1:
        raise ValueError("Native terminal training must produce a single set of logits.")
    if mode != "native" and (counts["optimized"] < 48 or counts["fallback"]):
        raise ValueError(f"The bias was not optimized at all layers {counts}.")
    gradients = replay.gradient_records(backend.model.named_parameters())
    if len(gradients) != 48:
        raise ValueError("Missing LoRA gradients.")
    return {"mode": mode, "forward": forward, "backward": backward, "calls": counts, "logits": logits,
            "peak": torch.cuda.max_memory_allocated(), "loss": loss.item(),
            "gradients": replay.state_digest(gradients), "rng": replay.tensor_record(torch.cuda.get_rng_state())["sha256"]}


def model_checks(backend, original):
    cfg = replay.inkling.recipe(replay.ROOTS["trace"], "ours-rank32")
    result = {}
    bank = AdapterBank(backend, METHODS[cfg.method], 3, cfg.half_life, cfg.continuation, cfg.survival)
    torch.manual_seed(11)
    bank.start_task(cfg.rank)
    # Exercise the down and up factors in this isolated timing probe. The
    # separately replayed canaries always retain the original zero initialization.
    with torch.no_grad():
        for part in bank.parts():
            part.branches[-1].b.normal_(0, 1e-3)
    backend.model.train()
    try:
        for name, length in (("MeetingBank", 2048), ("MeetingBank", 933), ("FOMC", 150)):
            examples = encode_split(backend, Path(cfg.manifest), name, "train", cfg.train_cap, cfg.max_length)
            stage = replay.inkling.ORDER.index(name) + 1
            rng = random.Random(cfg.seed * 1009 + stage)
            pairs = ((subset, sum(len(e.target_ids) for e in group))
                     for group in batch_groups(examples, cfg.effective_batch, rng)
                     for subset in microbatches(group, cfg.micro_batch, cfg.microbatch_tokens))
            subset, tokens = min(pairs, key=lambda pair: abs(max(len(e.ids) for e in pair[0]) - length))
            batch = pack_examples(subset, backend.tokenizer.pad_token_id, cfg.device)
            key = f"{name}-{len(subset)}x{batch.ids.size(1)}"
            rows = result[key] = []
            for mode in ("native", "bias", "both", "native", "bias", "both", "both", "bias", "native"):
                row = timed_backward(backend, batch, mode, tokens, warmup=len(rows) < 3)
                rows.append(row)
                checks = ("gradients", "loss", "rng", "logits") if len(rows) <= 3 else ("gradients", "loss", "rng")
                if any(row[k] != rows[0][k] for k in checks):
                    raise ValueError(f"Gradient, loss or RNG differs on {key} for mode {mode}.")
            by_mode = {mode: median(r["forward"] + r["backward"] for r in rows[3:] if r["mode"] == mode)
                       for mode in ("native", "bias", "both")}
            event("backward_probe", example=key, seconds=by_mode)
    finally:
        replay.restore(backend, original)
    return result


def run(cache, reference, work):
    os.environ["LOOPLORA_INKLING_SNAPSHOT"] = str(replay.BASE.MODEL_SNAPSHOT)
    expected = dataset_hash(reference)
    ref_receipt = _read_json(reference)
    if reference.name != "receipt.json" or ref_receipt.get("bias_sha256"):
        raise ValueError("Use an original storage preflight receipt as the reference.")
    admit(ref_receipt, "trace", "ours-rank32", reference.parent)
    work.mkdir(parents=True)
    output = work / "receipt.json"
    receipt = {"status": "incomplete", "microtest": {}, "methods": {},
               "provenance": replay.provenance(),
               "bias_sha256": dataset_hash(Path(bias.__file__)),
               "probe_sha256": dataset_hash(Path(__file__)),
               "reference_sha256": expected}
    write_json(output, receipt)
    for bs, seq in ((8, 139), (1, 2048), (1, 2080), (2, 977), (1, 1), (1, 1024)):
        key = f"{bs}x{seq}"
        receipt["microtest"][key] = microtest(bs, seq)
        event("relative_bias", example=key, times=receipt["microtest"][key])
        write_json(output, receipt)
    torch.cuda.empty_cache()
    backend, receipt["weights"] = replay.load_packed(replay.BASE.MODEL_SNAPSHOT, cache, "cuda",
                                                      torch.bfloat16, checkpointing=True)
    original = [(t.parent, t.attribute, getattr(t.parent, t.attribute)) for t in backend.targets()]
    receipt["timings"] = model_checks(backend, original)
    write_json(output, receipt)
    torch.cuda.empty_cache()
    with bias.optimized(backend) as counts:
        receipt["long_sequences"], receipt["single_gpu_diagnostics"] = replay.long_sequences(backend, original)
        receipt["scienceqa"] = {arm: replay.vocabulary_stress(backend, original, arm)
                                for arm in ("ours-rank32", "hide-prompt")}
        write_json(output, receipt)
        for name in ("long_sequences", "single_gpu_diagnostics", "scienceqa"):
            checked = replay.without_runtime(receipt[name])
            expected = replay.without_runtime(ref_receipt[name])
            if name == "scienceqa":
                for item in (*checked.values(), *expected.values()):
                    item.pop("reserved_bytes", None)
            if replay.state_digest(checked) != replay.state_digest(expected):
                raise ValueError(f"Changed diagnostics for {name}.")
        for arm in replay.BASE.ARMS:
            for bench in replay.ROOTS:
                key = f"{bench}/{arm}"
                previous = counts["optimized"]
                info = replay.replay(backend, original, bench, arm, work)
                info["optimized_calls"] = counts["optimized"] - previous
                if info["optimized_calls"] < 48 or counts["fallback"]:
                    raise ValueError(f"Unverified attention path for {key}.")
                receipt["methods"][key] = info
                write_json(output, receipt)
                event("exact_bias_replay", run=key, seconds=info["seconds"], peak=info["peak_bytes"])
        receipt["calls"] = counts
    if (counts["fallback"] or counts["optimized"] < 48 or replay.provenance() != receipt["provenance"]
            or dataset_hash(Path(bias.__file__)) != receipt["bias_sha256"]
            or dataset_hash(Path(__file__)) != receipt["probe_sha256"]
            or dataset_hash(reference) != receipt["reference_sha256"]):
        raise ValueError("Files changed or a fallback occurred.")
    write_json(output, receipt)
    # Calibration diagnostics use integer keys in memory. Compare the serialized
    # keys against the sealed JSON just as the admission worker will do.
    complete = _read_json(output) | {"status": "passed"}
    admit(complete, "trace", "ours-rank32", work)
    write_json(output, complete)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for arg in ("cache", "reference", "work"):
        parser.add_argument(f"--{arg}", type=Path, required=True)
    args = parser.parse_args()
    run(args.cache, args.reference, args.work)
