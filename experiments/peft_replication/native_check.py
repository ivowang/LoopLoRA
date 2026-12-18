"""Unscored cache controls on the unchanged Ouro base. No training or eval output."""
from argparse import ArgumentParser
import gc
from pathlib import Path

import torch
from experiments.ouro_crg_full_sft.common import digest, sha, verify_model, write
from experiments.ouro_crg_full_sft.extension.trace_runtime import groups, EVAL_CAPACITY
from looplora.backends import load_backend
from looplora.run import EVAL_TOKENS
from .native_generation import (DEPTH, EOS, TAG, audit_inputs, binding, generate, padded, validate_model)
from .ouro_native import verify
from .protocol import SEED, check, root, settings


def inspect_batch(backend, ids, mask, mode):
    """Observe the unmodified first block's incremental mask without editing it."""
    from looplora.fast_cache import AppendOnlyCache
    measured, caches = [], []
    def observe(module, args, kwargs):
        if kwargs["current_ut"] == 0:
            caches.append(type(kwargs["past_key_value"]).__name__)
            m = kwargs["attention_mask"]
            measured.append(None if m is None else m[:,0,-1,:].cpu().int().tolist())
    with backend.model.model.layers[0].register_forward_pre_hook(observe, with_kwargs=True):
        if mode == "dynamic_full":
            result = generate(backend, ids, mask, 2, scores=True)
        else:
            kwargs = {"past_key_values": AppendOnlyCache(ids.shape[1]+2)} if mode=="repository" else {}
            try:
                with backend.depth_config(DEPTH):
                    result = backend.model.generate(
                        ids, attention_mask=mask, exit_at_step=DEPTH-1, pad_token_id=EOS,
                        do_sample=False, max_new_tokens=2, use_cache=mode!="no_cache",
                        return_dict_in_generate=True, output_scores=True, **kwargs)
            except RuntimeError as exc:
                # Report only the pinned default-cache failure in this negative control.
                # The actual evaluation and both references must always run to completion.
                if not (mode == "default" and ids.is_cuda and
                        str(exc) == "(*bias): last dimension must be contiguous" and
                        caches == ["UniversalTransformerCache"]*2 and
                        measured[1] == mask[:,:1].tolist()):
                    raise
                return dict(cache=caches[1], mask=measured[1], error=str(exc)), None
            backend.verify_generation_calls(DEPTH)
    check(len(measured) == len(result.scores) == 2, "Incomplete two-step cache control")
    return dict(cache=type(result.past_key_values).__name__, mask=measured[1],
                tokens=result.sequences[:,ids.shape[1]:].tolist()), torch.stack(result.scores).float().cpu()


def control(backend, prompts, device, dtype):
    ids, masks = padded(prompts, list(range(len(prompts))))
    x, m = (torch.tensor(a, device=device) for a in (ids, masks))
    meta = {}
    truth = None
    for mode in ("dynamic_full", "no_cache", "default", "repository"):
        detail, scores = inspect_batch(backend, x, m, mode)
        if scores is None:
            check(mode == "default" and "error" in detail, "Missing reference scores")
            meta[mode] = detail
            continue
        check(torch.isfinite(scores).all(), "Nonfinite base model scores")
        if mode == "dynamic_full":
            truth = scores
        errors = (scores-truth).abs().amax(-1)
        meta[mode] = dict(detail, max_abs_per_row=errors.tolist())
    desired = [seq+[1] for seq in masks]
    check(meta["dynamic_full"]["mask"] == desired and meta["no_cache"]["mask"] == desired,
          "Lost an attended or padded position")
    if dtype == torch.float32:
        check(meta["no_cache"]["tokens"] == meta["dynamic_full"]["tokens"] and
              max(max(row) for row in meta["no_cache"]["max_abs_per_row"]) < 1e-3,
              "Full-precision prefix and cache mismatch")
    return dict(lengths=list(map(len,prompts)), inputs=digest([ids,masks]), modes=meta)


def inventory():
    result = {}
    for task in settings(TAG)[2]:
        _, prompts = audit_inputs(task)
        blocks = list(groups(prompts, EVAL_TOKENS[task], EVAL_CAPACITY))
        pads = [sum(len(prompts[i]) < len(prompts[b[-1]]) for i in b) for b in blocks]
        result[task] = dict(rows=len(prompts), batches=len(blocks), padded_rows=sum(pads),
                            padded_batches=sum(k > 0 for k in pads))
    return result


def stress(backend, task):
    """Execute the longest nonuniform batch at the full task-specific cap."""
    _, prompts = audit_inputs(task)
    cap = EVAL_TOKENS[task]
    blocks = list(groups(prompts, cap, EVAL_CAPACITY))
    candidates = [(len(prompts[b[-1]]), i, b) for i,b in enumerate(blocks)
                  if len(prompts[b[0]]) != len(prompts[b[-1]])]
    width, i, block = max(candidates)
    ids, mask = padded(prompts, block)
    torch.cuda.reset_peak_memory_stats()
    result = generate(backend, torch.tensor(ids,device="cuda"), torch.tensor(mask,device="cuda"), cap)
    tokens = result.sequences[:,width:].tolist()
    return dict(task=task, batch=i+1, width=width, rows=len(block), cap=cap, steps=len(tokens[0]),
                inputs=digest([ids,mask]), outputs=digest(tokens), peak_bytes=torch.cuda.max_memory_allocated())


@torch.inference_mode()
def run(device, archived):
    if device == "cuda":
        from .serial import device as allocated, idle
        idle(allocated())
        check(torch.cuda.device_count() == 1, "Check one assigned CUDA device at a time")
    torch.manual_seed(SEED)
    torch.use_deterministic_algorithms(True)
    verify_model()
    training = verify(archived=archived, full=True)
    recipe = binding(training, archived)
    report = dict(device=device, torch=str(torch.__version__), code=sha(Path(__file__)),
                  training=training, generation=digest(recipe), inventory=inventory())
    prompts = [[309,4381,455],[690,575,187,451,331]]
    for dtype in (torch.float32, torch.bfloat16):
        backend = load_backend("ouro", device, dtype=dtype)
        validate_model(backend)
        check(backend.model.dtype == dtype, "Incorrect control precision")
        name = str(dtype).split(".")[-1]
        report[name] = control(backend,prompts,device,dtype)
        if dtype == torch.bfloat16:
            rows, ids = audit_inputs("NumGLUE-ds")
            chosen = (23,25,9)
            report["trace"] = dict(task="NumGLUE-ds", ids=[rows[i]["id"] for i in chosen],
                                   **control(backend,[ids[i] for i in chosen],device,dtype))
            if device == "cuda":
                report["stress"] = [stress(backend,task) for task in ("Py150","MeetingBank","C-STANCE")]
                report["gpu"] = str(torch.cuda.get_device_properties(0).uuid)
        del backend
        gc.collect()
        if device=="cuda":
            torch.cuda.empty_cache()
    dest = root()/"diagnostics"/"native-cache"/f"{device}.json"
    write(dest, report)
    print(dest, sha(dest))


if __name__ == "__main__":
    cli = ArgumentParser()
    cli.add_argument("device", choices=("cpu","cuda"))
    cli.add_argument("--archived", action="store_true")
    args = cli.parse_args()
    run(args.device, args.archived)
