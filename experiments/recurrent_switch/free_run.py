"""Run or audit native greedy Ouro generation one full 256-question mask at a time."""
import argparse
from dataclasses import dataclass, field
from functools import cache
import os
from pathlib import Path
import time

import numpy as np
import torch
import transformers

from experiments.ouro_crg_full_sft import common
from experiments.ouro_crg_full_sft.decode import EVAL_BATCH
from experiments.peft_replication import native_generation as native
from experiments.peft_replication.engine import initialize
from experiments.peft_replication.protocol import REPO, check
from looplora.run import EVAL_TOKENS
from . import BUDGETS, MASKS, TASKS, archive, examples, free_data, free_decode, free_results, run
from .free_results import ENDPOINTS


@dataclass
class Panel:
    tok: object
    spec: dict
    rows: list
    parts: list
    refs: dict
    verified: dict = field(default_factory=dict, init=False)


def arguments(argv=None):
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--task", choices=TASKS, nargs="+", default=list(TASKS))
    cli.add_argument("--budget", type=int, choices=BUDGETS, nargs="+", default=BUDGETS)
    cli.add_argument("--mask", choices=MASKS, nargs="+", default=(*ENDPOINTS, *MASKS[1:-1]))
    mode = cli.add_mutually_exclusive_group()
    mode.add_argument("--check-inputs", action="store_true", help="CPU audit of both historical passes")
    mode.add_argument("--verify", action="store_true", help="CPU audit of history and local generation")
    args = cli.parse_args(argv)
    args.mask = [m for m in ENDPOINTS if m in args.mask] + [m for m in args.mask if m not in ENDPOINTS]
    return args


def code_id():
    lib = Path(transformers.__file__).parent
    hf = ("generation/configuration_utils.py", "generation/utils.py", "cache_utils.py",
          "masking_utils.py", "integrations/sdpa_attention.py")
    local = ["experiments/ouro_crg_full_sft/decode.py", "looplora/crg_scoring.py"]
    local += [f"experiments/recurrent_switch/free_{m}.py" for m in ("run", "decode", "data", "results")]
    return common.digest([run.code_id(), {k: common.sha(REPO / k) for k in local},
                          {k: common.sha(lib / k) for k in hf}])


def differences(expected, saved):
    changes = []
    for i, (old, new) in enumerate(zip(expected, saved, strict=True)):
        if old != new:
            fields = sorted(k for k in old.keys() | new.keys() if old.get(k) != new.get(k))
            changes.append(dict(index=i, fields=fields, expected=old, observed=new))
    return changes


def analyze(panel, mask, payload):
    """Recover the unpadded completion, scores and historical comparisons on CPU."""
    task = panel.spec["task"]
    blocks = payload["sequences"]
    layouts = []
    for part, seqs in zip(panel.parts, blocks, strict=True):
        steps = len(seqs[0])
        layout = native.layout(part.signature, len(part.ids[0]), part.index, steps)
        layouts.append(dict(layout, physical_calls=96 * steps))
    check(layouts == payload["layouts"], "Changed batch, loop trace or cache layout")
    items = free_data.reconstruct(panel.tok, task, panel.rows, panel.parts, blocks)
    values = free_data.metrics(task, panel.rows, items)
    refs = panel.refs[mask] if mask in ENDPOINTS else {}
    diffs = {kind: differences(ref, items) for kind, ref in refs.items()}
    report = dict(rows_sha256=common.digest(items), layouts=layouts, differences=diffs,
                  correct=int(values["correct"].sum()), valid=int(values["format_valid"].sum()),
                  stopped=int(values["stop"].sum()), tokens=int(values["generated_tokens"].sum()),
                  stats=payload["stats"])
    return values, report


def verify(folder, panel, mask):
    if mask in ENDPOINTS:
        # Rehash the files each time. Only skip decoding if both inputs and evidence match.
        files = tuple(common.sha(folder / f"mask-{mask}.{ext}") for ext in ("json", "json.gz", "npz"))
        stamp = folder.resolve(), common.digest(panel.spec), files
        cached = panel.verified.get(mask)
        if cached is not None and stamp == cached[0]:
            return cached[1]
    stored, receipt = free_results.load_mask(folder, mask, panel.spec, allow_failed=True)
    payload = free_results.raw(folder, mask, panel.spec)
    scores, report = analyze(panel, mask, payload)
    check(all(np.array_equal(scores[k], stored[k], equal_nan=True) for k in scores),
          "Generated scores do not match tokens")
    check(receipt["report"] == report, "Generation report differs from token replay")
    check(receipt["status"] == "passed", f"Historical endpoint {mask} mismatch")
    if mask in ENDPOINTS:
        panel.verified[mask] = stamp, report
    return report


def process(folder, panel, mask, produce):
    """Seal raw tokens before scoring. Never discard a mismatch or retry over evidence."""
    if mask not in ENDPOINTS:
        for endpoint in ENDPOINTS:
            try:
                verify(folder, panel, endpoint)
            except FileNotFoundError as error:
                raise ValueError(f"Missing or interrupted endpoint {endpoint}. Run --mask 0000 1111") from error
    if produce is None:
        return verify(folder, panel, mask)
    if mask in ENDPOINTS:
        for endpoint in ENDPOINTS:
            if endpoint != mask and (folder / f"mask-{endpoint}.json").exists():
                verify(folder, panel, endpoint)
    with common.lock(folder / f"mask-{mask}.lock"):
        if not (folder / f"mask-{mask}.json").exists():
            if not (folder / f"mask-{mask}.json.gz").exists():
                free_results.save_raw(folder, mask, panel.spec, produce(mask))
            payload = free_results.raw(folder, mask, panel.spec)
            values, report = analyze(panel, mask, payload)
            free_results.seal(folder, mask, panel.spec, values, report)
        return verify(folder, panel, mask)


def generator(source, backend, spec, parts):
    @cache
    def arms():
        return [archive.materialized(backend, archive.weights(source, spec["budget"], stage),
                                     stage["projection"]) for stage in spec["checkpoints"]]

    def produce(mask):
        start = time.perf_counter()
        torch.cuda.reset_peak_memory_stats()
        blocks = [free_decode.generate_batch(backend, arms(), mask, part, spec["cap"]) for part in parts]
        sequences, layouts = zip(*blocks, strict=True)
        stats = dict(seconds=time.perf_counter() - start, peak_bytes=torch.cuda.max_memory_allocated(),
                     device=torch.cuda.get_device_name(), uuid=str(torch.cuda.get_device_properties(0).uuid))
        return dict(sequences=list(sequences), layouts=list(layouts), stats=stats)

    return produce


def cell(source, backend, panel, args):
    spec = panel.spec
    folder = Path(os.environ["OS_ROOT"]) / "switch-generation" / str(spec["budget"]) / spec["task"]
    check(not folder.resolve().is_relative_to(REPO) and not folder.resolve().is_relative_to(source),
          "Choose a private output directory outside the repository and source archive")
    produce = None if args.verify else generator(source, backend, spec, panel.parts)
    for mask in args.mask:
        report = process(folder, panel, mask, produce)
        common.log("free_verified", task=spec["task"], budget=spec["budget"], mask=mask,
                   correct=report["correct"], valid=report["valid"], stopped=report["stopped"],
                   tokens=report["tokens"], seconds=report["stats"]["seconds"])
    if set(args.mask) == set(MASKS):
        free_results.read_cell(folder)


def main():
    args = arguments()
    source = (Path(os.environ.get("WORK", Path.home() / "looplm-scaling")) / "source").resolve(strict=True)
    os.environ["LOOPLORA_OURO_SNAPSHOT"] = str(source / "ouro")
    backend = None
    if args.check_inputs or args.verify:
        common.verify_model()
        tok = transformers.AutoTokenizer.from_pretrained(source / "ouro", local_files_only=True)
    else:
        os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        backend = initialize("ouro-crg")
        native.validate_model(backend)
        check(torch.get_float32_matmul_precision() == "highest"
              and not any(p.requires_grad for p in backend.model.parameters()), "Wrong merge or freeze mode")
        tok = backend.tokenizer
    code = code_id()
    for task in args.task:
        rows, ids = examples.dev(source, task)
        parts = free_data.plan(tok, task, rows)
        for budget in args.budget:
            pair = archive.checkpoints(source, budget, task, ids)
            refs = {m: free_data.history(source, tok, task, budget, stage, rows, parts)
                    for m, stage in zip(ENDPOINTS, pair, strict=True)}
            spec = dict(task=task, budget=budget, position=TASKS[task][0], ids_sha256=ids, checkpoints=pair,
                        batch=EVAL_BATCH, cap=EVAL_TOKENS[task], cache=native.CACHE, code=code,
                        base=common.WEIGHT_SHA, tokenizer_and_model=common.SNAPSHOT_SHA,
                        prompts=common.digest([p.signature for p in parts]),
                        torch=str(torch.__version__), transformers=transformers.__version__)
            if backend is None:
                for stage in pair:
                    archive.weights(source, budget, stage)
            common.log("free_inputs", task=task, budget=budget, spec=common.digest(spec))
            if not args.check_inputs:
                cell(source, backend, Panel(tok, spec, rows, parts, refs), args)


if __name__ == "__main__":
    main()
