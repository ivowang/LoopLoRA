"""Run or verify the frozen 4-loop Ouro Q/V switch, optionally one cell or chunk."""
import argparse
from copy import deepcopy
from functools import cache
import os
from pathlib import Path
import time

import numpy as np
import torch
import transformers

from experiments.ouro_crg_full_sft import common
from experiments.peft_replication.engine import initialize
from experiments.peft_replication.native_generation import validate_model
from experiments.peft_replication.protocol import REPO, check
from . import BATCH, BUDGETS, CHUNK, MASKS, ROWS, TASKS, archive, examples, intervention, results


def arguments(argv=None):
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--budget", type=int, choices=BUDGETS)
    cli.add_argument("--task", choices=TASKS)
    cli.add_argument("--chunk", type=int, choices=range(ROWS // CHUNK))
    mode = cli.add_mutually_exclusive_group()
    mode.add_argument("--check-inputs", action="store_true", help="CPU only, authenticate inputs and factors")
    mode.add_argument("--verify", action="store_true", help="CPU only, also verify existing results")
    return cli.parse_args(argv)


def code_id():
    names = ["looplora/backends.py", "looplora/training.py", "looplora/run.py",
             "experiments/peft_replication/engine.py", "experiments/peft_replication/protocol.py",
             "experiments/peft_replication/native_generation.py", "experiments/ouro_peft_order/replay.py",
             "experiments/ouro_crg_full_sft/model.py", "experiments/ouro_crg_full_sft/common.py",
             "experiments/inflora_scaling/merge.py", "experiments/inflora_scaling/evaluate.py",
             "experiments/inflora_scaling/ledger.py"]
    names += [f"experiments/recurrent_switch/{module}.py" for module in
              ("__init__", "archive", "examples", "intervention", "results", "run")]
    return common.digest({name: common.sha(REPO / name) for name in names})


def partition(items):
    check(len(items) == ROWS, "Wrong row count")
    order = sorted(range(ROWS), key=lambda i: len(items[i].encoded.ids))
    return np.asarray(order, dtype=np.int64).reshape(-1, CHUNK)


def measure(backend, arms, items, index, device):
    values, tokens, targets = [], 0, 0
    for start in range(0, CHUNK, BATCH):
        part = examples.batch([items[i] for i in index[start:start + BATCH]], device)
        values.append(intervention.probe(backend, part, *arms))
        tokens += part.ids.numel()
        targets += len(part.gold)
    data = {k: np.concatenate([v[k] for v in values]) for k in values[0]}
    return dict(index=index, **data), dict(padded_tokens=tokens, target_tokens=targets,
                                          forwards=len(values) * (len(MASKS) + 3))


def process(folder, j, spec, index, compute):
    if compute is None or (folder / f"chunk-{j}.json").exists():
        results.load_chunk(folder, j, spec, index)
        return
    with common.lock(folder / f"chunk-{j}.lock"):
        if not (folder / f"chunk-{j}.json").exists():
            start = time.perf_counter()
            data, stats = compute()
            check(np.array_equal(index, data["index"]), "Wrong output index")
            stats.update(seconds=time.perf_counter() - start)
            results.save_chunk(folder, j, spec, data, stats)
            common.log("switch_chunk", task=spec["task"], budget=spec["budget"], chunk=j, **stats)
        else:
            results.load_chunk(folder, j, spec, index)


def cell(source, backend, spec, items, chunk):
    budget, pair = spec["budget"], spec["checkpoints"]
    folder = Path(os.environ["OS_ROOT"]) / "switch" / str(budget) / spec["task"]
    check(not folder.resolve().is_relative_to(REPO) and not folder.resolve().is_relative_to(source),
          "Use a private output directory outside the repository and source archive")

    @cache
    def resident():
        before, after = [archive.materialized(backend, archive.weights(source, budget, item),
                                              item["projection"]) for item in pair]
        return before, after, deepcopy(before)

    for j, index in enumerate(partition(items)):
        if chunk is None or j == chunk:
            def compute(ix=index):
                data, stats = measure(backend, resident(), items, ix, "cuda")
                stats.update(device=torch.cuda.get_device_name(), peak_bytes=torch.cuda.max_memory_allocated())
                return data, stats
            process(folder, j, spec, index, compute if backend is not None else None)
    if chunk is None:
        results.read_cell(folder)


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
        validate_model(backend)
        check(torch.get_float32_matmul_precision() == "highest"
              and not any(p.requires_grad for p in backend.model.parameters()), "Wrong merge or freeze mode")
        tok = backend.tokenizer
    code = code_id()
    for task in (TASKS if args.task is None else (args.task,)):
        data, ids = examples.dev(source, task)
        items = [examples.prepare(tok, task, row) for row in data]
        encoded = common.digest([(x.encoded.ids, x.encoded.target_ids) for x in items])
        for budget in (BUDGETS if args.budget is None else (args.budget,)):
            pair = archive.checkpoints(source, budget, task, ids)
            spec = dict(task=task, budget=budget, position=TASKS[task][0], ids_sha256=ids,
                        tokens_sha256=encoded, masks=list(MASKS), batch=BATCH, code=code,
                        base=common.WEIGHT_SHA, tokenizer_and_model=common.SNAPSHOT_SHA,
                        checkpoints=pair, torch=str(torch.__version__), transformers=transformers.__version__)
            if backend is None:
                for item in pair:
                    archive.weights(source, budget, item)
            if not args.check_inputs:
                cell(source, backend, spec, items, args.chunk)
            common.log("switch_inputs" if args.check_inputs else "switch_verified",
                       task=task, budget=budget, chunk=args.chunk, spec=common.digest(spec))


if __name__ == "__main__":
    main()
