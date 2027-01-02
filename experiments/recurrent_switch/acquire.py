"""Match loop probes on the same four tasks while acquiring them. Separate manifests and artifacts."""

from contextlib import contextmanager
import argparse
import os
from pathlib import Path

import torch
import transformers
from experiments.ouro_crg_full_sft import common
from experiments.ouro_crg_full_sft.decode import EVAL_BATCH
from experiments.peft_replication.engine import initialize
from experiments.peft_replication import native_generation as native
from experiments.peft_replication.protocol import check
from looplora.run import EVAL_TOKENS
from . import (
    BATCH,
    BUDGETS,
    MASKS,
    ROWS,
    TASKS,
    archive,
    examples,
    free_data,
    free_run,
    run,
)


FOUR = ("0000", "1111", "1100", "0011")


def boundary(task, budget):
    check(task in TASKS and budget in BUDGETS, "Unregistered acquisition")
    own = TASKS[task][0]
    return tuple((j, budget * j // 160) for j in (own - 1, own))


@contextmanager
def private():
    original = os.environ["OS_ROOT"]
    check(Path(original).name != "acquisition", "Nested output")
    os.environ["OS_ROOT"] = str(Path(original) / "acquisition")
    try:
        yield
    finally:
        os.environ["OS_ROOT"] = original


def check_trajectory(spec, n):
    expected = dict(
        tag="ouro-crg",
        method="sequential_lora",
        seed=101,
        rank=8,
        budget=n,
        order="serial",
        optimizer="continuous_adamw",
        outputs={str(n * j // 160): [n, j] for j in range(1, 11)},
    )
    check(all(spec.get(k) == v for k, v in expected.items()), "Wrong training history")


def pair(source, n, task, ids):
    # Bind acquisition stages explicitly. The old switch uses a different, fixed stage map.
    stages = boundary(task, n)
    inventory = archive.inventory(source)

    def file(name):
        key = f"{archive.SERIES}/{n}/{name}"
        p = source / "series" / key
        check(
            key in inventory and common.sha(p) == inventory[key],
            "Inventory mismatch " + name,
        )
        return p

    history = common.read(file("manifest.json"))
    check_trajectory(history, n)
    checkpoints = []
    for j, t in stages:
        p = file(f"records/{t:06d}.json")
        record = common.read(p)
        model = common.sha(file(f"models/{t:06d}.pt"))
        check(
            record["signature"] == common.digest(history)
            and record["stage"] == 1
            and record["step"] == record["optimizer_step"] == t
            and record["examples"] == n * j // 10
            and len(record["factors"]) == 1
            and record["model"] == model,
            "Different training source",
        )
        train = common.sha(p)
        identity = dict(
            tag="ouro-crg",
            method="sequential_lora",
            budget=n,
            task=task,
            cap=EVAL_TOKENS[task],
            k=j,
            step=t,
            model=model,
            ids=ids,
            training_record=train,
        )
        receipts = []
        for kind in ("primary", "replay"):
            rec = common.read(file(f"eval/{t:06d}/{kind}/{task}.json"))
            check(
                rec["rows"] == ROWS
                and dict(identity, kind=kind).items() <= rec["source"].items(),
                "Unknown historical evaluation",
            )
            receipts.append((rec["projection_sha256"], rec["rows_sha256"]))
        check(receipts[0] == receipts[1], "Acquisition endpoint mismatch")
        checkpoints.append(
            dict(
                k=j,
                step=t,
                model=model,
                factors=record["factors"],
                projection=receipts[0][0],
                rows_sha256=receipts[0][1],
                training_record=train,
            )
        )
    check(checkpoints[0]["projection"] != checkpoints[1]["projection"], "Unchanged Q/V")
    return checkpoints


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("teacher", "free", "both"))
    p.add_argument("--budget", type=int, choices=BUDGETS)
    p.add_argument("--task", choices=TASKS)
    cli = p.add_mutually_exclusive_group()
    cli.add_argument("--check-inputs", action="store_true")
    cli.add_argument("--verify", action="store_true")
    args = p.parse_args()
    args.mask = FOUR
    source = (
        Path(os.environ.get("WORK", Path.home() / "looplm-scaling")) / "source"
    ).resolve(strict=True)
    os.environ["LOOPLORA_OURO_SNAPSHOT"] = str(source / "ouro")
    backend = None
    if args.verify or args.check_inputs:
        check(os.environ.get("CUDA_VISIBLE_DEVICES") == "", "Run verification on CPU")
        common.verify_model()
        tok = transformers.AutoTokenizer.from_pretrained(
            source / "ouro", local_files_only=True
        )
    else:
        check(
            os.environ.get("CUDA_VISIBLE_DEVICES") in ("0", "1", "2", "3"),
            "Expected one approved device",
        )
        os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        backend = initialize("ouro-crg")
        native.validate_model(backend)
        check(
            torch.get_float32_matmul_precision() == "highest"
            and not any(p.requires_grad for p in backend.model.parameters()),
            "Unexpected dtype or trainable weights",
        )
        tok = backend.tokenizer
    code = common.digest(
        [common.sha(Path(__file__)), run.code_id(), free_run.code_id()]
    )
    for task in TASKS if args.task is None else [args.task]:
        rows, ids = examples.dev(source, task)
        items = [examples.prepare(tok, task, row) for row in rows]
        parts = free_data.plan(tok, task, rows)
        for n in BUDGETS if args.budget is None else [args.budget]:
            weights = pair(source, n, task, ids)
            base = dict(
                phase="acquisition",
                task=task,
                budget=n,
                position=TASKS[task][0],
                ids_sha256=ids,
                checkpoints=weights,
                code=code,
                base=common.WEIGHT_SHA,
                tokenizer_and_model=common.SNAPSHOT_SHA,
                torch=str(torch.__version__),
                transformers=transformers.__version__,
            )
            if backend is None:
                for stage in weights:
                    archive.weights(source, n, stage)
            if args.mode != "free":
                spec = dict(
                    base,
                    tokens_sha256=common.digest(
                        [(x.encoded.ids, x.encoded.target_ids) for x in items]
                    ),
                    masks=list(MASKS),
                    batch=BATCH,
                )
                if not args.check_inputs:
                    run.cell(source, backend, spec, items, None)
            if args.mode != "teacher":
                refs = {
                    m: free_data.history(source, tok, task, n, stage, rows, parts)
                    for m, stage in zip(free_run.ENDPOINTS, weights, strict=True)
                }
                spec = dict(
                    base,
                    batch=EVAL_BATCH,
                    cap=EVAL_TOKENS[task],
                    cache=native.CACHE,
                    masks=list(FOUR),
                    prompts=common.digest([part.signature for part in parts]),
                )
                if not args.check_inputs:
                    free_run.cell(
                        source,
                        backend,
                        free_run.Panel(tok, spec, rows, parts, refs),
                        args,
                    )
            common.log(
                "acquisition_inputs" if args.check_inputs else "acquisition_cell",
                task=task,
                budget=n,
                mode=args.mode,
                spec=common.digest(base),
            )


if __name__ == "__main__":
    with private():
        main()
