"""Rerun the four registered paths. Decompose interaction on the same target positions."""

from argparse import ArgumentParser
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
from . import (
    CHUNK,
    BATCH,
    ROWS,
    TASKS,
    BUDGETS,
    MATRICES,
    MASKS,
    archive,
    examples,
    intervention,
    run,
    results,
    acquire,
)
from . import path_metrics as metrics


def fixed(b, logits):
    ref = logits[0].clone()
    ids = torch.arange(len(b.gold), device=ref.device)
    ref[ids, b.gold] = -torch.inf
    rival = ref.argmax(dim=-1)
    check(not torch.any(rival == b.gold), "Rival is the answer")
    return [z[ids, b.gold].float() - z[ids, rival].float() for z in logits]


def additive(rows):
    b, e, later, _ = rows
    return e.float() + later.float() - b.float()


def capture(backend, batch, arms, mask):
    norm = backend.model.model.norm
    seen = []

    def store(module, args):
        seen.append(args[0].clone() if len(seen) == 3 else None)

    with intervention.switched(backend, *arms, mask, batch.ids.shape[1]):
        hook = norm.register_forward_pre_hook(store)
        try:
            (h,) = backend.hidden_at_depths(batch.ids, batch.attention, (4,))
        finally:
            hook.remove()
    check(
        len(seen) == 4 and torch.equal(norm(seen[-1]), h),
        "Wrong terminal normalization input",
    )
    return seen[-1], h


def readouts(backend, b, states):
    norm = backend.model.model.norm

    def targets(v):
        return v[b.row, b.pos]

    raw, normed = zip(*states, strict=True)
    kind = raw[0].dtype
    check(
        len(raw) == 4
        and all(v.dtype == kind and v.shape == raw[0].shape for v in (*raw, *normed)),
        "Inconsistent hidden states",
    )
    logits = [backend.project(targets(h)) for h in normed]
    margins = fixed(b, logits)
    raw_add = additive(raw)
    values = [examples.score(b, z) for z in logits]
    values.append(examples.score(b, additive(logits)))
    del logits
    v = targets(additive(normed).to(kind))
    values.append(examples.score(b, backend.project(v)))
    v = targets(norm(raw_add.to(kind)))
    values.append(examples.score(b, backend.project(v)))

    def rms(x):
        return x.float().square().mean(-1).sqrt()

    magnitudes = [rms(targets(h).float() - targets(raw[0]).float()) for h in raw[1:]]
    magnitudes.append(rms(targets(raw[-1]).float() - targets(raw_add)))
    out = {}
    for field in ("answer", "digit", "syntax"):
        if field not in b.masks:
            continue
        keep = b.masks[field]

        def average(x):
            return x[b.grid].double().masked_fill(~keep, 0.0).sum(1) / keep.sum(1)

        columns = [d[field + "_logp"] for d in values] + [
            average(r) for r in (*margins, *magnitudes)
        ]
        out[field] = torch.stack(columns, dim=1).cpu().numpy()
    return out


@torch.inference_mode()
def probe(backend, b, arms):
    traced = [capture(backend, b, arms, m) for m in metrics.MASKS]
    return readouts(backend, b, traced)


def home(root, phase, n, task):
    src = root / "acquisition" if phase == "acquisition" else root
    return src / "switch" / str(n) / task, root / "switch-path" / phase / str(n) / task


def validate(out, task, teacher):
    fields = {"answer", "digit", "syntax"} if task in MATRICES else {"answer"}
    check(
        set(out) == fields and all(len(v) == ROWS for v in out.values()),
        "Incomplete path probe",
    )
    for k, x in out.items():
        metrics.validate_pair(x, teacher[k + "_logp"])
    if task in MATRICES:

        def accumulated(key):
            return out[key] * teacher["n_" + key][:, None]

        check(
            np.allclose(
                accumulated("answer"),
                accumulated("digit") + accumulated("syntax"),
                rtol=0,
                atol=1e-8,
            ),
            "Inconsistent digit split",
        )


def compute(source, backend, spec, items):
    pair = [
        archive.materialized(
            backend, archive.weights(source, spec["budget"], s), s["projection"]
        )
        for s in spec["checkpoints"]
    ]
    batch_outputs = []
    order = run.partition(items)
    for ix in order.reshape(-1, BATCH):
        b = examples.batch([items[i] for i in ix], "cuda")
        batch_outputs.append(probe(backend, b, pair))
    sorted_indices = np.argsort(order.ravel())
    return {
        k: np.concatenate([d[k] for d in batch_outputs])[sorted_indices]
        for k in batch_outputs[0]
    }


def process(folder, meta, teacher, producer):
    data = folder / "values.npz"
    file = folder / "receipt.json"
    if producer is not None and not file.is_file():
        with common.lock(folder / "cell.lock"):
            check(not file.exists(), "Cell already sealed")
            start = time.perf_counter()
            out = producer()
            validate(out, meta["task"], teacher)
            with common.atomic(data) as tmp, tmp.open("wb") as stream:
                np.savez_compressed(stream, **out)
            common.write(
                file,
                dict(
                    meta=meta,
                    array=common.sha(data),
                    seconds=time.perf_counter() - start,
                    device=torch.cuda.get_device_name(),
                    uuid=str(torch.cuda.get_device_properties(0).uuid),
                ),
            )
    receipt = common.read(file)
    check(
        receipt["meta"] == meta
        and common.sha(data) == receipt["array"]
        and receipt["seconds"] > 0,
        "Stale path run",
    )
    with np.load(data, allow_pickle=False) as z:
        validate(dict(z), meta["task"], teacher)
    return receipt


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("acquisition", "later"))
    parser.add_argument("--task", choices=TASKS)
    parser.add_argument("--budget", type=int, choices=BUDGETS)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--verify", action="store_true")
    modes.add_argument("--check-inputs", action="store_true")
    cli = parser.parse_args()
    source = (
        Path(os.environ.get("WORK", Path.home() / "looplm-scaling")) / "source"
    ).resolve(strict=True)
    os.environ["LOOPLORA_OURO_SNAPSHOT"] = str(source / "ouro")
    root = Path(os.environ["OS_ROOT"])
    backend = None
    if cli.check_inputs or cli.verify:
        check(os.environ.get("CUDA_VISIBLE_DEVICES") == "", "CPU only")
        common.verify_model()
        tok = transformers.AutoTokenizer.from_pretrained(
            source / "ouro", local_files_only=True
        )
    else:
        check(
            os.environ.get("CUDA_VISIBLE_DEVICES") in ("0", "1", "2", "3"),
            "One assigned GPU",
        )
        os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        backend = initialize("ouro-crg")
        validate_model(backend)
        check(
            torch.get_float32_matmul_precision() == "highest"
            and not any(p.requires_grad for p in backend.model.parameters()),
            "Wrong evaluation mode",
        )
        tok = backend.tokenizer
    own = cli.phase == "acquisition"
    expected = (
        common.digest(
            [
                common.sha(Path(acquire.__file__)),
                run.code_id(),
                acquire.free_run.code_id(),
            ]
        )
        if own
        else run.code_id()
    )
    code = common.digest(
        [expected, common.sha(Path(__file__)), common.sha(Path(metrics.__file__))]
    )
    for task in [cli.task] if cli.task else TASKS:
        rows, ids = examples.dev(source, task)
        items = [examples.prepare(tok, task, r) for r in rows]
        tokens = common.digest([(x.encoded.ids, x.encoded.target_ids) for x in items])
        for n in [cli.budget] if cli.budget else BUDGETS:
            stages = (acquire.pair if own else archive.checkpoints)(
                source, n, task, ids
            )
            if backend is None:
                for s in stages:
                    archive.weights(source, n, s)
            d, folder = home(root, cli.phase, n, task)
            check(
                not folder.resolve().is_relative_to(REPO)
                and not folder.resolve().is_relative_to(source),
                "Private output required",
            )
            spec = dict(
                task=task,
                budget=n,
                position=TASKS[task][0],
                ids_sha256=ids,
                tokens_sha256=tokens,
                masks=list(MASKS),
                batch=BATCH,
                code=expected,
                base=common.WEIGHT_SHA,
                tokenizer_and_model=common.SNAPSHOT_SHA,
                checkpoints=stages,
                torch=str(torch.__version__),
                transformers=transformers.__version__,
            )
            if own:
                spec["phase"] = cli.phase
            for i, ix in enumerate(run.partition(items)):
                results.load_chunk(d, i, spec, ix)
            teacher = results.read_cell(d)
            meta = dict(
                task=task,
                budget=n,
                phase=cli.phase,
                code=code,
                masks=list(metrics.MASKS),
                teacher=common.digest(spec),
                receipts=common.digest(
                    [common.sha(d / f"chunk-{j}.json") for j in range(ROWS // CHUNK)]
                ),
                columns=list(metrics.COLUMNS),
            )
            if not cli.check_inputs:
                r = process(
                    folder,
                    meta,
                    teacher,
                    None
                    if backend is None
                    else lambda: compute(source, backend, spec, items),
                )
                common.log(
                    "path_verified",
                    phase=cli.phase,
                    task=task,
                    budget=n,
                    seconds=round(r["seconds"], 2),
                )
            else:
                common.log("path_inputs", phase=cli.phase, task=task, budget=n)


if __name__ == "__main__":
    main()
