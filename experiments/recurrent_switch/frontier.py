"""Complete one matched update. Neither previous panel nor training data is modified."""

import argparse
import os
from pathlib import Path
import time

import torch
import transformers
from experiments.ouro_crg_full_sft import common
from experiments.ouro_crg_full_sft.decode import EVAL_BATCH
from experiments.peft_replication import native_generation as native
from experiments.peft_replication.engine import initialize
from experiments.peft_replication.protocol import REPO, check
from looplora.run import EVAL_TOKENS
from . import (
    BUDGETS,
    MASKS,
    TASKS,
    acquire,
    archive,
    examples,
    free_data,
    free_decode,
    free_results,
    free_run,
    local_run,
    local_controls as ctrl,
    frontier_weights as fw,
)
from .free_results import ENDPOINTS

PAIR = ("binary_alternation", "binary_matrix")
MIDDLE = tuple(f"u{t}" for t in range(1, 8))
ALL = MASKS + MIDDLE


def extras(task):
    check(task in PAIR, "Not a matched update")
    existing = MASKS if task == PAIR[0] else ctrl.FOUR
    return tuple(k for k in ALL if k not in existing)


def route(policy):
    check(policy in extras(PAIR[1]), "Only supplementary conditions")
    # The 1010 control exercises the same cache instrumentation with identical Q/V.
    return ("1010", int(policy[1])) if policy in MIDDLE else (policy, None)


def supplement(panel, policy, meta):
    m, t = route(policy)
    projection = None if t is None else meta[t]["projection"]
    hashes = (
        [meta[0]["projection"], meta[-1]["projection"]]
        if t is None
        else [projection] * 2
    )
    new = dict(
        version="transition-2-3-v1",
        parent=common.digest(panel.spec),
        code=common.digest([common.sha(Path(__file__)), common.sha(Path(fw.__file__))]),
        policy=policy,
        route=m,
        t=t,
        arms=hashes,
        projection=projection,
        grid=meta,
    )
    return free_run.Panel(
        panel.tok, dict(panel.spec, frontier=new), panel.rows, panel.parts, {}
    )


def record(folder, panel, mask, produce):
    """Verify the receipt against the full policy even when the trace ID is shared."""

    def verify():
        report = free_run.verify(folder, panel, mask)
        ctrl.check_device(panel.spec, report["stats"])
        return report

    check(
        mask == panel.spec["frontier"]["route"] and mask not in ENDPOINTS,
        "Route mismatch",
    )
    if produce is None:
        return verify()
    with common.lock(folder / "panel.lock"):
        if not (folder / f"mask-{mask}.json").exists():
            if not (folder / f"mask-{mask}.json.gz").exists():
                packet = produce()
                ctrl.check_device(panel.spec, packet["stats"])
                free_results.save_raw(folder, mask, panel.spec, packet)
            payload = free_results.raw(folder, mask, panel.spec)
            ctrl.check_device(panel.spec, payload["stats"])
            scores, report = free_run.analyze(panel, mask, payload)
            free_results.seal(folder, mask, panel.spec, scores, report)
        return verify()


def checked_panel(root, source, tok, task, n, device):
    """Rebuild the local spec and replay every existing token panel and control."""
    own = task == PAIR[1]
    phase = "acquisition" if own else "later"
    folder = ctrl.location(root, phase, n, task)
    rows, ids = examples.dev(source, task)
    parts = free_data.plan(tok, task, rows)
    stages = (acquire.pair if own else archive.checkpoints)(source, n, task, ids)
    refs = {
        m: free_data.history(source, tok, task, n, s, rows, parts)
        for m, s in zip(ENDPOINTS, stages, strict=True)
    }
    code = common.digest(
        [common.sha(Path(mod.__file__)) for mod in (local_run, ctrl, acquire)]
        + [free_run.code_id()]
    )
    spec = dict(
        task=task,
        budget=n,
        position=TASKS[task][0],
        ids_sha256=ids,
        checkpoints=stages,
        batch=EVAL_BATCH,
        cap=EVAL_TOKENS[task],
        cache=native.CACHE,
        code=code,
        base=common.WEIGHT_SHA,
        tokenizer_and_model=common.SNAPSHOT_SHA,
        prompts=common.digest([p.signature for p in parts]),
        torch=str(torch.__version__),
        transformers=transformers.__version__,
        protocol=ctrl.PROTOCOL,
        phase=phase,
        masks=list(ctrl.FOUR if own else MASKS),
    )
    base = free_run.Panel(tok, spec, rows, parts, refs)
    result = local_run.controls(folder, base, None, active_device=device)
    for m in spec["masks"]:
        report = free_run.verify(folder, result, m)
        ctrl.check_device(result.spec, report["stats"])
        if m in ENDPOINTS:
            native_packet = free_results.raw(
                folder / "native", m, dict(spec, control_kind="native")
            )
            routed = free_results.raw(folder, m, result.spec)
            check(
                all(native_packet[k] == routed[k] for k in ("sequences", "layouts")),
                "Control differs",
            )
    return result


def uniform(backend, panel, t, grid, meta):
    clock = time.perf_counter()
    torch.cuda.reset_peak_memory_stats()
    arm = fw.on_card(backend, grid[t], meta[t]["projection"])
    blocks = [
        free_decode.generate_batch(
            backend,
            (arm, arm),
            panel.spec["frontier"]["route"],
            part,
            panel.spec["cap"],
        )
        for part in panel.parts
    ]
    seqs, layouts = zip(*blocks, strict=True)
    stats = dict(
        seconds=time.perf_counter() - clock,
        peak_bytes=torch.cuda.max_memory_allocated(),
        device=torch.cuda.get_device_name(),
        uuid=str(torch.cuda.get_device_properties(0).uuid),
    )
    return dict(sequences=list(seqs), layouts=list(layouts), stats=stats)


def process(root, source, n, panels, grid, meta, backend):
    for base in panels:
        task = base.spec["task"]
        generate = (
            None
            if backend is None
            else free_run.generator(source, backend, base.spec, base.parts)
        )
        for policy in extras(task):
            folder = root / "frontier" / str(n) / task / policy
            check(
                not folder.resolve().is_relative_to(REPO)
                and not folder.resolve().is_relative_to(source),
                "Private output required",
            )
            m, t = route(policy)
            panel = supplement(base, policy, meta)

            def produce(t=t, m=m, panel=panel, generate=generate):
                if t is None:
                    return generate(m)
                return uniform(backend, panel, t, grid, meta)

            report = record(folder, panel, m, None if backend is None else produce)
            common.log(
                "transition_verified",
                task=task,
                budget=n,
                policy=policy,
                correct=report["correct"],
                seconds=round(report["stats"]["seconds"], 3),
            )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check-inputs", action="store_true")
    mode.add_argument("--verify", action="store_true")
    parser.add_argument("--budget", choices=BUDGETS, type=int)
    args = parser.parse_args()
    root = Path(os.environ["OS_ROOT"]).resolve(strict=True)
    source = (
        Path(os.environ.get("WORK", Path.home() / "looplm-scaling")) / "source"
    ).resolve(strict=True)
    os.environ["LOOPLORA_OURO_SNAPSHOT"] = str(source / "ouro")
    backend = device = None
    if args.check_inputs or args.verify:
        check(os.environ.get("CUDA_VISIBLE_DEVICES") == "", "CPU only")
        common.verify_model()
        tok = transformers.AutoTokenizer.from_pretrained(
            source / "ouro", local_files_only=True
        )
    else:
        check(
            os.environ.get("CUDA_VISIBLE_DEVICES") in ("0", "1", "2", "3"),
            "One card only",
        )
        check(
            os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID") == "PCI_BUS_ID"
            and os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
            == ":4096:8",
            "Use the same device order and cuBLAS configuration as the controls",
        )
        backend = initialize("ouro-crg")
        native.validate_model(backend)
        check(
            torch.cuda.get_device_name() == ctrl.DEVICE
            and not any(p.requires_grad for p in backend.model.parameters()),
            "Expected frozen model on original card",
        )
        tok = backend.tokenizer
        device = str(torch.cuda.get_device_properties(0).uuid)
    for n in [args.budget] if args.budget else BUDGETS:
        panels = [checked_panel(root, source, tok, task, n, device) for task in PAIR]
        fw.same_pair(*panels)
        grid, meta = fw.grid(source, n, panels[0].spec["checkpoints"])
        common.log(
            "projection_audit",
            budget=n,
            grid=common.digest(meta),
            half=round(meta[4]["projected"], 5),
            off_axis=round(meta[4]["off_axis"], 5),
        )
        if not args.check_inputs:
            process(root, source, n, panels, grid, meta, backend)
        del grid


if __name__ == "__main__":
    main()
