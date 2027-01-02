"""Compare static, identical-weights switching and the two real arms on one card.

This is a distinct experimental population. Nothing in switch-generation is
modified. The 5090 histories are verified and their disagreements are retained.
"""

import argparse
from contextlib import nullcontext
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

from . import (
    BUDGETS,
    TASKS,
    MASKS,
    acquire,
    archive,
    examples,
    free_data,
    free_decode,
    free_run,
    free_results,
    local_controls as control,
)
from .free_results import ENDPOINTS
from .intervention import installed


@torch.inference_mode()
def reference(source, backend, panel, mask, kind):
    """A static no-switch arm and a 1010 switch over two separately merged copies."""
    start = time.monotonic()
    spec = panel.spec
    stage = spec["checkpoints"][ENDPOINTS.index(mask)]

    def copy():
        return archive.materialized(
            backend, archive.weights(source, spec["budget"], stage), stage["projection"]
        )

    arm = copy()
    blocks = []
    if kind == "native":
        with installed(backend, arm):
            for part in panel.parts:
                ids = torch.tensor(part.ids, device="cuda")
                attention = torch.tensor(part.attention, device="cuda")
                width = ids.shape[1]
                output = native.generate(backend, ids, attention, spec["cap"])
                seq = output.sequences[:, width:]
                layout = native.layout(part.signature, width, part.index, seq.shape[1])
                blocks.append(
                    (seq.tolist(), dict(layout, physical_calls=24 * len(backend.calls)))
                )
                del output
    else:
        check(kind == "null", "Unknown control")
        arms = [arm, copy()]
        check(
            all(
                x is not y and x.weight.data_ptr() != y.weight.data_ptr()
                for x, y in zip(*arms, strict=True)
            ),
            "Expected distinct projection modules",
        )
        blocks = [
            free_decode.generate_batch(backend, arms, "1010", p, spec["cap"])
            for p in panel.parts
        ]
    seqs, layouts = zip(*blocks, strict=True)
    return dict(
        sequences=list(seqs),
        layouts=list(layouts),
        stats=dict(
            device=torch.cuda.get_device_name(),
            uuid=str(torch.cuda.get_device_properties(0).uuid),
            seconds=time.monotonic() - start,
        ),
    )


def controls(folder, panel, produce, *, active_device=None):
    """Never use the historical endpoint score as an on-device reference."""
    refs = {}
    evidence = {}
    device = active_device
    stages = []
    check(panel.spec["protocol"] == control.PROTOCOL, "Missing protocol version")
    for mask, stage in zip(ENDPOINTS, panel.spec["checkpoints"], strict=True):
        native_items = {}
        records = {}
        first = None
        for kind, role in zip(control.KINDS, ("primary", "replay"), strict=True):
            d = folder / kind
            spec = dict(panel.spec, control_kind=kind)
            p = d / f"mask-{mask}.json.gz"
            if not p.exists() and produce is not None:
                packet = produce(mask, kind)
                device = device or packet["stats"]["uuid"]
                control.check_device(dict(device_uuid=device), packet["stats"])
                free_results.save_raw(d, mask, spec, packet)
            raw = free_results.raw(d, mask, spec)
            records[kind] = common.sha(p)
            device = device or raw["stats"]["uuid"]
            control.check_device(dict(device_uuid=device), raw["stats"])
            _, report = free_run.analyze(panel, mask, raw)
            native_items[role] = free_data.reconstruct(
                panel.tok, spec["task"], panel.rows, panel.parts, raw["sequences"]
            )
            if first is None:
                first = raw
            else:
                check(
                    first["sequences"] == raw["sequences"]
                    and first["layouts"] == raw["layouts"]
                    and native_items["primary"] == native_items["replay"],
                    "Inconsistent local controls",
                )
        p = folder / "comparisons" / f"mask-{mask}.json"
        if not p.exists() and produce is not None:
            common.write(p, report)
        check(common.read(p) == report, "Changed control comparison")
        refs[mask] = native_items
        stages.append(dict(stage, rows_sha256=report["rows_sha256"]))
        evidence[mask] = dict(
            **records,
            rows_sha256=report["rows_sha256"],
            historical_rows=stage["rows_sha256"],
            comparison=common.sha(p),
        )
    spec = dict(
        panel.spec,
        checkpoints=stages,
        historical_checkpoints=panel.spec["checkpoints"],
        controls=evidence,
        device_uuid=device,
    )
    control.audit(folder, spec)
    return free_run.Panel(panel.tok, spec, panel.rows, panel.parts, refs)


FIRST = ("later", "isomorphic_strings", 16000)
RECEIPTS = {
    "0000": "7a1afaebe55acae06667248ef4c9524c399dcd3fd859b12e4dec5df16b9cefad",
    "1111": "3f11ea9e920459090fc4a4c61ef5c5b725790bff2c294110052dbf5ecf300e98",
}


def prior_packets(root, panel, active_device):
    """Validate the successful and failed cross-device receipts. Never reseal either."""
    original = Path(root) / "switch-generation" / "16000" / "isomorphic_strings"
    prior = {
        k: v for k, v in panel.spec.items() if k not in {"protocol", "phase", "masks"}
    }
    prior["code"] = free_run.code_id()
    records = {}
    reference_panel = free_run.Panel(
        panel.tok, prior, panel.rows, panel.parts, panel.refs
    )
    for m, expected in zip(ENDPOINTS, (0, 2), strict=True):
        check(
            common.sha(original / f"mask-{m}.json") == RECEIPTS[m],
            "Changed first receipt",
        )
        scores, receipt = free_results.load_mask(original, m, prior, allow_failed=True)
        old = free_results.raw(original, m, prior)
        reconstructed, report = free_run.analyze(reference_panel, m, old)
        check(
            receipt["report"] == report
            and all(
                np.array_equal(scores[k], reconstructed[k], equal_nan=True)
                for k in scores
            )
            and (receipt["status"] == "passed") == (expected == 0)
            and len(report["differences"]["primary"]) == expected,
            "Changed first comparison",
        )
        active_device = active_device or old["stats"]["uuid"]
        control.check_device(dict(device_uuid=active_device), old["stats"])
        records[m] = old
    return records


def plan(phase, task, budget, check_inputs, endpoints_only):
    if not check_inputs:
        yield (*FIRST, True)
    for t in [task] if task else TASKS:
        for n in [budget] if budget else BUDGETS:
            if not (endpoints_only and not check_inputs and (phase, t, n) == FIRST):
                yield phase, t, n, endpoints_only


def run_cell(source, backend, panel, endpoints_only, previous):
    spec = panel.spec
    root = Path(os.environ["OS_ROOT"])
    folder = control.location(root, spec["phase"], spec["budget"], spec["task"])
    check(
        not folder.resolve().is_relative_to(REPO)
        and not folder.resolve().is_relative_to(source),
        "Output must be private",
    )
    meta = dict(phase=spec["phase"], task=spec["task"], budget=spec["budget"])
    with common.lock(folder / "cell.lock") if backend is not None else nullcontext():
        device_panel = controls(
            folder,
            panel,
            None
            if backend is None
            else lambda m, kind: reference(source, backend, panel, m, kind),
            active_device=str(torch.cuda.get_device_properties(0).uuid)
            if backend is not None
            else None,
        )
        current = device_panel.spec
        summary = control.audit(folder, current)
        common.log(
            "local_controls",
            **meta,
            before=summary["0000"],
            after=summary["1111"],
            same=summary["same"],
        )
        produce = None
        if backend is not None:
            generate = free_run.generator(source, backend, current, panel.parts)

            def produce(m):
                packet = generate(m)
                control.check_device(current, packet["stats"])
                return packet

        masks = (
            ENDPOINTS
            if endpoints_only
            else (*ENDPOINTS, *(m for m in spec["masks"] if m not in ENDPOINTS))
        )
        for m in masks:
            report = free_run.process(folder, device_panel, m, produce)
            control.check_device(current, report["stats"])
            if m in ENDPOINTS:
                static = free_results.raw(
                    folder / "native", m, dict(spec, control_kind="native")
                )
                routed = free_results.raw(folder, m, current)
                check(
                    routed["sequences"] == static["sequences"]
                    and routed["layouts"] == static["layouts"]
                    and report["correct"] == summary[m]["local"],
                    "Static and routed decodes differ",
                )
                if previous is not None:
                    control.check_device(current, previous[m]["stats"])
                    check(
                        all(
                            routed[k] == previous[m][k]
                            for k in ("sequences", "layouts")
                        ),
                        "First attempted panel no longer reproducible",
                    )
                    common.log(
                        "prior_observation_reproduced",
                        mask=m,
                        changes=summary[m]["changes"],
                    )
            common.log(
                "local_verified",
                **meta,
                mask=m,
                correct=report["correct"],
                valid=report["valid"],
                stopped=report["stopped"],
                seconds=round(report["stats"]["seconds"], 3),
            )
        if set(masks) == set(MASKS):
            free_results.read_cell(folder)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("acquisition", "later"))
    parser.add_argument("--budget", type=int, choices=BUDGETS)
    parser.add_argument("--task", choices=TASKS)
    parser.add_argument("--endpoints-only", action="store_true")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--verify", action="store_true")
    group.add_argument("--check-inputs", action="store_true")
    args = parser.parse_args()
    check(acquire.FOUR == control.FOUR, "Changed acquisition masks")
    source = (
        Path(os.environ.get("WORK", Path.home() / "looplm-scaling")) / "source"
    ).resolve(strict=True)
    os.environ["LOOPLORA_OURO_SNAPSHOT"] = str(source / "ouro")
    backend = None
    if args.check_inputs or args.verify:
        check(os.environ.get("CUDA_VISIBLE_DEVICES") == "", "CPU-only verification")
        common.verify_model()
        tok = transformers.AutoTokenizer.from_pretrained(
            source / "ouro", local_files_only=True
        )
    else:
        check(
            os.environ.get("CUDA_VISIBLE_DEVICES") in ("0", "1", "2", "3"),
            "One assigned device only",
        )
        os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        backend = initialize("ouro-crg")
        native.validate_model(backend)
        check(
            torch.cuda.get_device_name() == control.DEVICE
            and torch.get_float32_matmul_precision() == "highest"
            and not any(p.requires_grad for p in backend.model.parameters()),
            "Unexpected hardware or model",
        )
        tok = backend.tokenizer
    code = common.digest(
        [
            common.sha(Path(__file__)),
            common.sha(Path(control.__file__)),
            common.sha(Path(acquire.__file__)),
            free_run.code_id(),
        ]
    )
    for phase, task, n, endpoints_only in plan(
        args.phase, args.task, args.budget, args.check_inputs, args.endpoints_only
    ):
        own = phase == "acquisition"
        rows, ids = examples.dev(source, task)
        parts = free_data.plan(tok, task, rows)
        stages = (acquire.pair if own else archive.checkpoints)(source, n, task, ids)
        refs = {
            m: free_data.history(source, tok, task, n, s, rows, parts)
            for m, s in zip(ENDPOINTS, stages, strict=True)
        }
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
            protocol=control.PROTOCOL,
            phase=phase,
            masks=list(control.FOUR if own else MASKS),
        )
        if backend is None:
            for s in stages:
                archive.weights(source, n, s)
        common.log(
            "local_inputs",
            task=task,
            budget=n,
            spec=common.digest(spec),
            phase=phase,
        )
        panel = free_run.Panel(tok, spec, rows, parts, refs)
        previous = None
        active = backend
        if (phase, task, n) == FIRST and not args.check_inputs:
            root = os.environ["OS_ROOT"]
            previous = prior_packets(root, panel, None)
            first_folder = control.location(root, phase, n, task)
            if endpoints_only and (first_folder / "mask-1111.json").is_file():
                active = None
            if active is not None:
                check(
                    str(torch.cuda.get_device_properties(0).uuid)
                    == previous["0000"]["stats"]["uuid"],
                    "First panel must run on the original A800. Complete it before other jobs.",
                )
        if not args.check_inputs:
            run_cell(source, active, panel, endpoints_only, previous)


if __name__ == "__main__":
    main()
