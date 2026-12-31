"""Generate again from a transferred endpoint. Run with the frozen tree on PYTHONPATH."""
import argparse
from contextlib import ExitStack, redirect_stdout
import gzip
import json
import math
import os
from pathlib import Path
from statistics import fmean
import subprocess
import time

import torch
from experiments.inflora_scaling import evaluate as ev
from experiments.inflora_scaling import protocol as p
from experiments.inflora_scaling.baseline import entry
from experiments.inflora_scaling.engine import identity
from experiments.inflora_scaling.report import decoder
from experiments.ouro_crg_full_sft.common import lock, log, read, sha, write
from experiments.peft_replication.crg_native_replay import reconstruct
from compare import changes, digest, replay_binding, reply_dir
from prepare import REF


def anchor(tag, arm, n):
    """The Git score record binds all ordered responses and the exact checkpoint bytes."""
    k = len(p.settings(tag)[2])
    here = p.HERE
    if arm == "mixed":
        proof = here / "controls" / f"{tag}.csv"
        scores = [r for r in p.read_csv(proof) if int(r["budget"]) == n]
        step = int(scores[0]["step"])
        source = Path(os.environ["REP_ROOT"])
        if tag == "ouro-crg":
            weights = Path(os.environ["SCALE_STORE"]) / f"factors/mixed/{step:04}.pt"
            answers = source / f"diagnostics/ouro-crg-dynamic/mixed/{n}/replay"
        else:
            weights = source / f"training/{tag}/mixed/models/{n}.pt"
            answers = source / f"eval/{tag}/mixed/{n}/replay"
        projection = None
    else:
        if arm == "plain":
            p.check(tag == "ouro-crg", "Plain was run only on Ouro CRG")
            proof = here / f"plain/evidence/{n}.json"
            record = read(proof)["stages"][-1]
            root = p.root() / f"sequential_lora/{tag}/{n}"
        else:
            proof = here / f"evidence/{tag}/inflora-{n}-{k:02}.json"
            record = read(proof)
            root = p.home(tag, n)
        scores, step, projection = record["scores"], record["step"], record["merged"]
        weights = root / f"models/{step:06}.pt"
        answers = ev.directory(root, step, "replay")
    expected = subprocess.check_output(["git", "-C", os.environ["MOTIVATION_TREE"], "show",
                                        f"{REF}:{proof.relative_to(p.REPO)}"])
    p.check(expected == proof.read_bytes(), "Unpinned historical evidence")
    key = sha(weights)
    p.check(decoder() == digest(ev.code_id()), "Decoder source changed")
    p.check([r["task"] for r in scores] == list(p.settings(tag)[2]), "Incomplete endpoint")
    archive = []
    for item, rows in zip(scores, p.inputs(tag, "dev"), strict=True):
        task = item["task"]
        if tag == "ouro-crg" and arm == "mixed":
            blocks = json.loads(gzip.decompress((answers / f"{task}.json.gz").read_bytes()))
            original = reconstruct(task, rows, blocks)
        else:
            with gzip.open(answers / f"{task}.jsonl.gz", "rt") as f:
                original = [json.loads(line) for line in f]
        observed = entry(tag, n, task, rows, original, key, step)
        p.check(all(str(item[field]) == str(value) for field, value in observed.items()),
                f"Historical model, schedule or responses differ for {task}")
        archive.append((observed, rows, original))
    return weights, archive, dict(tag=tag, arm=arm, budget=n, model=key, step=step, proof=sha(proof),
                                  decoder=decoder(), projection=projection, reader=sha(Path(__file__)),
                                  comparison=sha(Path(__file__).with_name("compare.py")))


def load(stack, tag, path, arm):
    backend = ev.initialize(tag)
    ev.materialize(backend, torch.load(path, map_location="cpu", weights_only=True), arm != "inflora")
    backend.model.eval()
    p.check(not any(v.requires_grad for v in backend.model.parameters()), "Unfrozen model")
    key = ev.projection_key(backend, None, arm != "inflora")
    if tag.startswith("inkling"):
        if tag == "inkling-trace":
            ev.stage_vocabulary(backend)
        stack.enter_context(ev.ink.native(backend))
    else:
        ev.ouro.validate_model(backend)
    return backend, key


def decode(backend, key, src, rows, folder, signature):
    tag, task = src["tag"], src["task"]
    start = time.monotonic()
    torch.cuda.reset_peak_memory_stats()
    items, meta = ev.generate(tag, backend, src, rows, folder, signature)
    texts = [r["prediction"] for r in items]
    path = folder / f"{task}.jsonl.gz"
    ev.ink.save_gzip(path, "".join(json.dumps(r, ensure_ascii=False, sort_keys=True)+"\n" for r in items))
    info = dict(meta, source=src, rows=len(rows), score=ev.score_task(task, texts, rows),
                texts=digest(texts), projection_sha256=key, rows_sha256=digest(items),
                gpu=os.environ["CUDA_VISIBLE_DEVICES"], elapsed=time.monotonic()-start,
                peak=torch.cuda.max_memory_allocated(), sha256=sha(path))
    write(folder / f"{task}.json", info)


def run(tag, arm, n, operation):
    p.check(p.REPO == Path.cwd() and p.REPO == Path(os.environ["WORK"]) / "reference",
            "Only the intact frozen source tree may read historical weights")
    identity(tag)
    weights, archive, spec = anchor(tag, arm, n)
    if operation == "inputs":
        print(tag, arm, n, len(archive), sum(x[0]["rows"] for x in archive), "inputs verified", flush=True)
        return
    root = Path(os.environ["WORK"]) / f"recheck/{tag}/{arm}/{n}"
    folder = reply_dir(root, tag, arm, n)
    results = []
    staged = tag == "inkling-trace"
    placement = None
    if staged:
        from experiments.peft_replication import trace_decode, trace_provenance
        # Use the pinned placement auditor on the local run. The source answers
        # have already been read and authenticated by anchor().
        os.environ["REP_ROOT"] = str(root / "native")
    with ExitStack() as stack:
        if operation == "decode":
            p.check(os.environ.get("CUDA_VISIBLE_DEVICES") in tuple("0123"), "Unexpected accelerator")
            stack.enter_context(lock(root / "generate.lock"))
            if staged:
                ledger = root / "native/logs" / f"ink-decode-{tag}-cl{n//1000:03d}.log"
                ledger.parent.mkdir(parents=True, exist_ok=True)
                print("Logging native TRACE batches to the local placement ledger", flush=True)
                stack.enter_context(redirect_stdout(stack.enter_context(ledger.open("a", buffering=1))))
                log("load_evaluation", tag=tag, arm=arm, n=n, kind="replay")
            backend, key = load(stack, tag, weights, arm)
            if staged:
                where = folder / "evidence/placement.json"
                item = trace_decode.placement(arm, n, spec["model"], "replay")
                if not where.exists():
                    p.check(not any(folder.glob("*.json")) and not any(folder.glob("blocks/*/*.json.gz")),
                            "Partial TRACE outputs have no placement proof")
                    write(where, item)
                p.check(read(where) == item, "Different placement configuration")
                log("staged_vocabulary", arm=arm, n=n, kind="replay", identity=sha(where))
            device = torch.cuda.get_device_properties(0)
            runtime = dict(gpu=os.environ["CUDA_VISIBLE_DEVICES"], uuid=str(device.uuid),
                           name=device.name, capability=[device.major, device.minor],
                           torch=str(torch.__version__), cuda=torch.version.cuda)
        else:
            receipt = read(root / "summary.json")
            key, runtime = receipt["merged"], receipt["runtime"]
        signature, same_projection = replay_binding(spec, key, runtime)
        for item, rows, original in archive:
            task = item["task"]
            src = dict(tag=tag, budget=n, task=task, kind="replay", method=arm,
                       step=spec["step"], model=spec["model"], ids=item["ids"],
                       cap=ev.EVAL_TOKENS[task], decoder=spec["decoder"], binding=signature)
            if staged:
                src["arm"] = arm
            if operation == "decode" and not (folder / f"{task}.json").exists():
                log("checkpoint", tag=tag, arm=arm, budget=n, task=task)
                decode(backend, key, src, rows, folder, signature)
            meta, local = ev.verified(folder, src, rows, signature)
            p.check(key == meta["projection_sha256"] and runtime["gpu"] == meta["gpu"],
                    "Mixed local projections or devices")
            for i in range(len(meta.get("blocks", []))):
                data = json.loads(gzip.decompress((folder / "blocks" / task / f"{i:04}.json.gz").read_bytes()))
                p.check(data["gpu"] == runtime["uuid"], "Inkling batch from another device")
            pct = 100 * meta["score"]
            p.check(math.isfinite(pct), "Non-finite score")
            results.append(dict(task=task, source=item["score"], local=pct, metric=item["metric"],
                                reference_rows=item["responses"], local_rows=meta["rows_sha256"],
                                **changes(original, local)))
        if staged:
            placement = trace_provenance.receipt(arm, n, "replay")
            p.check(placement["model_sha256"] == spec["model"], "Unmatched TRACE factors")
    result = dict(spec=spec, merged=key, runtime=runtime, same_projection=same_projection, placement=placement,
                  tasks=results, source=fmean(r["source"] for r in results),
                  local=fmean(r["local"] for r in results))
    path = root / "summary.json"
    if operation == "decode" and not path.exists():
        write(path, result)
    p.check(read(path) == result and sha(weights) == spec["model"], "Receipt or model changed")
    print(tag, arm, n, "verified", result["source"], result["local"],
          "same_projection", same_projection, "changed_token_rows", sum(r["changed_tokens"] for r in results),
          flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("tag", choices=p.TAGS)
    cli.add_argument("arm", choices=["inflora", "plain", "mixed"])
    cli.add_argument("n", type=int, choices=[1000, 256000])
    cli.add_argument("operation", choices=["inputs", "decode", "verify"])
    run(**vars(cli.parse_args()))
