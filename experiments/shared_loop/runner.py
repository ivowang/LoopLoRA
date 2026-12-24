"""Finite queue of stage-sealed jobs, with one physical lease per local GPU 0–3."""
import argparse
from contextlib import contextmanager, nullcontext
import fcntl
import os
from pathlib import Path
import subprocess
import time

from experiments.working_memory.runner import (COST, GPU_IDS, GPU_LOCKS, REPO, Job, inventory, log,
                                                visible_ordinal, worker as native_worker)
from .protocol import ARMS, BENCHES, CORE, MODELS, ROOT, digest, read, recipe, signature
from .controls import LABELS, marker, replay_groups

MODULE = "experiments.shared_loop.runner"
WORKSPACE = ":4096:8"


def worker(job, uuid, dev):
    args, env = native_worker(job, uuid, dev)
    args[2] = MODULE
    if job.model == "ouro" and job.kind in ("fit", "train", "repeat"):
        env["CUBLAS_WORKSPACE_CONFIG"] = WORKSPACE
    return args, env


def math_record(path):
    import torch
    from looplora import run
    return dict(deterministic=True, warn_only=False, cublas=WORKSPACE, torch=str(torch.__version__),
                sha256=run.dataset_hash(path))


@contextmanager
def strict_ouro(path):
    import torch
    from looplora import run
    if os.environ.get("CUBLAS_WORKSPACE_CONFIG") != WORKSPACE:
        raise ValueError("Set the controlled cuBLAS workspace before CUDA initialization.")
    original = torch.are_deterministic_algorithms_enabled()
    warn = torch.is_deterministic_algorithms_warn_only_enabled()
    torch.use_deterministic_algorithms(True, warn_only=False)
    try:
        yield
        if (not torch.are_deterministic_algorithms_enabled()
                or torch.is_deterministic_algorithms_warn_only_enabled()):
            raise ValueError("Deterministic optimization mode was disabled.")
        run.write_json(path.with_suffix(".math.json"), math_record(path))
    finally:
        torch.use_deterministic_algorithms(original, warn_only=warn)


def verify_strict(path):
    proof = read(path.with_suffix(".math.json"))
    if proof != math_record(path):
        raise ValueError(f"Unverified Ouro optimization path for {path}.")
    return proof


def strict_start(path, seal, release, *, create=False):
    """Never attribute stages from before the strict release to a later resume."""
    import torch
    from looplora import run
    first = path.with_suffix(".start.json")
    expected = dict(signature=seal, release=release, deterministic=True, warn_only=False,
                    torch=str(torch.__version__), cublas=WORKSPACE)
    if create:
        if (not torch.are_deterministic_algorithms_enabled()
                or torch.is_deterministic_algorithms_warn_only_enabled()
                or os.environ.get("CUBLAS_WORKSPACE_CONFIG") != WORKSPACE):
            raise ValueError("A strict origin must be recorded inside the training context.")
        if not first.exists():
            if path.exists() or any(path.parent.glob("stage-*")):
                raise ValueError("Rejecting existing Ouro stages without a verified training origin.")
            first.parent.mkdir(parents=True, exist_ok=True)
            run.write_json(first, expected)
    if not first.exists() or read(first) != expected:
        raise ValueError("This prefix was not started under the same strict release.")
    return expected


def candidates(root, phase, arms, running):
    jobs = []
    all_audited = phase == "formal" and all(
        (root / model / bench / arm / name).is_file()
        for model, bench in COST for arm in arms for name in ("training.json", "audit.json"))
    for (model, bench), (train_time, row_time) in COST.items():
        base = root / model / bench
        if phase == "batch":
            for arm in arms:
                folder = base / arm
                if ((folder / "probe.json").exists() and not (folder / "batch-check.json").exists()
                        and not read(folder / "decode.json")["reload"]["single_match"]):
                    jobs.append((row_time, Job("batch", model, bench, arm)))
            continue
        if phase == "recheck":
            from .gap_probe import locations
            if ((model, bench) == ("ouro", "trace") and (base / "lag-sd-lora/stage-2.json").is_file()
                    and not (base / "lag-sd-lora/stage-3.json").exists()
                    and not (root / "replay-diagnosis.json").exists()):
                jobs.append((10000, Job("repeat", model, bench, "lag-sd-lora")))
            for arm in arms:
                folder = base / arm
                if (folder / "probe.json").exists() and locations(read(folder / "probe.json")):
                    for side in ("native", "served"):
                        if not (folder / f"gap-{side}.json").is_file():
                            jobs.append((train_time if side == "native" else row_time, Job(
                                f"gap-{side}", model, bench, arm)))
            continue
        if phase == "layers":
            folder = base / "lag"
            if (folder / "probe.json").is_file():
                for side in ("native", "served"):
                    if not (folder / f"witness-{side}.json").is_file():
                        jobs.append((train_time if side == "native" else row_time, Job(
                            f"layer-{side}", model, bench, "lag")))
            continue
        if phase == "sd":
            if not (ROOT / "sd-diagnostic" / model / bench / "complete.json").exists():
                jobs.append((train_time, Job("sd", model, bench, "lag-sd-lora")))
            continue
        if phase == "preflight" and "lag" in arms and not (base / "fit.json").exists():
            jobs.append((1500 + train_time, Job("fit", model, bench, "lag")))
        for arm in arms:
            folder = base / arm
            if Job("train", model, bench, arm) in running:
                continue
            done = (folder / "training.json").is_file()
            if not done:
                jobs.append((train_time+1, Job("train", model, bench, arm)))
            if phase == "preflight":
                if not done or (folder / "probe.json").is_file():
                    continue
                kind = "native" if (folder / "decode.json").is_file() else "decode"
                jobs.append((1000 + row_time, Job(kind, model, bench, arm)))
                continue
            if not done:
                continue
            if not (folder / "audit.json").is_file():
                jobs.append((row_time*2+1, Job("audit", model, bench, arm)))
                continue
            if not all_audited:
                continue
            size, width = (8, 2) if bench == "trace" else (10, 5)
            missing = [i for i in range(1, size+1) if (folder / f"stage-{i}.json").is_file()
                       and not (folder / "evaluation" / f"stage-{i}.json").is_file()]
            for start in range(1, size+1, width):
                group = tuple(i for i in missing if start <= i < start+width)
                if not group or (len(group) < width and not done):
                    continue
                if any((j.model, j.bench, j.arm) == (model, bench, arm)
                       and set(j.stages).intersection(group) for j in running):
                    continue
                jobs.append((row_time*len(group), Job("evaluate", model, bench, arm, group)))
    if all_audited and set(CORE).issubset(arms):
        for bench, key, stages in replay_groups():
            if not all(marker(bench, key, i).is_file() for i in stages):
                jobs.append((0, Job("control", "ouro", bench, key, stages)))
    return [job for _, job in sorted(jobs, key=lambda item: -item[0]) if job not in running]


def admit(arms):
    from .acceptance import close
    from .probe import inputs
    from .fit import fit_signature
    from .protocol import treatment
    from experiments.working_memory.train import checkpoint
    for model, bench in COST:
        fit = read(ROOT / "preflight" / model / bench / "fit.json")
        if model == "ouro":
            verify_strict(ROOT / "preflight" / model / bench / "fit.json")
        if not fit["passed"] or fit["binding"] != fit_signature(model, bench):
            raise ValueError("Missing optimizer and recomputation checks.")
        for arm in dict.fromkeys(["lag", *arms]):
            _, folder, _, _, binding = inputs(model, bench, arm, True)
            report = read(folder / "probe.json")
            decode = read(folder / "decode.json")
            training = read(folder / "training.json")
            if model == "ouro":
                verify_strict(folder / "training.json")
            if (report["binding"] != binding
                    or report["decode_sha256"] != digest(decode)
                    or training["signature"] != binding["training"]
                    or set(training["stages"]) != {"1", "2", "3"}
                    or decode["reload"]["original"] != decode["reload"]["replay"]
                    or (arm == "lag" and set(report["summary"]) != {"zero", "nonzero", "trained"})):
                raise ValueError(f"Missing matching development check for {model}/{bench}/{arm}.")
            close(model, bench, arm, report, decode)
            for i in range(1, 4):
                _, marker = checkpoint(folder, i, training["signature"])
                stats = marker["statistics"]
                if i == 1 and marker["sha256"] != decode["reload"]["first_sha256"]:
                    raise ValueError("A/B/A probe used a different first checkpoint.")
                if stats != training["stages"][str(i)] or (i > 1 and not stats["replay"]["bitwise"]):
                    raise ValueError("Preflight stage or independent resume mismatch.")
                if treatment(arm).kind != "single":
                    for group in ("b0", "b1"):
                        if not any(p[group]["step"] > 0 for p in stats["gradient_probes"]):
                            raise ValueError(f"Shared output branch {group} is inactive.")


def verify_finished(phase, arms, release=None):
    if phase == "preflight":
        admit(arms)
    elif phase == "batch":
        from .batch_probe import verify
        for model, bench in COST:
            for arm in arms:
                path = ROOT / "preflight" / model / bench / arm
                if (path/"probe.json").exists() and not read(path/"decode.json")["reload"]["single_match"]:
                    verify(model, bench, arm)
    elif phase == "recheck":
        from .gap_probe import base, locations, recompute
        from looplora import run
        for model, bench in COST:
            for arm in arms:
                path = base(model, bench, arm)
                if (path / "probe.json").exists() and locations(read(path / "probe.json")):
                    run.write_json(path / "gap-check.json", recompute(model, bench, arm))
    elif phase == "layers":
        from .layer_probe import folder, perform
        for model, bench in COST:
            if (folder(model, bench) / "probe.json").exists():
                perform(model, bench)
    elif phase == "sd":
        from .sd_intervention import verify_case
        for model, bench in COST:
            verify_case(model, bench)
    elif phase == "formal":
        from .evaluate import evaluation_sources, verify_rows
        from .protocol import order, reference, treatment
        from .validation import verify_audit, verify_predictions
        from looplora import run
        for model, bench in COST:
            for arm in arms:
                cfg = recipe(model, bench, arm)
                verify_audit(cfg, bench, arm, release)
                folder = Path(cfg.run_dir)
                if model == "ouro":
                    verify_strict(folder / "training.json")
                seal = signature(cfg, bench, arm)
                if read(folder / "training.json")["signature"] != seal:
                    raise ValueError("Different training commit.")
                n = 0 if treatment(arm).kind == "single" else (48 if model == "ouro" else 24)
                ref = reference(model, bench, cfg.method)[0]["samples"]
                for i in range(1, len(order(cfg, bench))+1):
                    m = read(folder / "evaluation" / f"stage-{i}.json")
                    bound = m["binding"]
                    if (bound["training_signature"] != seal or bound["inference_sources"] != evaluation_sources()
                            or bound["stage"] != i or run.dataset_hash(folder / f"stage-{i}.pt") != bound["checkpoint_sha256"]):
                        raise ValueError("Incompatible training or evaluation stage.")
                    verify_rows(ref, m["scores"], m["calls"], n)
                    verify_predictions(folder / "predictions" / f"stage-{i}", cfg, m["scores"])
        if set(CORE).issubset(arms):
            from .controls import verify
            verify(release)


def verify_wave(arms, release):
    from .validation import lock, verify_audit
    from .report import inspect_training
    if lock(arms) != release:
        raise ValueError("Release changed before the first test.")
    for model, bench in COST:
        batches = set()
        for arm in arms:
            cfg = recipe(model, bench, arm)
            if model == "ouro":
                verify_strict(Path(cfg.run_dir) / "training.json")
                strict_start(Path(cfg.run_dir) / "training.json", signature(cfg, bench, arm), release)
            verify_audit(cfg, bench, arm, release)
            batches.add(inspect_training(model, bench, arm)["batch_order"])
        if len(batches) != 1:
            raise ValueError("Different optimization batch sequence before testing.")


def schedule(phase, arms):
    dev = phase in ("layers", "preflight", "recheck", "batch")
    root = ROOT / "preflight" if dev else ROOT
    (root / "logs").mkdir(parents=True, exist_ok=True)
    GPU_LOCKS.mkdir(parents=True, exist_ok=True)
    # The SD intervention and instrumented forward passes only read sealed weights.
    # All three streams still use the same exclusive GPU leases.
    lock = (ROOT / (f"{phase}.lock" if phase in ("layers", "sd", "recheck", "batch") else "queue.lock")).open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    release = None
    wave_checked = False
    if phase == "formal":
        from rouge import Rouge
        from sacrebleu.tokenizers.tokenizer_13a import Tokenizer13a
        from .validation import lock as freeze_wave, wave
        wave(arms)
        Rouge(metrics=["rouge-l"])
        Tokenizer13a()
        admit(arms)
        release = freeze_wave(arms,create=True)
        log("release", release)
    live, failed = {}, set()
    while True:
        for gpu, (job, process, lease) in list(live.items()):
            if process.poll() is not None:
                log("finish", gpu, job.tag, process.returncode)
                del live[gpu]
                lease.close()
                if process.returncode:
                    failed.add(job)
        running = [job for job, _, _ in live.values()]
        ready = [job for job in candidates(root, phase, arms, running) if job not in failed]
        if not wave_checked and any(j.kind in ("evaluate", "control") for j in ready):
            verify_wave(arms, release)
            wave_checked = True
            log("all-audits-verified", release)
        if not ready and not live:
            if failed:
                raise RuntimeError(f"Inspect failures before retrying: {failed}")
            verify_finished(phase, arms, release)
            log("complete", phase, arms)
            return
        if ready and len(live) < len(GPU_IDS):
            for gpu, uuid in inventory().items():
                if not ready or gpu in live or gpu not in GPU_IDS:
                    continue
                lease = (GPU_LOCKS / f"{gpu}.lock").open("a")
                try:
                    fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    lease.close()
                    continue
                job = ready.pop(0)
                args, env = worker(job, uuid, dev)
                env["LOOPLORA_JOB_LEASE"] = str(lease.fileno())
                if release is not None:
                    env["LOOPLORA_RELEASE"] = release
                with (root / "logs" / f"{job.tag}.log").open("a") as stream:
                    print(time.strftime("%FT%T%z"), gpu, job.tag, file=stream, flush=True)
                    process = subprocess.Popen(args, cwd=REPO, env=env, stdout=stream, stderr=subprocess.STDOUT,
                                               pass_fds=(lease.fileno(), lock.fileno()))
                live[gpu] = job, process, lease
                log("start", gpu, job.tag, process.pid)
        time.sleep(3)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("kind", choices=("queue", "train", "fit", "audit", "evaluate", "decode", "native", "sd", "control",
                                    "layer-native", "layer-served", "gap-native", "gap-served", "repeat","batch"))
    p.add_argument("model", nargs="?", choices=MODELS)
    p.add_argument("bench", nargs="?", choices=BENCHES)
    p.add_argument("arm", nargs="?", choices=(*ARMS, *LABELS))
    p.add_argument("stages", type=int, nargs="*")
    p.add_argument("--dev", action="store_true")
    p.add_argument("--phase", choices=("preflight", "formal", "sd", "layers", "recheck", "batch"), default="formal")
    p.add_argument("--arms", nargs="+", choices=ARMS, default=(*CORE, "protect-sd-lora"))
    o = p.parse_args()
    if o.kind == "queue":
        if o.dev or len(set(o.arms)) != len(o.arms):
            p.error("Select --phase and a unique set of arms.")
        schedule(o.phase, o.arms)
        return
    fd = int(os.environ.get("LOOPLORA_JOB_LEASE", "-1"))
    lease = Path(f"/proc/self/fd/{fd}").resolve()
    if fd < 0 or lease not in [GPU_LOCKS / f"{i}.lock" for i in GPU_IDS]:
        p.error("Use queue to validate preflight and acquire a GPU lease.")
    listing = subprocess.check_output(["nvidia-smi", "--query-gpu=index,uuid,pci.bus_id",
                                       "--format=csv,noheader"], text=True)
    os.environ["CUDA_VISIBLE_DEVICES"] = visible_ordinal(listing, os.environ["CUDA_VISIBLE_DEVICES"], int(lease.stem))
    if o.kind == "batch":
        from .batch_probe import collect
        if not o.dev:
            raise ValueError("Batch replay only uses the development partition.")
        collect(o.model, o.bench, o.arm)
    elif o.kind == "repeat":
        from .replay_probe import inspect
        if not o.dev or (o.model, o.bench, o.arm) != ("ouro", "trace", "lag-sd-lora"):
            raise ValueError("Replay the interrupted development case only.")
        inspect()
    elif o.kind.startswith("gap-"):
        from .gap_probe import collect
        if not o.dev:
            raise ValueError("Gap checks only use preflight data.")
        collect(o.model, o.bench, o.arm, o.kind.split("-")[1])
    elif o.kind.startswith("layer-"):
        from .layer_probe import collect
        if not o.dev or o.arm != "lag":
            raise ValueError("The layer diagnosis only uses the Lag development trajectory.")
        collect(o.model, o.bench, o.kind.split("-")[1])
    elif o.kind == "train":
        from .train import train
        cfg = recipe(o.model, o.bench, o.arm, dev=o.dev)
        result = Path(cfg.run_dir) / "training.json"
        with strict_ouro(result) if o.model == "ouro" else nullcontext():
            if o.model == "ouro" and not o.dev:
                strict_start(result, signature(cfg, o.bench, o.arm), os.environ["LOOPLORA_RELEASE"], create=True)
            train(o.model, o.bench, o.arm, o.dev)
    elif o.kind == "fit":
        from .fit import fit
        result = ROOT / "preflight" / o.model / o.bench / "fit.json"
        with strict_ouro(result) if o.model == "ouro" else nullcontext():
            fit(o.model, o.bench)
    elif o.kind == "evaluate":
        from .evaluate import evaluate
        from .validation import verify_audit
        verify_audit(recipe(o.model, o.bench, o.arm), o.bench, o.arm, os.environ["LOOPLORA_RELEASE"])
        evaluate(o.model, o.bench, o.arm, o.stages)
    elif o.kind == "audit":
        from .validation import audit
        audit(o.model, o.bench, o.arm, os.environ["LOOPLORA_RELEASE"])
    elif o.kind == "sd":
        from .sd_intervention import run_case
        run_case(o.model, o.bench)
    elif o.kind == "control":
        from .controls import evaluate
        evaluate(o.bench, o.arm, o.stages, os.environ["LOOPLORA_RELEASE"])
    else:
        from . import probe
        getattr(probe, o.kind)(o.model, o.bench, o.arm, o.dev)


if __name__ == "__main__":
    main()
