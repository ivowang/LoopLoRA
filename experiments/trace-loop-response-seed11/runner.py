"""Prepare and run the two-order TRACE loop-response factorial on idle GPUs."""

import argparse
from contextlib import contextmanager
from dataclasses import dataclass, replace
import fcntl
from hashlib import sha256
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

from looplora.baseline_runner import Job, worker_env
from looplora.data import ORDERS as TASK_ORDERS
from looplora.deferred import _Run, _read_json, finalize
from looplora.reproduce import read_bundle, require_digest, saved_settings, verify_data, verify_model, write_if_unset
from looplora.run import Config, configuration_recipe, dataset_hash, eval_plan, signature_for_evaluation, source_hash
from looplora.spectral_experiments import DEFAULT_MANIFEST, config_bytes


BUNDLE = Path(__file__).resolve().parent
REPO = BUNDLE.parents[1]
STATIC_ARCHIVE = BUNDLE.parent / "trace-inflora-residual-vllm-seed11"
DIAGNOSTICS = BUNDLE / "diagnostics.py"
PREFLIGHT = BUNDLE / "preflight.py"
ORDERS = ("order1", "order2")
METHODS = ("loop_response", "loop_response_diagonal", "loop_response_tied", "loop_response_tied_diagonal")
DEPTHS = (2, 4)
STAGES = tuple(range(1, 9))
TASKS = frozenset(TASK_ORDERS["trace"]["order1"])
RECEIPT = "preparation.json"


def config_paths(output):
    return {(order, method): output / order / method / "config.json" for order in ORDERS for method in METHODS}


def archived_static(order):
    archive = _read_json(STATIC_ARCHIVE / "artifacts.json")
    entry = archive["runs"][order]["inflora"]
    root = STATIC_ARCHIVE / entry["reference_dir"]
    config = Config(**_read_json(require_digest(root / "config.json", entry["config_sha256"])))
    result = _read_json(require_digest(root / "results.json", entry["results_sha256"]))
    config.validate()
    if (config.method != "inflora" or config.seed != 11 or config.order != order or config.stage_limit
            or config.eval_backend != "vllm" or tuple(config.depths) != DEPTHS
            or result["meta"]["order"] != list(TASK_ORDERS["trace"][order])
            or result["meta"]["config"] != saved_settings(config)
            or result["meta"]["evaluation"] != signature_for_evaluation(config, archive["manifest_sha256"])):
        raise ValueError(f"Unexpected seed-11 static InfLoRA archive in {root}.")
    return config, result


def verify_inputs(manifest, cache_dir):
    index, runs = read_bundle(BUNDLE.parent / "trace-order1-seed11")
    verify_data(manifest, index)
    verify_model(cache_dir, index, runs)
    return index["data_manifest_sha256"]


@contextmanager
def supervisor(output):
    path = output / "runner.lock"
    if path.is_symlink():
        raise ValueError(f"The runner lock must be local to {output}.")
    with path.open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError(f"A TRACE runner already owns {output}.") from error
        yield


def check_prepare_target(output):
    if not (output / RECEIPT).is_file() and any(path.name != "runner.lock" for path in output.iterdir()):
        raise ValueError(f"Use an empty experiment output directory or one already prepared for this run: {output}.")


def prepare(output, manifest, cache_dir):
    digest = verify_inputs(manifest, cache_dir)
    templates = {order: archived_static(order) for order in ORDERS}
    configs = {}
    for (order, method), path in config_paths(output).items():
        original, archived = templates[order]
        if archived["meta"]["evaluation"]["manifest_sha256"] != digest:
            raise ValueError(f"The static recipe for {order} uses a different manifest.")
        config = replace(original, method=method, continuation="zero", manifest=str(manifest), cache_dir=str(cache_dir),
                         run_dir=str(path.parent), frozen_reference=str(output / "frozen-reference.json"),
                         strength=1., response_budget=.02, response_radius=3.5, response_coefficient_lr=.005,
                         response_sketch_width=16, full_task_grid=True)
        config.validate()
        task_order = list(TASK_ORDERS["trace"][order])
        if any(set(tasks) != TASKS for stage in STAGES
               for tasks in eval_plan(config, task_order, stage).values()):
            raise ValueError(f"Expected a full eight-task grid for {order}, {method}.")
        configs[path] = configuration_recipe(config)
    receipt = {"version": 1, "source_sha256": source_hash(), "manifest_sha256": digest,
               "diagnostics_sha256": dataset_hash(DIAGNOSTICS), "preflight_sha256": dataset_hash(PREFLIGHT),
               "configs": {str(path.relative_to(output)): sha256(config_bytes(recipe)).hexdigest()
                           for path, recipe in configs.items()}}

    output.mkdir(parents=True, exist_ok=True)
    check_prepare_target(output)
    with supervisor(output):
        check_prepare_target(output)
        write_if_unset(output / RECEIPT, receipt)
        for path, recipe in configs.items():
            if path.resolve() != path:
                raise ValueError(f"The recipe path must stay within the experiment output: {path}.")
            path.parent.mkdir(parents=True, exist_ok=True)
            write_if_unset(path, recipe)
            print(path, flush=True)
    print(f"Prepared eight recipes with source SHA-256 {receipt['source_sha256']}.", flush=True)


def load_prepared(output):
    receipt = _read_json(output / RECEIPT)
    paths = config_paths(output)
    if receipt["version"] != 1 or set(receipt["configs"]) != {str(path.relative_to(output)) for path in paths.values()}:
        raise ValueError(f"Expected the eight formal recipes in {output / RECEIPT}.")
    configs = {}
    for key, path in paths.items():
        digest = receipt["configs"][str(path.relative_to(output))]
        config = Config(**_read_json(require_digest(path, digest)))
        if (config.order, config.method) != key or not config.full_task_grid:
            raise ValueError(f"Unexpected formal recipe in {path}.")
        config.validate()
        configs[key] = config
    return receipt, configs


def stage_complete(path, depth):
    if not path.is_file():
        return False
    scores = _read_json(path).get(str(depth))
    return isinstance(scores, dict) and scores.keys() == TASKS


@dataclass(frozen=True)
class Work(Job):
    outputs: tuple[Path, ...] = ()
    depth: int | None = None

    @property
    def lease(self):
        return self.log.with_suffix(".gpu.lock")

    def complete(self):
        if self.depth is None:
            return all(path.is_file() for path in self.outputs)
        return all(stage_complete(path, self.depth) for path in self.outputs)


def planned_jobs(output):
    paths = config_paths(output)
    reference = output / "frozen-reference.json"
    baseline = paths[ORDERS[0], METHODS[0]]
    deferred = (sys.executable, "-m", "looplora.deferred")
    preflight = output / "preflight.json"
    command = (sys.executable, str(PREFLIGHT), "--config", str(baseline), "--output", str(preflight))
    jobs = [Work("GPU preflight", command, preflight.with_suffix(".log"), outputs=(preflight,))]
    for depth in DEPTHS:
        shard = output / f"frozen-depth-{depth}.json"
        command = deferred + ("frozen", "--config", str(baseline), "--depth", str(depth), "--output", str(shard))
        jobs.append(Work(f"frozen depth {depth}", command, shard.with_suffix(".log"), preflight, (shard,)))
    for (order, method), path in paths.items():
        command = (sys.executable, "-m", "looplora.run", "--config", str(path))
        jobs.append(Work(f"{order} {method} training", command, path.parent / "train.log", reference,
                         (path.parent / "training.json",)))
    for (order, method), path in paths.items():
        root = path.parent
        results = root / "diagnostics.json"
        command = (sys.executable, str(DIAGNOSTICS), "--config", str(path), "--output", str(results))
        jobs.append(Work(f"{order} {method} diagnostics", command, root / "diagnostics.log",
                         root / "training.json", (results,)))
    for depth in reversed(DEPTHS):
        for first, last in ((1, 4), (5, 8)):
            for (order, method), path in paths.items():
                root = path.parent
                command = deferred + ("evaluate", "--config", str(path), "--depth", str(depth),
                                      "--first-stage", str(first), "--last-stage", str(last))
                outputs = tuple(root / f"evaluation-{stage}-depth-{depth}.json" for stage in range(first, last + 1))
                jobs.append(Work(f"{order} {method} stages {first}-{last} depth {depth}", command,
                                 root / f"evaluate-{first}-{last}-depth-{depth}.log", root / f"stage-{last}.pt",
                                 outputs, depth))
    return jobs


def check_preflight(path, receipt):
    if not path.is_file():
        return False
    result = _read_json(path)
    if (result.get("status") != "passed"
            or any(result.get(key) != receipt[key] for key in ("source_sha256", "manifest_sha256"))):
        raise ValueError(f"Expected a passing GPU preflight for these recipes in {path}.")
    return True


def merge_frozen(output, config):
    run = _Run(config)
    meta = {"evaluation": run.protocol, "evaluator": run.evaluator}
    scores = {}
    for depth in DEPTHS:
        path = output / f"frozen-depth-{depth}.json"
        shard = _read_json(path)
        if shard["meta"] != meta or set(shard["scores"]["0"]) != {str(depth)}:
            raise ValueError(f"Incompatible frozen depth shard in {path}.")
        entries = shard["scores"]["0"][str(depth)]
        run.validate_scores(entries, 0, depth, path, complete=True)
        scores[str(depth)] = entries
    write_if_unset(output / "frozen-reference.json", {"meta": meta, "scores": {"0": scores}})


def gpu_inventory():
    output = subprocess.check_output(["nvidia-smi", "--query-gpu=index,pci.bus_id,memory.used,utilization.gpu",
                                      "--format=csv,noheader,nounits"], text=True)
    inventory = {}
    for line in output.splitlines():
        index, bus_id, memory, utilization = (field.strip() for field in line.split(","))
        idle = memory.isdecimal() and utilization.isdecimal() and int(memory) < 256 and int(utilization) == 0
        inventory[int(index)] = (bus_id, idle)
    if list(sorted(inventory, key=lambda i: inventory[i][0])) != sorted(inventory):
        raise RuntimeError("Physical GPU indices must agree with CUDA_DEVICE_ORDER=PCI_BUS_ID.")
    return inventory


def lease_gpu(path):
    if path.is_file():
        with path.open("r", encoding="utf-8") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                return int(lock.read())
    return None


def launch(job, index):
    # vLLM 0.18 also parses CUDA_VISIBLE_DEVICES as integers outside CUDA.
    env = worker_env(index)
    env["PYTHONPATH"] = os.pathsep.join(filter(None, (str(REPO), env.get("PYTHONPATH"))))
    gpu_leases = Path.home() / ".cache/looplora/gpu-leases"
    gpu_leases.mkdir(parents=True, exist_ok=True)
    with (gpu_leases / f"{index}.lock").open("a", encoding="utf-8") as gpu_lock:
        try:
            fcntl.flock(gpu_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return None
        if not gpu_inventory().get(index, (None, False))[1]:
            return None
        with job.lease.open("a", encoding="utf-8") as lock, job.log.open("a", encoding="utf-8") as log:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            lock.seek(0)
            lock.truncate()
            print(index, file=lock, flush=True)
            print(f"\n{time.strftime('%FT%T%z')} GPU {index} started {job.name}", file=log, flush=True)
            process = subprocess.Popen(job.command, cwd=REPO, env=env, stdout=log,
                                       stderr=subprocess.STDOUT, start_new_session=True,
                                       pass_fds=(lock.fileno(), gpu_lock.fileno()))
    print(f"GPU {index} started {job.name} (PID {process.pid}).", flush=True)
    return process


def signal_group(process, signum):
    try:
        os.killpg(process.pid, signum)
    except ProcessLookupError:
        pass


def schedule(output, config, receipt, gpus, limit):
    queue = planned_jobs(output)
    preflight_job, *frozen_jobs = queue[:len(DEPTHS) + 1]
    fingerprint = receipt["source_sha256"]
    active, finished, failed = {}, set(), []
    preflight_passed = False
    frozen = False
    next_status = 0.
    try:
        while True:
            for gpu, (job, process) in list(active.items()):
                code = process.poll()
                if code is None:
                    continue
                del active[gpu]
                finished.add(job)
                if code or not job.complete():
                    signal_group(process, signal.SIGTERM)
                    failed.append(f"{job.name} (exit {code}, {job.log})")
                    if job == preflight_job:
                        raise RuntimeError(f"GPU preflight failed. See {job.log}.")
                print(f"GPU {gpu} exited {code} for {job.name}.", flush=True)
            running = {job for job, _ in active.values()}
            leases = {job: gpu for job in queue if (gpu := lease_gpu(job.lease)) is not None}
            if not preflight_passed and preflight_job not in running and preflight_job not in leases:
                preflight_passed = check_preflight(preflight_job.outputs[0], receipt)
            if preflight_passed and not frozen and all(job.complete() for job in frozen_jobs):
                merge_frozen(output, config)
                frozen = True
            pending = [job for job in queue if job not in finished and job not in running
                       and job not in leases and not job.complete()]
            if not pending and not active and not leases:
                break
            ready = [job for job in pending if job.ready is None or job.ready.is_file()]
            if not preflight_passed:
                ready = [job for job in ready if job == preflight_job]
            elif not frozen:
                ready = [job for job in ready if job in frozen_jobs]
            if pending and not ready and not active and not leases:
                missing = ", ".join(str(path) for path in sorted({job.ready for job in pending}))
                failed.append(f"Missing dependencies {missing}")
                break

            reserved = set(leases.values()) | active.keys()
            if ready and len(reserved) < limit:
                for gpu, (_, idle) in gpu_inventory().items():
                    if len(reserved) >= limit or not ready:
                        break
                    if (gpus is not None and gpu not in gpus) or not idle or gpu in reserved:
                        continue
                    if source_hash() != fingerprint:
                        raise RuntimeError("The training and evaluation source changed after preparation.")
                    job = ready[0]
                    if job == preflight_job:
                        require_digest(PREFLIGHT, receipt["preflight_sha256"])
                    if job.command[1] == str(DIAGNOSTICS):
                        require_digest(DIAGNOSTICS, receipt["diagnostics_sha256"])
                    process = launch(job, gpu)
                    if process is None:
                        continue
                    ready.pop(0)
                    active[gpu] = job, process
                    reserved.add(gpu)
            if time.monotonic() >= next_status:
                marker = "passed" if preflight_passed else "pending"
                waiting = " · waiting for an eligible idle GPU" if ready and not reserved else ""
                print(f"Preflight {marker} · {len(reserved)} GPUs reserved · {len(pending)} jobs queued "
                      f"· {len(failed)} failures{waiting}", flush=True)
                next_status = time.monotonic() + 60
            time.sleep(5)
    finally:
        for _, process in active.values():
            signal_group(process, signal.SIGTERM)
        for _, process in active.values():
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                signal_group(process, signal.SIGKILL)
                process.wait()
    if failed:
        raise RuntimeError("TRACE jobs did not complete. " + "\n".join(failed))


def execute(output, gpus, limit):
    receipt, configs = load_prepared(output)
    fingerprint = receipt["source_sha256"]
    if source_hash() != fingerprint:
        raise ValueError("Resume from the source used to prepare these recipes.")
    require_digest(DIAGNOSTICS, receipt["diagnostics_sha256"])
    require_digest(PREFLIGHT, receipt["preflight_sha256"])
    check_preflight(output / "preflight.json", receipt)
    base = configs[ORDERS[0], METHODS[0]]
    for key, path in config_paths(output).items():
        config = configs[key]
        root = path.parent
        if (path.resolve() != path or Path(config.run_dir) != root or (root / "replay.json").exists()
                or Path(config.frozen_reference) != output / "frozen-reference.json"
                or (config.manifest, config.cache_dir) != (base.manifest, base.cache_dir)):
            raise ValueError(f"The run must use fresh, local training paths in {path}.")
        for name in ("started.json", "training.json", "results.json"):
            record = root / name
            if record.is_file():
                meta = _read_json(record)
                meta = meta if name == "started.json" else meta["meta"]
                if (meta["source_sha256"] != fingerprint or meta["config"] != saved_settings(config)
                        or meta["evaluation"] != signature_for_evaluation(config, receipt["manifest_sha256"])):
                    raise ValueError(f"Existing data differs from the prepared source or recipe in {record}.")
    if verify_inputs(Path(base.manifest), Path(base.cache_dir)) != receipt["manifest_sha256"]:
        raise ValueError("The official TRACE input manifest changed after preparation.")
    if gpus is not None and (missing := gpus - gpu_inventory().keys()):
        raise ValueError(f"Unknown GPU indices {sorted(missing)}.")
    schedule(output, base, receipt, gpus, limit)
    for config in configs.values():
        result = Path(config.run_dir) / "results.json"
        if not result.is_file():
            finalize(config)


def status(output):
    receipt, _ = load_prepared(output)
    preflight = "passed" if check_preflight(output / "preflight.json", receipt) else "pending"
    frozen = sum((output / f"frozen-depth-{depth}.json").is_file() for depth in DEPTHS)
    print(f"Source SHA-256 {receipt['source_sha256']}")
    print(f"GPU preflight {preflight}")
    print(f"Frozen reference {frozen}/{len(DEPTHS)} depths, merged={str((output / 'frozen-reference.json').is_file()).lower()}")
    for (order, method), path in config_paths(output).items():
        root = path.parent
        stages = sum((root / f"stage-{stage}.pt").is_file() for stage in STAGES)
        depths = [sum(stage_complete(root / f"evaluation-{stage}-depth-{depth}.json", depth) for stage in STAGES)
                  for depth in DEPTHS]
        diagnostics = "complete" if (root / "diagnostics.json").is_file() else "pending"
        results = " · finalized" if (root / "results.json").is_file() else ""
        print(f"{order} {method} · training {stages}/8 · depth 2 {depths[0]}/8 · depth 4 {depths[1]}/8 "
              f"· diagnostics {diagnostics}{results}")
    for job in planned_jobs(output):
        if (gpu := lease_gpu(job.lease)) is not None:
            print(f"GPU {gpu} · {job.name}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "run", "status"))
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--cache-dir", type=Path, default=Path.home() / ".cache/looplora/hf/hub")
    parser.add_argument("--gpu-limit", type=int, choices=range(1, 5), default=4)
    parser.add_argument("--gpus", type=int, nargs="+", metavar="INDEX", help="Eligible physical GPU indices.")
    args = parser.parse_args()
    output = args.output.resolve()
    if args.gpus is not None and (min(args.gpus) < 0 or len(set(args.gpus)) != len(args.gpus)):
        parser.error("Choose distinct nonnegative GPU indices.")
    if args.action == "prepare":
        prepare(output, args.manifest.resolve(strict=True), args.cache_dir.resolve(strict=True))
    elif args.action == "status":
        status(output)
    else:
        if not (output / RECEIPT).is_file():
            parser.error(f"Prepare the experiment directory first: {output}.")

        def stop(_signal, _frame):
            raise KeyboardInterrupt

        signal.signal(signal.SIGTERM, stop)
        with supervisor(output):
            execute(output, set(args.gpus) if args.gpus is not None else None, args.gpu_limit)


if __name__ == "__main__":
    main()
