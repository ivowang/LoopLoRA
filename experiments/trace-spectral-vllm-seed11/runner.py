"""Reproduce the two official TRACE spectral runs and replay five archived methods with vLLM."""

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
from looplora.reproduce import (
    CHECKPOINT_ROOT, METHODS, checkpoint_directory, read_bundle, require_digest, saved_settings,
    verify_data, verify_model, write_if_unset,
)
from looplora.run import Config, configuration_recipe, dataset_hash, signature_for_evaluation, source_hash
from looplora.spectral_experiments import DEFAULT_MANIFEST, config_bytes


BUNDLE = Path(__file__).resolve().parent
REPO = BUNDLE.parents[1]
PREFLIGHT = BUNDLE / "preflight.py"
ORDERS = ("order1", "order2")
DEPTHS = (2, 4)
STAGES = tuple(range(1, 9))
TASKS = frozenset(TASK_ORDERS["trace"]["order1"])
RECEIPT = "preparation.json"
CHECKPOINT_ROOTS = (CHECKPOINT_ROOT, Path("/data0/ziyi/looplora/trace-order2-seed11-20261205/formal"))
DEFAULT_CACHE = Path.home() / ".cache/looplora/hf/hub"
GPU_LEASES = Path.home() / ".cache/looplora/gpu-leases"


def config_paths(output):
    paths = {("train", order, "looplora"): output / "train" / order / "looplora" / "config.json"
             for order in ORDERS}
    paths.update({("replay", order, method): output / "replay" / order / method / "config.json"
                  for method in METHODS for order in ORDERS})
    return paths


def local(path):
    if path.resolve() != path:
        raise ValueError(f"Use a local experiment path at {path}.")
    return path


@contextmanager
def supervisor(output):
    with local(output / "runner.lock").open("a", encoding="utf-8") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError(f"A TRACE runner already owns {output}.") from error
        yield


def preparation(output, manifest, cache_dir, checkpoint_roots):
    payloads, archives = {}, {}
    paths = config_paths(output)
    fingerprint = source_hash()
    digest = dataset_hash(manifest)
    protocol = None
    for order, root in zip(ORDERS, checkpoint_roots, strict=True):
        bundle = BUNDLE.parent / f"trace-{order}-seed11"
        index_path = bundle / "artifacts.json"
        index_sha = dataset_hash(index_path)
        index, runs = read_bundle(bundle)
        if index.get("order", "order1") != order or set(runs) != METHODS.keys():
            raise ValueError(f"Expected all five official {order} recipes in {bundle}.")
        verify_data(manifest, index)
        verify_model(cache_dir, index, runs)
        archives[order] = {"index_sha256": index_sha, "checkpoint_root": str(root)}
        for name, (original, archived) in runs.items():
            entry = index["methods"][name]
            directory = checkpoint_directory(root, entry)
            path = paths["replay", order, name]
            common = dict(manifest=str(manifest), cache_dir=str(cache_dir),
                          frozen_reference=str(output / "frozen-reference.json"),
                          eval_backend="vllm", full_task_grid=True)
            config = replace(original, run_dir=str(path.parent), **common)
            config.validate()
            candidate = signature_for_evaluation(config, digest)
            if protocol is None:
                protocol = candidate
            if (protocol != candidate or tuple(config.depths) != DEPTHS or config.stage_limit
                    or config.seed != 11 or config.eval_split != "test" or config.eval_cap):
                raise ValueError(f"Incompatible official TRACE evaluation recipe for {order} {name}.")

            payloads[path] = configuration_recipe(config)
            payloads[path.with_name("replay.json")] = {
                "directory": str(directory), "config": archived["meta"]["config"], "stages": entry["stages"],
            }
            meta = {key: value for key, value in archived["meta"].items() if key != "evaluator"}
            meta.update(config=saved_settings(config), replay_of=entry["results_sha256"])
            payloads[path.with_name("training.json")] = {
                "meta": meta, "done": len(STAGES), "scores": {}, "steps": archived["steps"],
            }
            if name == "looplora":
                fresh = paths["train", order, name]
                payloads[fresh] = configuration_recipe(replace(config, run_dir=str(fresh.parent)))

    if source_hash() != fingerprint:
        raise ValueError("The experiment source changed during input verification.")
    receipt = {"version": 1, "source_sha256": fingerprint, "manifest_sha256": digest, "archives": archives,
               "runner_sha256": dataset_hash(Path(__file__).resolve()), "preflight_sha256": dataset_hash(PREFLIGHT),
               "configs": {}, "files": {}}
    for path, payload in payloads.items():
        section = "configs" if path.name == "config.json" else "files"
        receipt[section][path.relative_to(output).as_posix()] = sha256(config_bytes(payload)).hexdigest()
    return receipt, payloads


def prepare(output, manifest, cache_dir, checkpoint_roots):
    output.mkdir(parents=True, exist_ok=True)
    with supervisor(output):
        receipt_path = local(output / RECEIPT)
        if not receipt_path.is_file() and any(path.name != "runner.lock" for path in output.iterdir()):
            raise ValueError(f"Use an empty or previously prepared experiment output at {output}.")
        receipt, payloads = preparation(output, manifest, cache_dir, checkpoint_roots)
        # Write the receipt first so that interrupted preparations can recreate missing files.
        write_if_unset(receipt_path, receipt)
        for path, payload in payloads.items():
            local(path).parent.mkdir(parents=True, exist_ok=True)
            write_if_unset(path, payload)
        load_prepared(output)
    print(f"Prepared 2 fresh training recipes and 10 archived replays in {output}.", flush=True)
    print(f"Source SHA-256 {receipt['source_sha256']}", flush=True)


def load_prepared(output):
    receipt = _read_json(local(output / RECEIPT))
    paths = config_paths(output)
    config_names = {path.relative_to(output).as_posix() for path in paths.values()}
    file_names = {path.with_name(name).relative_to(output).as_posix()
                  for (mode, _, _), path in paths.items() if mode == "replay"
                  for name in ("replay.json", "training.json")}
    if (receipt["version"] != 1 or receipt["configs"].keys() != config_names
            or receipt["files"].keys() != file_names or receipt["archives"].keys() != set(ORDERS)):
        raise ValueError(f"Expected the two-order TRACE recipe inventory in {output / RECEIPT}.")
    configs = {}
    for (mode, order, name), path in paths.items():
        config = Config(**_read_json(require_digest(local(path), receipt["configs"][path.relative_to(output).as_posix()])))
        config.validate()
        if (config.order != order or config.method != METHODS[name] or config.eval_backend != "vllm"
                or not config.full_task_grid or config.run_dir != str(path.parent)
                or config.frozen_reference != str(output / "frozen-reference.json")):
            raise ValueError(f"Unexpected official recipe in {path}.")
        configs[mode, order, name] = config
    for name, digest in receipt["files"].items():
        require_digest(local(output / name), digest)
    return receipt, configs


def verify_source(receipt):
    if source_hash() != receipt["source_sha256"]:
        raise ValueError("Resume from the source used to prepare the TRACE recipes.")
    require_digest(Path(__file__).resolve(), receipt["runner_sha256"])
    require_digest(PREFLIGHT, receipt["preflight_sha256"])


def validate_fresh_training(config, receipt):
    root = Path(config.run_dir)
    if local(root / "replay.json").exists():
        raise ValueError(f"Use a fresh training directory at {root}.")
    weights = [local(root / name) for name in
               ("checkpoint.pt", "trained.pt", *(f"stage-{stage}.pt" for stage in STAGES))]
    started = local(root / "started.json")
    if any(path.exists() for path in weights) and not started.is_file():
        raise ValueError(f"Checkpoints in {root} have no fresh training provenance.")
    settings = saved_settings(config)
    protocol = signature_for_evaluation(config, receipt["manifest_sha256"])
    for path in (started, *(local(root / name) for name in ("progress.json", "training.json", "results.json"))):
        if path.is_file():
            payload = _read_json(path)
            meta = payload if path == started else payload["meta"]
            if (meta.get("config") != settings or meta.get("evaluation") != protocol
                    or meta.get("source_sha256") != receipt["source_sha256"]
                    or "initial_source_sha256" in meta
                    or meta.get("order") != list(TASK_ORDERS["trace"][config.order])):
                raise ValueError(f"Existing training state has different provenance in {path}.")


def stage_complete(path, depth):
    if not local(path).is_file():
        return False
    tasks = _read_json(path).get(str(depth))
    return isinstance(tasks, dict) and tasks.keys() == TASKS


@dataclass(frozen=True)
class Work(Job):
    outputs: tuple[Path, ...] = ()
    checkpoints: tuple[Path, ...] = ()
    depth: int | None = None

    @property
    def lease(self):
        return self.log.with_suffix(".gpu.lock")

    def missing_inputs(self):
        inputs = self.checkpoints if self.ready is None else (self.ready, *self.checkpoints)
        return tuple(path for path in inputs if not local(path).is_file())

    def complete(self):
        if self.depth is None:
            return all(local(path).is_file() for path in self.outputs)
        return all(stage_complete(path, self.depth) for path in self.outputs)


def planned_jobs(output):
    paths = config_paths(output)
    reference = output / "frozen-reference.json"
    baseline = str(paths["replay", "order1", "looplora"])
    deferred = (sys.executable, "-m", "looplora.deferred")
    preflights, frozen, official = [], [], []
    for depth in DEPTHS:
        path = output / f"preflight-depth-{depth}.json"
        command = (sys.executable, str(PREFLIGHT), "--root", str(output), "--depth", str(depth),
                   "--output", str(path))
        preflights.append(Work(f"preflight depth {depth}", command, path.with_suffix(".log"), outputs=(path,)))
        shard = output / f"frozen-depth-{depth}.json"
        command = deferred + ("frozen", "--config", baseline, "--depth", str(depth), "--output", str(shard))
        frozen.append(Work(f"frozen depth {depth}", command, shard.with_suffix(".log"), outputs=(shard,)))
    for order in ORDERS:
        path = paths["train", order, "looplora"]
        command = (sys.executable, "-m", "looplora.run", "--config", str(path))
        official.append(Work(f"{order} fresh LoopLoRA training", command, path.with_name("train.log"), reference,
                             outputs=(path.with_name("training.json"),)))
    # Fresh training can release pairs of stages while replay workers amortize engine startup over four.
    for depth in reversed(DEPTHS):
        for first, last in ((1, 2), (3, 4), (5, 6), (7, 8)):
            for order in ORDERS:
                root = paths["train", order, "looplora"].parent
                official.append(evaluation_job(deferred, root, f"{order} fresh LoopLoRA", depth, first, last,
                                               reference, fresh=True))
        for first, last in ((1, 4), (5, 8)):
            for method in METHODS:
                for order in ORDERS:
                    root = paths["replay", order, method].parent
                    official.append(evaluation_job(deferred, root, f"{order} archived {method}", depth, first, last,
                                                   reference, fresh=False))
    return preflights, frozen, official


def evaluation_job(deferred, root, name, depth, first, last, reference, *, fresh):
    command = deferred + ("evaluate", "--config", str(root / "config.json"), "--depth", str(depth),
                          "--first-stage", str(first), "--last-stage", str(last))
    stages = range(first, last + 1)
    outputs = tuple(root / f"evaluation-{stage}-depth-{depth}.json" for stage in stages)
    checkpoints = (tuple(root / f"stage-{stage}.pt" for stage in stages)
                   if fresh else (root / "replay.json", root / "training.json"))
    return Work(f"{name} stages {first}-{last} depth {depth}", command,
                root / f"evaluate-{first}-{last}-depth-{depth}.log", reference, outputs, checkpoints, depth)


def check_preflight(path, receipt, depth):
    if not local(path).is_file():
        return False
    result = _read_json(path)
    if (result.get("status") != "passed" or result.get("depth") != depth
            or any(result.get(key) != receipt[key] for key in ("source_sha256", "manifest_sha256"))):
        raise ValueError(f"Expected a passing preflight for the locked source and depth {depth} in {path}.")
    return True


def merge_frozen(output, config):
    run = _Run(config)
    meta = {"evaluation": run.protocol, "evaluator": run.evaluator}
    scores = {}
    for depth in DEPTHS:
        path = local(output / f"frozen-depth-{depth}.json")
        shard = _read_json(path)
        depth_key = str(depth)
        if shard["meta"] != meta or shard["scores"]["0"].keys() != {depth_key}:
            raise ValueError(f"Incompatible vLLM frozen reference shard in {path}.")
        entries = shard["scores"]["0"][depth_key]
        run.validate_scores(entries, 0, depth, path, complete=True)
        scores[depth_key] = entries
    write_if_unset(local(output / "frozen-reference.json"), {"meta": meta, "scores": {"0": scores}})


def gpu_inventory():
    output = subprocess.check_output(["nvidia-smi", "--query-gpu=index,pci.bus_id,memory.used,utilization.gpu",
                                      "--format=csv,noheader,nounits"], text=True)
    devices = []
    for line in output.splitlines():
        index, bus_id, memory, utilization = (field.strip() for field in line.split(","))
        address = tuple(int(field, 16) for field in bus_id.replace(".", ":").split(":"))
        idle = memory.isdecimal() and utilization.isdecimal() and int(memory) < 256 and int(utilization) == 0
        devices.append((address, int(index), idle))
    return {index: (ordinal, idle) for ordinal, (_, index, idle) in enumerate(sorted(devices))}


def lease_gpu(path):
    if local(path).is_file():
        with path.open("r", encoding="utf-8") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                index = lock.read().strip()
                return int(index) if index else None
    return None


def launch(job, gpu):
    GPU_LEASES.mkdir(parents=True, exist_ok=True)
    with (GPU_LEASES / f"{gpu}.lock").open("a", encoding="utf-8") as gpu_lock:
        try:
            fcntl.flock(gpu_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return None
        ordinal, idle = gpu_inventory().get(gpu, (None, False))
        if not idle:
            return None
        # vLLM accepts numeric CUDA ordinals. Device and job locks use the physical nvidia-smi index.
        env = worker_env(ordinal)
        env["PYTHONPATH"] = os.pathsep.join(filter(None, (str(REPO), env.get("PYTHONPATH"))))
        with local(job.lease).open("a", encoding="utf-8") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                return None
            with local(job.log).open("a", encoding="utf-8") as log:
                lock.truncate(0)
                print(gpu, file=lock, flush=True)
                print(f"\n{time.strftime('%FT%T%z')} GPU {gpu} started {job.name}", file=log, flush=True)
                process = subprocess.Popen(job.command, cwd=REPO, env=env, stdout=log, stderr=subprocess.STDOUT,
                                           start_new_session=True, pass_fds=(lock.fileno(), gpu_lock.fileno()))
    print(f"GPU {gpu} started {job.name} (PID {process.pid}).", flush=True)
    return process


def signal_group(process, signum):
    try:
        os.killpg(process.pid, signum)
    except ProcessLookupError:
        pass


def schedule(jobs, all_jobs, output, receipt, gpus, limit):
    active, failed = {}, {}
    next_status = 0.
    try:
        while True:
            for gpu, (job, process) in list(active.items()):
                code = process.poll()
                if code is None:
                    continue
                del active[gpu]
                print(f"GPU {gpu} exited {code} for {job.name}.", flush=True)
                if code:
                    signal_group(process, signal.SIGTERM)
                    failed[job] = f"{job.name} exited {code}. See {job.log}."
                    continue
                try:
                    if not job.complete():
                        failed[job] = f"{job.name} did not write complete outputs. See {job.log}."
                except (OSError, ValueError) as error:
                    failed[job] = f"{job.name} produced invalid outputs. {error}"

            leases = {job: gpu for job in all_jobs if (gpu := lease_gpu(job.lease)) is not None}
            running = {job for job, _ in active.values()}
            relevant_leases = running | (set(leases) & set(jobs))
            pending, blocked = [], {}
            for job in jobs:
                if job in failed or job in relevant_leases:
                    continue
                try:
                    if job.complete():
                        continue
                    missing = job.missing_inputs()
                except (OSError, ValueError) as error:
                    failed[job] = f"{job.name} has invalid inputs or outputs. {error}"
                    continue
                if missing:
                    blocked[job] = missing
                else:
                    pending.append(job)
            if not pending and not relevant_leases:
                for job, paths in blocked.items():
                    failed[job] = f"{job.name} is missing {', '.join(map(str, paths))}."
                break

            reserved = set(leases.values()) | active.keys()
            if pending and len(reserved) < limit:
                for gpu, (_, idle) in gpu_inventory().items():
                    if len(reserved) >= limit or not pending:
                        break
                    if (gpus is not None and gpu not in gpus) or not idle or gpu in reserved:
                        continue
                    verify_source(receipt)
                    job = pending[0]
                    try:
                        if "--config" in job.command:
                            path = Path(job.command[job.command.index("--config") + 1])
                            for name in ("config.json", "replay.json", "training.json"):
                                relative = path.with_name(name).relative_to(output).as_posix()
                                digest = receipt["configs"].get(relative) or receipt["files"].get(relative)
                                if digest:
                                    require_digest(local(output / relative), digest)
                        process = launch(job, gpu)
                    except (OSError, ValueError) as error:
                        failed[job] = f"Could not start {job.name}. {error}"
                        pending.pop(0)
                        continue
                    if process is not None:
                        pending.pop(0)
                        active[gpu] = job, process
                        reserved.add(gpu)

            if time.monotonic() >= next_status:
                print(f"{len(reserved)} GPUs reserved · {len(pending)} ready · {len(blocked)} waiting on inputs "
                      f"· {len(failed)} failed", flush=True)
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
    return list(failed.values())


def execute(output, gpus, limit):
    receipt, configs = load_prepared(output)
    verify_source(receipt)
    baseline = configs["replay", "order1", "looplora"]
    roots = tuple(Path(receipt["archives"][order]["checkpoint_root"]).resolve(strict=True) for order in ORDERS)
    expected, _ = preparation(output, Path(baseline.manifest), Path(baseline.cache_dir), roots)
    if receipt != expected:
        raise ValueError(f"The verified official inputs or recipes differ from {output / RECEIPT}.")
    for (mode, _, _), config in configs.items():
        if mode == "train":
            validate_fresh_training(config, receipt)
    preflights, frozen, official = planned_jobs(output)
    all_jobs = preflights + frozen + official
    for depth, job in zip(DEPTHS, preflights, strict=True):
        check_preflight(job.outputs[0], receipt, depth)
    if gpus is not None and (missing := gpus - gpu_inventory().keys()):
        raise ValueError(f"Unknown physical GPU indices {sorted(missing)}.")
    failures = schedule(preflights, all_jobs, output, receipt, gpus, limit)
    if failures:
        raise RuntimeError("\n".join(failures))
    if not all(check_preflight(job.outputs[0], receipt, depth)
               for depth, job in zip(DEPTHS, preflights, strict=True)):
        raise RuntimeError("Both depth preflights must pass before official TRACE GPU work.")
    failures = schedule(frozen, all_jobs, output, receipt, gpus, limit)
    if failures:
        raise RuntimeError("\n".join(failures))
    merge_frozen(output, baseline)
    failures = schedule(official, all_jobs, output, receipt, gpus, limit)
    verify_source(receipt)
    for config in configs.values():
        root = Path(config.run_dir)
        try:
            if not (root / "training.json").is_file() or not all(
                stage_complete(root / f"evaluation-{stage}-depth-{depth}.json", depth)
                for stage in STAGES for depth in DEPTHS
            ):
                failures.append(f"Training or evaluation outputs are incomplete in {root}.")
                continue
            local(root / "results.json")
            finalize(config)
        except (OSError, ValueError, KeyError, RuntimeError) as error:
            failures.append(f"Could not finalize {root}. {error}")
    if failures:
        raise RuntimeError("\n".join(failures))


def status(output):
    receipt, configs = load_prepared(output)
    print(f"Source SHA-256 {receipt['source_sha256']}")
    for depth in DEPTHS:
        passed = check_preflight(output / f"preflight-depth-{depth}.json", receipt, depth)
        print(f"Preflight depth {depth} {'passed' if passed else 'pending'}")
    frozen = sum((output / f"frozen-depth-{depth}.json").is_file() for depth in DEPTHS)
    merged = (output / "frozen-reference.json").is_file()
    print(f"Frozen reference {frozen}/{len(DEPTHS)} depth shards · {'merged' if merged else 'pending'}")
    for (mode, order, method), config in configs.items():
        root = Path(config.run_dir)
        stages = len(STAGES) if mode == "replay" else sum((root / f"stage-{stage}.pt").is_file() for stage in STAGES)
        depths = [sum(stage_complete(root / f"evaluation-{stage}-depth-{depth}.json", depth) for stage in STAGES)
                  for depth in DEPTHS]
        result = " · finalized" if (root / "results.json").is_file() else ""
        print(f"{mode}/{order}/{method} · checkpoints {stages}/8 · depth 2 {depths[0]}/8 "
              f"· depth 4 {depths[1]}/8{result}")
    for queue in planned_jobs(output):
        for job in queue:
            if (gpu := lease_gpu(job.lease)) is not None:
                print(f"GPU {gpu} · {job.name}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "run", "status"))
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE)
    parser.add_argument("--checkpoint-roots", type=Path, nargs=2, default=CHECKPOINT_ROOTS,
                        metavar=("ORDER1", "ORDER2"))
    parser.add_argument("--gpu-limit", type=int, choices=range(1, 5), default=4)
    parser.add_argument("--gpus", type=int, nargs="+", metavar="INDEX", help="Eligible physical GPU indices.")
    args = parser.parse_args()
    output = args.output.resolve()
    if args.gpus is not None and (min(args.gpus) < 0 or len(set(args.gpus)) != len(args.gpus)):
        parser.error("Choose distinct nonnegative GPU indices.")

    def stop(_signum, _frame):
        raise KeyboardInterrupt

    try:
        if args.action == "prepare":
            prepare(output, args.manifest.resolve(strict=True), args.cache_dir.resolve(strict=True),
                    tuple(path.resolve(strict=True) for path in args.checkpoint_roots))
        elif args.action == "status":
            status(output)
        else:
            signal.signal(signal.SIGTERM, stop)
            with supervisor(output):
                execute(output, set(args.gpus) if args.gpus is not None else None, args.gpu_limit)
    except KeyboardInterrupt:
        return 130
    except (KeyError, ValueError, OSError, RuntimeError, subprocess.CalledProcessError) as error:
        print(str(error), file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
