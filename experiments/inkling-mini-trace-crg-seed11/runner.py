"""Prepare and run the native three-pass Inkling 2 Mini Base comparison."""

import argparse
from contextlib import ExitStack
from dataclasses import asdict, dataclass, replace
import fcntl
from functools import lru_cache
from importlib import import_module
from itertools import combinations
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

from looplora.baseline_runner import worker_env
from looplora.crg_scoring import CRG_TASKS
from looplora.data import ORDERS
from looplora.deferred import _distribution_identity, _read_json, _sample_identity, finalize
from looplora.inkling import INKLING_WEIGHT_SHA256, verified_weight_digest
from looplora.prompt_runtime import PromptConfig, prediction_matches
from looplora.reproduce import require_digest, write_if_unset
from looplora.run import (Config, EVAL_TOKENS, configuration_recipe, dataset_hash, load_rows,
                          source_hash, verify_split_hash)


BUNDLE = Path(__file__).resolve().parent
REPO = BUNDLE.parents[1]
SCHEDULER = import_module("experiments.trace-spectral-vllm-seed11.runner")
CRG = import_module("experiments.crg-algorithmic-seed11.runner")
MAIN = import_module("experiments.trace-crg-seven-methods-seed11.report")
DATA_ROOT = Path("/data0/ziyi/looplora")
OUTPUT = DATA_ROOT / BUNDLE.name
MODEL_SNAPSHOT = DATA_ROOT / "models/inkling-2-mini-base"
PYTHON = Path(sys.executable)
MODEL_REVISION = "b733a3f3232b24bf3f8015d80ca16705d972d40a"
ARCHIVE = BUNDLE.parent / "trace-crg-shared-fisher-seed11/report/summary.json"
ARCHIVE_SHA256 = "b5e53bc096e53f7ca3f6da1edc91d2eea736de7de238a5e13a03887fb899b325"
MANIFESTS = {
    "trace": Path.home() / ".cache/looplora/data/trace-seed11/manifest.json",
    "crg": DATA_ROOT / "crg-algorithmic-seed11-20261212-v2/data/manifest.json",
}
TASKS = {"trace": tuple(ORDERS["trace"]["order1"]), "crg": tuple(CRG_TASKS)}
TASK_ORDERS = {"trace": "order1", "crg": "algorithmic"}
MICRO_BATCHES = {"trace": 8, "crg": 16}
ARMS = ("lora", "o-lora", "sd-lora", "inflora", "hide-prompt", "coda-prompt", "ours-rank8", "ours-rank32")
PROMPT_ARMS = ("hide-prompt", "coda-prompt")
FISHER_READOUTS = (2, 2, 2, 3, 3, 3)
DEPTH = 3
PHYSICAL_GPUS = frozenset(range(4))
GPU_LEASES = Path.home() / ".cache/looplora/gpu-leases"
DEFERRED = (str(PYTHON), "-m", "looplora.deferred")
PROMPTS = (str(PYTHON), "-m", "looplora.prompt_evaluation")
TRAIN = (str(PYTHON), "-m", "looplora.run")
PREFLIGHT = (str(PYTHON), "-m", f"experiments.{BUNDLE.name}.preflight")
RUNTIME_PINS = {"torch": "2.14.0", "transformers": "5.25.1", "accelerate": "1.13.0", "vllm": "0.35.0"}


@lru_cache(maxsize=1)
def archive():
    return _read_json(require_digest(ARCHIVE, ARCHIVE_SHA256))["benchmarks"]


def config_path(root, benchmark, arm):
    return root / benchmark / arm / "config.json"


def recipe(root, benchmark, arm):
    saved = archive()[benchmark]["methods"][arm]["config"]
    prompt = arm in PROMPT_ARMS
    original = Config(**(saved["training"] if prompt else saved))
    config = replace(
        original, model="inkling", manifest=str(MANIFESTS[benchmark]), order=TASK_ORDERS[benchmark],
        run_dir=str(config_path(root, benchmark, arm).parent),
        frozen_reference=str(root / benchmark / "frozen-reference.json"),
        train_depth=DEPTH, depths=(DEPTH,), primary_depths=(DEPTH,),
        panel_cap=0, panel_all_stages=False, vllm_gpu_memory_utilization=.85,
        vllm_max_num_seqs=128, vllm_max_num_batched_tokens=8192, eval_batch=64,
        micro_batch=MICRO_BATCHES[benchmark], calibration_batch=1, microbatch_tokens=2080,
    )
    if prompt:
        return PromptConfig(**(saved | {"training": config}))
    if arm in ("ours-rank8", "ours-rank32"):
        return replace(config, shared_fisher_readouts=FISHER_READOUTS)
    return config


def verify_manifest(benchmark):
    reference = archive()[benchmark]
    digest = reference["frozen_reference"]["evaluation"]["manifest_sha256"]
    path = require_digest(MANIFESTS[benchmark], digest)
    data = _read_json(path)
    tasks = list(TASKS[benchmark])
    if data.get("suite") != benchmark or data["orders"][TASK_ORDERS[benchmark]] != tasks or reference["order"] != tasks:
        raise ValueError(f"Task stream differs from the archived comparison in {path}.")
    for task in tasks:
        for split in ("train", "calibration", "test"):
            if not MAIN.is_digest(data["tasks"][task]["splits"][split].get("sha256")):
                raise ValueError(f"Missing digest in {path} for {task}/{split}.")
            verify_split_hash(path, data, task, split)
        test = load_rows(path, task, "test")
        sample = reference["samples"][task]
        if (_sample_identity(test) != (sample["count"], sample["ids_sha256"])
                or len({row["id"] for row in test}) != len(test)):
            raise ValueError(f"Test sample IDs differ from the archived comparison for {task}.")
    return digest


def token_audit(root):
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(MODEL_SNAPSHOT, local_files_only=True)
    bos = int(tokenizer.bos_token_id is not None)
    eos = int(tokenizer.eos_token_id is not None)
    audited = {}
    for benchmark, order in TASKS.items():
        config = recipe(root, benchmark, "ours-rank8")
        reference = archive()[benchmark]["samples"]
        audited[benchmark] = tasks = {}
        for task in order:
            tasks[task] = splits = {}
            generation_limit = EVAL_TOKENS[task]
            for split, cap in (("train", config.train_cap), ("calibration", config.calibration_cap), ("test", 0)):
                rows = load_rows(MANIFESTS[benchmark], task, split, cap)
                expected = {"train": reference[task]["train_count"], "calibration": config.calibration_cap,
                            "test": reference[task]["count"]}[split]
                if len(rows) != expected:
                    raise ValueError(f"Unexpected sample count for {benchmark}/{task}/{split}.")
                prompts = tokenizer([r["prompt"] for r in rows], add_special_tokens=False, verbose=False).input_ids
                targets = tokenizer([r["target"] for r in rows], add_special_tokens=False, verbose=False).input_ids
                lengths = [len(ids) + eos for ids in targets]
                prompt_lengths = [max(1, len(ids) + bos) for ids in prompts]
                if min(lengths) <= 0 or (split != "test" and max(lengths) >= config.max_length):
                    raise ValueError(f"Target token lengths cannot be trained for {benchmark}/{task}/{split}.")
                reserves = [generation_limit] * len(rows) if split == "test" else lengths
                truncated = sum(p + r > config.max_length for p, r in zip(prompt_lengths, reserves, strict=True))
                if benchmark == "crg" and (truncated or max(lengths) > generation_limit):
                    raise ValueError(f"CRG text and generation limits do not fit {task}/{split}.")
                splits[split] = {"examples": len(rows), "ids_sha256": _sample_identity(rows)[1],
                                 "target_tokens": sum(lengths), "max_target_tokens": max(lengths),
                                 "max_prompt_tokens": max(prompt_lengths), "truncated_prompts": truncated,
                                 "generation_limit": generation_limit}
    return audited


def study_hashes():
    shared = BUNDLE.parent / "trace-crg-shared-fisher-seed11"
    files = (BUNDLE / "runner.py", BUNDLE / "report.py", BUNDLE / "preflight.py", BUNDLE / "requirements.txt",
             Path(SCHEDULER.__file__), Path(CRG.__file__), Path(MAIN.__file__), ARCHIVE,
             shared / "report.py", shared / "runner.py", BUNDLE.parent / "swanlab_tracking.py")
    return {path.relative_to(REPO).as_posix(): dataset_hash(path) for path in files}


def snapshot_hashes():
    names = ("config.json", "generation_config.json", "hf_quant_config.json", "model.safetensors.index.json",
             "processor_config.json", "special_tokens_map.json", "tokenizer_config.json", "tokenizer.json",
             "tiktoken/tokenizer.model")
    return {name: dataset_hash(MODEL_SNAPSHOT / name) for name in names}


def settings_payload(setting):
    return asdict(setting) if isinstance(setting, PromptConfig) else configuration_recipe(setting)


def runtime_identity():
    names = (*RUNTIME_PINS, "huggingface-hub", "tokenizers", "safetensors", "rouge", "sacrebleu",
             "humming-kernels", "flashinfer-python", "triton")
    packages = {name: _distribution_identity(name) for name in names}
    for name, version in RUNTIME_PINS.items():
        observed = (packages[name] or {}).get("version", "missing").split("+")[0]
        if observed != version:
            raise RuntimeError(f"The Inkling environment requires {name}=={version}, found {observed}.")
    return {"python": sys.version, "packages": packages}


def prepare(root):
    runtime = runtime_identity()
    configs = {}
    manifests = {benchmark: verify_manifest(benchmark) for benchmark in TASKS}
    for benchmark in TASKS:
        for arm in ARMS:
            path = config_path(root, benchmark, arm)
            setting = recipe(root, benchmark, arm)
            setting.validate()
            path.parent.mkdir(parents=True, exist_ok=True)
            write_if_unset(path, settings_payload(setting))
            configs[path.relative_to(root).as_posix()] = dataset_hash(path)
    tokens = root / "token-audit.json"
    write_if_unset(tokens, token_audit(root))
    receipt = {"version": 1, "source_sha256": source_hash(), "study_files": study_hashes(),
               "configs": configs, "manifest_sha256": manifests, "model_revision": MODEL_REVISION,
               "model_weight_sha256": INKLING_WEIGHT_SHA256,
               "snapshot": str(MODEL_SNAPSHOT), "snapshot_files": snapshot_hashes(),
               "token_audit_sha256": dataset_hash(tokens), "runtime": runtime}
    write_if_unset(root / "preparation.json", receipt)
    return receipt


def verify_source(receipt):
    if receipt["source_sha256"] != source_hash() or receipt["study_files"] != study_hashes():
        raise ValueError("The prepared source, study scripts or archive have changed.")


def prepared(root):
    receipt = _read_json(root / "preparation.json")
    verify_source(receipt)
    if receipt["runtime"] != runtime_identity():
        raise ValueError("The prepared Inkling runtime packages have changed.")
    if (receipt["model_revision"] != MODEL_REVISION or receipt["snapshot"] != str(MODEL_SNAPSHOT)
            or receipt["model_weight_sha256"] != INKLING_WEIGHT_SHA256
            or receipt["snapshot_files"] != snapshot_hashes()):
        raise ValueError("The prepared Inkling snapshot metadata or tokenizer have changed.")
    if receipt["manifest_sha256"] != {benchmark: verify_manifest(benchmark) for benchmark in TASKS}:
        raise ValueError("The prepared benchmark manifests have changed.")
    require_digest(root / "token-audit.json", receipt["token_audit_sha256"])
    paths = {(benchmark, arm): config_path(root, benchmark, arm) for benchmark in TASKS for arm in ARMS}
    if set(receipt["configs"]) != {path.relative_to(root).as_posix() for path in paths.values()}:
        raise ValueError("The prepared study must contain all 16 configurations.")
    for (benchmark, arm), path in paths.items():
        require_digest(path, receipt["configs"][path.relative_to(root).as_posix()])
        write_if_unset(path, settings_payload(recipe(root, benchmark, arm)))
    return receipt


def check_preflight(root, receipt):
    path = root / "preflight" / "receipt.json"
    if not path.is_file():
        raise FileNotFoundError(f"Formal jobs require a passed preflight receipt at {path}.")
    proof = _read_json(path)
    long = proof.get("long_sequences", {})
    if (proof.get("status") != "passed" or proof.get("source_sha256") != receipt["source_sha256"]
            or proof.get("preparation_sha256") != dataset_hash(root / "preparation.json")
            or proof.get("weight_sha256") != receipt["model_weight_sha256"]
            or (long.get("text_tokens"), long.get("prompt_tokens")) != (2048, 2080)
            or long.get("fisher", {}).get("readout_passes") != {"2": 3, "3": 3}
            or not isinstance(methods := proof.get("methods"), dict) or set(methods) != set(ARMS)):
        raise ValueError(f"Preflight receipt does not cover the prepared configurations at {path}.")
    for arm, benchmarks in methods.items():
        if set(benchmarks) != set(TASKS):
            raise ValueError(f"Both task streams must pass preflight for {arm}.")
        for name, evidence in benchmarks.items():
            directory = path.parent / name / arm
            require_digest(directory / "results.json", evidence["result_sha256"])
            if set(evidence["checkpoints"]) != {"1", "2"} or set(evidence["logprob_errors"]) != {"1", "2"}:
                raise ValueError(f"Two trained and evaluated preflight stages are required in {directory}.")
            for stage, digest in evidence["checkpoints"].items():
                require_digest(directory / f"stage-{stage}.pt", digest)
    return proof


@dataclass(frozen=True)
class Job:
    name: str
    command: tuple[str, ...]
    config: Path
    log: Path
    cards: int
    outputs: tuple[Path, ...]
    inputs: tuple[Path, ...] = ()
    stage: int = -1
    benchmark: str = ""
    prompt: bool = False

    @property
    def lease(self):
        return self.log.with_suffix(".gpu.lock")

    def missing_inputs(self):
        return tuple(path for path in self.inputs if not path.is_file())

    def complete(self):
        if not all(path.is_file() for path in self.outputs):
            return False
        if self.stage < 0:
            return True
        path, = self.outputs
        payload = _read_json(path)
        if self.stage == 0:
            scores = payload.get("scores", {}).get("0", {}).get(str(DEPTH), {})
        else:
            scores = payload.get("scores" if self.prompt else str(DEPTH), {})
        if set(scores) != set(TASKS[self.benchmark]):
            return False
        if self.stage == 0:
            directory = path.parent / "predictions" / f"stage-0-depth-{DEPTH}"
        elif self.prompt:
            directory = path.parent.parent / "predictions" / f"stage-{self.stage}"
        else:
            directory = path.parent / "predictions" / f"stage-{self.stage}-depth-{DEPTH}"
        return all(prediction_matches(directory / f"{task}.json", point) for task, point in scores.items())


def planned_jobs(root):
    prerequisites, evaluations, trainings = [], [], []
    for benchmark, order in TASKS.items():
        reference = root / benchmark / "frozen-reference.json"
        cache = root / benchmark / "frozen-queries.pt"
        path = config_path(root, benchmark, "lora")
        cmd = (*DEFERRED, "frozen", "--config", str(path), "--depth", str(DEPTH), "--output", str(reference))
        prerequisites.append(Job(f"{benchmark} frozen vLLM", cmd, path, reference.with_suffix(".log"), 1,
                                 (reference,), stage=0, benchmark=benchmark))
        path = config_path(root, benchmark, PROMPT_ARMS[0])
        cmd = (*PROMPTS, "queries", "--config", str(path), "--queries", str(cache))
        prerequisites.append(Job(f"{benchmark} frozen queries", cmd, path, cache.with_suffix(".log"), 2, (cache,)))
        for arm in ARMS:
            path = config_path(root, benchmark, arm)
            directory = path.parent
            prompt = arm in PROMPT_ARMS
            prefix = f"{benchmark} {arm}"
            checkpoint_paths = tuple(directory / f"stage-{i}.pt" for i in range(1, len(order) + 1))
            cmd = (*PROMPTS, "train") if prompt else TRAIN
            trainings.append(Job(f"{prefix} training", (*cmd, "--config", str(path)), path,
                                 directory / "train.log", 2, (directory / "training.json", *checkpoint_paths),
                                 (reference,)))
            for stage, checkpoint in enumerate(checkpoint_paths, 1):
                if prompt:
                    cmd = (*PROMPTS, "evaluate", "--queries", str(cache), "--first", str(stage), "--last", str(stage))
                    journal = directory / "evaluation" / f"stage-{stage}.json"
                else:
                    cmd = (*DEFERRED, "evaluate", "--depth", str(DEPTH),
                           "--first-stage", str(stage), "--last-stage", str(stage))
                    journal = directory / f"evaluation-{stage}-depth-{DEPTH}.json"
                inputs = (reference, checkpoint, cache) if prompt else (reference, checkpoint)
                evaluations.append(Job(f"{prefix} vLLM stage {stage}", (*cmd, "--config", str(path)), path,
                                       directory / f"eval-{stage}.log", 1, (journal,), inputs,
                                       stage=stage, benchmark=benchmark, prompt=prompt))
    return prerequisites + evaluations + trainings


def locked_gpus(path):
    if not path.is_file():
        return ()
    with path.open(encoding="utf-8") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return tuple(int(index) for index in lock.read().split())
    return ()


def launch(job, gpus):
    if len(gpus) != job.cards or len(set(gpus)) != len(gpus) or set(gpus) - PHYSICAL_GPUS:
        raise ValueError(f"Unexpected physical GPU allocation {gpus} for {job.name}.")
    GPU_LEASES.mkdir(parents=True, exist_ok=True)
    with ExitStack() as stack:
        locks = [stack.enter_context((GPU_LEASES / f"{gpu}.lock").open("a", encoding="utf-8"))
                 for gpu in sorted(gpus)]
        job_lock = stack.enter_context(job.lease.open("a", encoding="utf-8"))
        try:
            for lock in (*locks, job_lock):
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return None
        inventory = SCHEDULER.gpu_inventory()
        if not all(inventory.get(gpu, (None, False))[1] for gpu in gpus):
            return None
        visible = ",".join(str(inventory[gpu][0]) for gpu in gpus)
        env = worker_env(visible) | {"LOOPLORA_INKLING_SNAPSHOT": str(MODEL_SNAPSHOT),
                                     "PYTHONPATH": os.pathsep.join(filter(None, (str(REPO), os.environ.get("PYTHONPATH")))),
                                     "VLLM_CACHE_ROOT": str(DATA_ROOT / "envs" / "inkling-vllm-cache"),
                                     "TRITON_CACHE_DIR": str(DATA_ROOT / "envs" / "inkling-triton-cache")}
        job_lock.truncate(0)
        print(*gpus, file=job_lock, flush=True)
        log = stack.enter_context(job.log.open("a", encoding="utf-8"))
        print(f"\n{time.strftime('%FT%T%z')} GPUs {gpus} started {job.name}", file=log, flush=True)
        process = subprocess.Popen(job.command, cwd=REPO, env=env, stdout=log, stderr=subprocess.STDOUT,
                                   start_new_session=True, pass_fds=tuple(lock.fileno() for lock in (*locks, job_lock)))
    print(f"GPUs {gpus} started {job.name} (PID {process.pid}).", flush=True)
    return process


def schedule(root, jobs, receipt, gpus):
    active, failed = {}, {}
    next_status = 0.

    def finished(job):
        try:
            return job.complete()
        except (OSError, TypeError, ValueError) as error:
            failed[job] = f"{job.name} has invalid outputs. {error}"
            return True

    try:
        while True:
            for job, (assigned, process) in list(active.items()):
                code = process.poll()
                if code is None:
                    continue
                del active[job]
                print(f"GPUs {assigned} exited {code} for {job.name}.", flush=True)
                if code:
                    SCHEDULER.signal_group(process, signal.SIGTERM)
                    failed[job] = f"{job.name} exited {code}. See {job.log}."
                elif not finished(job):
                    failed[job] = f"{job.name} did not produce complete outputs. See {job.log}."

            leased = {job: claimed for job in jobs if (claimed := locked_gpus(job.lease))}
            busy = {gpu for claimed in leased.values() for gpu in claimed}
            busy.update(gpu for group, _ in active.values() for gpu in group)
            pending, blocked = [], {}
            for job in jobs:
                if job in failed or job in active or job in leased or finished(job):
                    continue
                if missing := job.missing_inputs():
                    blocked[job] = missing
                else:
                    pending.append(job)
            if not pending and not leased and not active:
                failed.update({job: f"{job.name} is missing {', '.join(map(str, paths))}."
                               for job, paths in blocked.items()})
                break
            if pending:
                idle = {gpu for gpu, (_, available) in SCHEDULER.gpu_inventory().items() if available}
                available = idle & gpus - busy
                for job in pending:
                    if len(available) < job.cards:
                        continue
                    verify_source(receipt)
                    require_digest(job.config, receipt["configs"][job.config.relative_to(root).as_posix()])
                    for assigned in combinations(sorted(available), job.cards):
                        try:
                            process = launch(job, assigned)
                        except OSError as error:
                            failed[job] = f"Could not start {job.name}. {error}"
                            break
                        if process is not None:
                            active[job] = assigned, process
                            available.difference_update(assigned)
                            break
            if time.monotonic() >= next_status:
                print(f"{len(active)} active · {len(pending)} ready · {len(blocked)} waiting on inputs "
                      f"· {len(failed)} failed", flush=True)
                next_status = time.monotonic() + 60
            time.sleep(5)
    finally:
        for _, process in active.values():
            SCHEDULER.signal_group(process, signal.SIGTERM)
        for _, process in active.values():
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                SCHEDULER.signal_group(process, signal.SIGKILL)
                process.wait()
    if failed:
        raise RuntimeError("\n".join(failed.values()))


def check_gpus(gpus):
    if len(gpus) < 2 or gpus - PHYSICAL_GPUS:
        raise ValueError("Choose at least two distinct physical GPUs from 0 through 3.")
    if missing := gpus - SCHEDULER.gpu_inventory().keys():
        raise ValueError(f"Unknown physical GPU indices {sorted(missing)}.")


def preflight_jobs(root):
    work = root / "preflight"
    config = config_path(root, "trace", "lora")
    frozen = tuple(work / name / "frozen-reference.json" for name in TASKS)
    baseline = (work / "cases.pt", *frozen)
    trained = work / "training-canary.json"
    phases = (
        ("frozen", 1, (), baseline),
        ("train", 2, baseline, (trained,)),
        ("adapters", 1, (trained,), (work / "adapter-canary.json",)),
        ("prompts", 1, (trained,), (work / "prompt-canary.json",)),
    )
    return [Job(f"Inkling preflight {phase}", (*PREFLIGHT, phase, "--root", str(root)),
                config, work / f"{phase}.log", cards, outputs, inputs)
            for phase, cards, inputs, outputs in phases]


def run_preflight(root, gpus):
    from . import preflight

    check_gpus(gpus)
    receipt = prepared(root)
    verified_weight_digest(MODEL_SNAPSHOT)
    preflight.configure(root, root / "preflight")
    schedule(root, preflight_jobs(root), receipt, gpus)
    preflight.receipt(root, root / "preflight")
    check_preflight(root, receipt)


def execute(root, gpus):
    check_gpus(gpus)
    receipt = prepared(root)
    check_preflight(root, receipt)
    verified_weight_digest(MODEL_SNAPSHOT)
    os.environ["LOOPLORA_INKLING_SNAPSHOT"] = str(MODEL_SNAPSHOT)
    for benchmark in TASKS:
        for arm in ARMS:
            if arm not in PROMPT_ARMS:
                CRG.verify_training(Config(**_read_json(config_path(root, benchmark, arm))), receipt["source_sha256"])
    schedule(root, planned_jobs(root), receipt, gpus)
    from looplora.prompt_evaluation import finalize_prompt
    from looplora.prompt_runtime import load_prompt_config

    verify_source(receipt)
    for benchmark in TASKS:
        for arm in ARMS:
            path = config_path(root, benchmark, arm)
            if arm in PROMPT_ARMS:
                finalize_prompt(load_prompt_config(path), path)
            else:
                finalize(Config(**_read_json(path)))


def status(root):
    if not (root / "preparation.json").is_file():
        print("Preparation pending")
        return
    receipt = prepared(root)
    if (root / "preflight/receipt.json").is_file():
        check_preflight(root, receipt)
        print("Preflight passed")
    else:
        print("Preflight pending")
    jobs = planned_jobs(root)
    for benchmark, tasks in TASKS.items():
        for arm in ARMS:
            path = config_path(root, benchmark, arm)
            evaluated = sum(job.complete() for job in jobs if job.config == path and job.stage > 0)
            saved = sum((path.parent / f"stage-{stage}.pt").is_file() for stage in range(1, len(tasks) + 1))
            print(f"{benchmark:<5} {arm:<12} checkpoints {saved}/{len(tasks)} · evaluation rows {evaluated}/{len(tasks)}")
    for job in [*preflight_jobs(root), *jobs]:
        if assigned := locked_gpus(job.lease):
            print(f"GPUs {assigned} · {job.name}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "preflight", "run", "status"))
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--gpus", type=int, nargs="+", choices=sorted(PHYSICAL_GPUS), default=sorted(PHYSICAL_GPUS))
    args = parser.parse_args()
    root = args.output.resolve()
    if args.action == "status":
        status(root)
        return
    if args.action in ("preflight", "run") and (len(set(args.gpus)) != len(args.gpus) or len(args.gpus) < 2):
        parser.error("Choose at least two distinct physical GPUs from 0 through 3.")

    def stop(_signum, _frame):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, stop)
    root.mkdir(parents=True, exist_ok=True)
    with SCHEDULER.supervisor(root):
        if args.action == "prepare":
            prepare(root)
        elif args.action == "preflight":
            run_preflight(root, set(args.gpus))
        else:
            execute(root, set(args.gpus))


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        raise SystemExit(130) from None
