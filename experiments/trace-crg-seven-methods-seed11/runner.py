"""Prepare, tune and run the five missing TRACE/CRG trajectories."""

import argparse
from dataclasses import asdict, dataclass, replace
from importlib import import_module
import json
from pathlib import Path
from statistics import mean
import sys

from looplora.crg_scoring import CRG_TASKS
from looplora.data import ORDERS
from looplora.deferred import _evaluator_identity, finalize
from looplora.prompt_runtime import DEPTH, PROMPT_METHODS, PromptConfig, load_prompt_config, prediction_matches
from looplora.reproduce import require_digest, write_if_unset
from looplora.run import Config, configuration_recipe, dataset_hash, source_hash, write_json


BUNDLE = Path(__file__).resolve().parent
archive = import_module("experiments.trace-spectral-vllm-seed11.runner")
crg = import_module("experiments.crg-algorithmic-seed11.runner")
rank32 = Path("/data0/ziyi/looplora/trace-spectral-rank32-seed11-20261209-math-preflight")
crg_archive = Path("/data0/ziyi/looplora/crg-algorithmic-seed11-20261212-v2")
trace_manifest = Path("/root/.cache/looplora/data/trace-seed11/manifest.json")
MANIFESTS = {"trace": trace_manifest, "crg": crg_archive / "data" / "manifest.json"}
REFERENCE = {"trace": rank32 / "frozen-reference.json", "crg": crg_archive / "frozen-reference.json"}
RATES = (.002, .01)
BENCHMARKS = ("trace", "crg")
TASKS = {"trace": tuple(ORDERS["trace"]["order1"]), "crg": tuple(CRG_TASKS)}
ORDERS_FOR_STUDY = {"trace": "order1", "crg": "algorithmic"}
BASELINE = (sys.executable, "-m", "looplora.deferred")
PROMPTS = (sys.executable, "-m", "looplora.prompt_evaluation")


def read(path):
    return json.loads(path.read_bytes())


def prompt_recipe(root, bench, method, rate, *, development=False):
    path = development_dir(root, bench, method, rate) if development else root / bench / method
    frozen = str(root / bench / "frozen-reference.json")
    common = dict(manifest=str(MANIFESTS[bench]), cache_dir=str(archive.DEFAULT_CACHE),
                  run_dir=str(path), order=ORDERS_FOR_STUDY[bench],
                  method="lora", train_depth=DEPTH, depths=(DEPTH,), primary_depths=(DEPTH,), seed=11,
                  max_length=2048, micro_batch=16, effective_batch=16, microbatch_tokens=8192,
                  calibration_cap=128, calibration_batch=4, activation_checkpointing=True,
                  eval_backend="vllm", deferred_evaluation=True, full_task_grid=True, panel_cap=0, eval_batch=128)
    params = (dict(epochs=5, train_cap=1000, auxiliary_depth_weight=.2) if bench == "trace"
              else dict(epochs=3, train_cap=1600, auxiliary_depth_weight=0.))
    if development:
        params.update(epochs=2, train_cap=256, stage_limit=2, eval_split="dev", eval_cap=64,
                      exclude_test_prompt_duplicates=bench == "trace")
    config = Config(frozen_reference=frozen, **common, **params)
    setting = PromptConfig(config, method, rate, components=12 if bench == "trace" else 10)
    return path / "config.json", setting


def plain_lora_recipe(root):
    config = crg.recipes(root, MANIFESTS["crg"], archive.DEFAULT_CACHE)["inflora"]
    return replace(config, run_dir=str(root / "crg" / "lora"),
                   frozen_reference=str(root / "crg" / "lora-frozen-reference.json"),
                   method="lora", strength=0., learning_rate=.0003, rank=8)


def development_dir(root, bench, method, rate):
    return root / "development" / bench / method / f"lr-{rate:g}"


def configs(root, *, selection=None):
    if selection is not None:
        for bench in BENCHMARKS:
            for method in PROMPT_METHODS:
                yield prompt_recipe(root, bench, method, selection[bench][method]["learning_rate"])
        return
    for bench in BENCHMARKS:
        for method in PROMPT_METHODS:
            for rate in RATES:
                yield prompt_recipe(root, bench, method, rate, development=True)


def store_configs(root, recipes):
    result = {}
    for path, setting in recipes:
        setting.validate()
        payload = configuration_recipe(setting) if isinstance(setting, Config) else asdict(setting)
        path.parent.mkdir(parents=True, exist_ok=True)
        write_if_unset(path, payload)
        if read(path) != json.loads(json.dumps(payload)):
            raise ValueError(f"Recipe changed at {path}. Use the directory for its original settings.")
        result[path.relative_to(root).as_posix()] = dataset_hash(path)
    return result


def prepare(root):
    root.mkdir(parents=True, exist_ok=True)
    with archive.supervisor(root):
        for bench in BENCHMARKS:
            directory = root / bench
            directory.mkdir(exist_ok=True)
            reference = read(REFERENCE[bench])
            if set(reference["scores"]["0"]["4"]) != set(TASKS[bench]):
                raise ValueError(f"Archived frozen reference uses the wrong tasks for {bench}.")
            write_if_unset(directory / "frozen-reference.json", reference)
        plain = plain_lora_recipe(root)
        recipes = [(Path(plain.run_dir) / "config.json", plain), *configs(root)]
        hashes = store_configs(root, recipes)
        (root / "preflight").mkdir(exist_ok=True)
        receipt = {"source_sha256": source_hash(), "study_runner_sha256": dataset_hash(Path(__file__)),
                   "study_preflight_sha256": dataset_hash(BUNDLE / "preflight.py"),
                   "runner_sha256": dataset_hash(Path(archive.__file__)),
                   "preflight_sha256": dataset_hash(archive.PREFLIGHT), "configs": hashes,
                   "manifest": {name: dataset_hash(path) for name, path in MANIFESTS.items()},
                   "files": {f"{bench}/frozen-reference.json": dataset_hash(root / bench / "frozen-reference.json")
                             for bench in BENCHMARKS}}
        write_if_unset(root / "preparation.json", receipt)
        if receipt != read(root / "preparation.json"):
            raise ValueError("Preparation differs from the existing experiment manifest.")


@dataclass(frozen=True)
class StudyWork(archive.Work):
    selection: Path | None = None

    def missing_inputs(self):
        missing = super().missing_inputs()
        if missing or self.selection is None:
            return missing
        if not self.selection.is_file():
            return (self.selection,)
        record = read(self.selection)
        if record["source_sha256"] != source_hash():
            raise ValueError(f"Development selection belongs to another source revision at {self.selection}.")
        position = self.command.index("--config")
        config = Path(self.command[position + 1])
        relative = config.relative_to(self.selection.parent.parent).as_posix()
        require_digest(config, record["settings"][relative])
        return ()


@dataclass(frozen=True)
class Eval(StudyWork):
    tasks: tuple[str, ...] = ()
    prompt: bool = False

    def complete(self):
        for path in self.outputs:
            if not path.is_file():
                return False
            scores = read(path).get("scores" if self.prompt else str(DEPTH), {})
            if set(scores) != set(self.tasks):
                return False
            if self.prompt:
                directory = path.parent.parent / "predictions" / path.stem
                if any(not prediction_matches(directory / f"{task}.json", point) for task, point in scores.items()):
                    return False
        return True


def preflight_job(root):
    probe, _ = prompt_recipe(root, "trace", PROMPT_METHODS[0], RATES[0], development=True)
    output = root / "preflight" / "prompt-vllm.json"
    command = (sys.executable, str(BUNDLE / "preflight.py"), "--config", str(probe), "--output", str(output))
    return archive.Work("Ouro prompt and vLLM parity", command, output.with_suffix(".log"), outputs=(output,))


def plain_jobs(root):
    config_path = root / "crg" / "lora" / "config.json"
    frozen = root / "crg" / "lora-frozen-reference.json"
    command = BASELINE + ("frozen", "--config", str(config_path), "--depth", str(DEPTH), "--output", str(frozen))
    yield archive.Work("CRG frozen Ouro for LoRA", command, frozen.with_suffix(".log"), outputs=(frozen,))
    yield crg.train_job(config_path, frozen, len(TASKS["crg"]))
    for first in range(1, len(TASKS["crg"]) + 1, 2):
        yield crg.evaluate_job(config_path, TASKS["crg"], first, first + 1, frozen)


def query_path(root, bench, development):
    directory = root / "development" / bench if development else root / bench
    return directory / "frozen-queries.pt"


def prompt_jobs(root, bench, *, development):
    selected = root / bench / "selection.json"
    ready = None if development else selected
    rates = RATES if development else (RATES[0],)
    tasks = TASKS[bench][:2] if development else TASKS[bench]
    prefix = f"{bench} {'dev' if development else 'test'}"
    query_file = query_path(root, bench, development)
    template, _ = prompt_recipe(root, bench, PROMPT_METHODS[0], rates[0], development=development)
    query_command = PROMPTS + ("queries", "--config", str(template), "--queries", str(query_file))
    yield StudyWork(f"{prefix} frozen queries", query_command, query_file.with_suffix(".log"),
                    ready, outputs=(query_file,), selection=ready)
    for method in PROMPT_METHODS:
        for rate in rates:
            path, _ = prompt_recipe(root, bench, method, rate, development=development)
            directory = path.parent
            name = f"{prefix} {method}" + (f" {rate:g}" if development else "")
            checkpoints = tuple(directory / f"stage-{i}.pt" for i in range(1, len(tasks) + 1))
            train_command = PROMPTS + ("train", "--config", str(path))
            yield StudyWork(f"{name} training", train_command, directory / "train.log",
                            ready, outputs=(directory / "training.json", *checkpoints), selection=ready)
            for first in range(1, len(tasks) + 1, 2):
                last = min(first + 1, len(tasks))
                command = PROMPTS + ("evaluate", "--config", str(path), "--queries", str(query_file),
                                     "--first", str(first), "--last", str(last))
                outputs = tuple(directory / "evaluation" / f"stage-{i}.json" for i in range(first, last + 1))
                yield Eval(f"{name} stages {first}–{last}", command, directory / f"eval-{first}-{last}.log",
                           query_file, outputs, checkpoints[first - 1:last], selection=ready, tasks=tasks, prompt=True)


@dataclass(frozen=True)
class Selection(archive.Work):
    trials: tuple[Eval, ...] = ()

    def missing_inputs(self):
        return tuple(path for trial in self.trials if not trial.complete() for path in trial.outputs)


def selection_job(root, bench, trials):
    output = root / bench / "selection.json"
    command = (sys.executable, str(Path(__file__)), "select", "--output", str(root), "--bench", bench)
    return Selection(f"{bench} prompt learning rate selection", command, output.with_suffix(".log"),
                     outputs=(output,), trials=tuple(job for job in trials if isinstance(job, Eval)))


def select(root, bench):
    dev = root / "development" / bench
    tasks = TASKS[bench][:2]
    results = {}
    for method in PROMPT_METHODS:
        candidates = []
        for rate in RATES:
            directory = dev / method / f"lr-{rate:g}"
            config_digest = dataset_hash(directory / "config.json")
            stages, artifacts = [], {}
            for stage in range(1, len(tasks) + 1):
                file = directory / "evaluation" / f"stage-{stage}.json"
                row = read(file)
                if (row["stage"] != stage or row["depth"] != DEPTH or set(row["scores"]) != set(tasks)
                        or row["config_sha256"] != config_digest
                        or row["checkpoint_sha256"] != dataset_hash(directory / f"stage-{stage}.pt")):
                    raise ValueError(f"Development selection requires a complete journal at {file}.")
                artifacts[file.relative_to(root).as_posix()] = dataset_hash(file)
                stages.extend(row["scores"][task]["score"] for task in tasks[:stage])
            candidates.append({"learning_rate": rate, "dev_seen_macro": mean(stages), "journals": artifacts})
        best = max(candidates, key=lambda candidate: (candidate["dev_seen_macro"], -candidate["learning_rate"]))
        results[method] = best | {"candidates": candidates}
    settings = [prompt_recipe(root, bench, method, results[method]["learning_rate"]) for method in PROMPT_METHODS]
    hashes = store_configs(root, settings)
    selection = {"benchmark": bench, "metric": "dev_seen_macro", "source_sha256": source_hash(),
                 "settings": hashes, "selected": results}
    path = root / bench / "selection.json"
    write_if_unset(path, selection)
    if read(path) != selection:
        raise ValueError(f"Existing development selection differs from the completed journals in {path}.")


def run_schedule(root, receipt, jobs, gpus, limit):
    failures = archive.schedule(jobs, jobs, root, receipt, gpus, limit)
    if failures:
        raise RuntimeError("\n".join(failures))


def check_receipt(root, receipt):
    archive.verify_source(receipt)
    require_digest(Path(__file__), receipt["study_runner_sha256"])
    require_digest(BUNDLE / "preflight.py", receipt["study_preflight_sha256"])
    for name, path in MANIFESTS.items():
        require_digest(path, receipt["manifest"][name])
    for relative, digest in (receipt["configs"] | receipt["files"]).items():
        require_digest(root / relative, digest)


def execute(root, gpus, limit):
    if gpus is not None and (len(gpus) != len(set(gpus)) or set(gpus) - set(archive.gpu_inventory())):
        raise ValueError("Choose distinct physical GPU indices from nvidia-smi.")
    with archive.supervisor(root):
        receipt = read(root / "preparation.json")
        check_receipt(root, receipt)
        report = import_module("experiments.trace-crg-seven-methods-seed11.report")
        evaluator = _evaluator_identity(plain_lora_recipe(root))
        for bench in BENCHMARKS:
            frozen = read(root / bench / "frozen-reference.json")
            report.verify_evaluator(evaluator, frozen["meta"]["evaluator"], bench)
        write_json(root / "environment-audit.json", evaluator)
        probe = preflight_job(root)
        run_schedule(root, receipt, (probe,), gpus, limit)
        probe_report = read(probe.outputs[0])
        probe_config = Path(probe.command[probe.command.index("--config") + 1])
        if (probe_report["status"] != "passed" or probe_report["source_sha256"] != receipt["source_sha256"]
                or probe_report["config_sha256"] != receipt["configs"][probe_config.relative_to(root).as_posix()]):
            raise ValueError("Prompt training and evaluation require the verified Ouro runtime.")
        jobs = list(plain_jobs(root))
        for bench in BENCHMARKS:
            dev = tuple(prompt_jobs(root, bench, development=True))
            jobs.extend((*dev, selection_job(root, bench, dev)))
        for bench in BENCHMARKS:
            jobs.extend(prompt_jobs(root, bench, development=False))
        run_schedule(root, receipt, tuple(jobs), gpus, limit)
        finalize(plain_lora_recipe(root))
        from looplora.prompt_evaluation import finalize_prompt

        for bench in BENCHMARKS:
            select(root, bench)
            for method in PROMPT_METHODS:
                path = root / bench / method / "config.json"
                finalize_prompt(load_prompt_config(path), path)


def status(root):
    for bench in BENCHMARKS:
        if (root / bench / "selection.json").is_file():
            choices = read(root / bench / "selection.json")["selected"]
            print(bench, {method: row["learning_rate"] for method, row in choices.items()})
        methods = (*PROMPT_METHODS, "lora") if bench == "crg" else PROMPT_METHODS
        for method in methods:
            run = root / bench / method
            checkpoints = len(list(run.glob("stage-*.pt")))
            journals = (run / "evaluation").glob("stage-*.json") if method in PROMPT_METHODS else run.glob("evaluation-*-depth-4.json")
            key = "scores" if method in PROMPT_METHODS else "4"
            matrices = [read(path).get(key, {}) for path in journals]
            cells = sum(len(entries) for entries in matrices)
            count = len(TASKS[bench])
            print(f"{bench} {method}: {checkpoints}/{count} training stages, {cells}/{count**2} test cells")
    print(f"Prompt vLLM preflight: {'present' if (root / 'preflight/prompt-vllm.json').is_file() else 'pending'}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "run", "status", "select"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--gpus", type=int, nargs="+")
    parser.add_argument("--limit", type=int, default=4, choices=range(1, 5))
    parser.add_argument("--bench", choices=BENCHMARKS)
    args = parser.parse_args()
    root = args.output.resolve()
    if args.action == "prepare":
        prepare(root)
    elif args.action == "run":
        execute(root, args.gpus, args.limit)
    elif args.action == "status":
        status(root)
    elif args.bench is None:
        parser.error("--bench is required for development selection.")
    else:
        select(root, args.bench)


if __name__ == "__main__":
    main()
