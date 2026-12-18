"""Measure J, M, R and each native readout KL using the original fixed answer panel."""

from argparse import ArgumentParser
from importlib import import_module
from pathlib import Path

import torch

from looplora import deferred
from looplora.backends import model_snapshot
from looplora.reproduce import require_digest, write_if_unset
from looplora.run import dataset_hash, write_json
from . import runner, evaluation
from .runner import ROOT, BASE, MAIN, DEPTH, protocol, read

ORIGINAL = "experiments.refinement-drift-seed11"
worker = import_module(ORIGINAL + ".worker")
endpoint = import_module(ORIGINAL + ".endpoint_check")
analysis = import_module(ORIGINAL + ".analysis")
MODULE = f"{__package__}.drift"
MEASURES = ROOT / "drift"


def inputs_for(panel, arm, archive):
    model, bench, order = panel["model"], panel["bench"], panel["order"]
    expected = runner.recipe(ROOT, model, bench, arm)
    record = archive["run"]
    if (
        archive["model"] != model
        or archive["arm"] != arm
        or archive["benchmark"] != bench
        or archive["order"] != order
        or set(archive["samples"]) != set(order)
        or archive["evaluation"]["manifest_sha256"] != panel["manifest_sha256"]
        or record["config"] != runner.as_json(runner.configuration_recipe(expected))
        or record.get("estimator") != runner.specification(expected, arm)
    ):
        raise ValueError("Incompatible ablation inputs for drift.")
    for task, sample in archive["samples"].items():
        if any(panel["tasks"][task][k] != sample[k] for k in ("count", "ids_sha256", "test_sha256")):
            raise ValueError(f"Changed drift test panel for {task}.")
    hashes = [protocol.checkpoint(record, i)[1] for i in range(1, len(order) + 1)]
    return panel | {
        "original_inputs_sha256": protocol.digest(panel),
        "ablation_worker_sha256": dataset_hash(Path(__file__)),
        "endpoint_check_sha256": dataset_hash(Path(endpoint.__file__)),
        "runs": {arm: {"archive_sha256": protocol.digest(record), "checkpoints": hashes}},
    }


class Study(worker.Study):
    def record(self, arm):
        if protocol.digest(self.control) != self.meta["runs"][arm]["archive_sha256"]:
            raise ValueError("Altered ablation trajectory.")
        return self.control


def original(model, bench):
    study = Study.load(model, bench, protocol.ROOT)
    record = protocol.archive(model, bench, MAIN)[1]
    proof = read(study.path / "preflight.json")
    meta = read(study.path / MAIN / "complete.json")["metadata"]
    if (
        proof["inputs"] != protocol.digest(study.meta)
        or proof["code"] != worker.code_signature()
        or meta["inputs"] != proof["inputs"]
        or meta["code"] != proof["code"]
        or not proof["results"][MAIN]["exact_native"]
        or not proof["results"][MAIN]["exact_repeat"]
        or study.meta["runs"][MAIN]["archive_sha256"] != protocol.digest(record)
    ):
        raise ValueError("Changed reference measurement.")
    return study


def control(model, bench, arm):
    study = original(model, bench)
    data = evaluation.recheck(model, bench, arm)
    study.control = data["run"]
    study.evaluator = data["evaluator"]
    study.meta = inputs_for(study.meta, arm, data)
    study.path = MEASURES / f"{model}-{bench}"
    cfg = protocol.config(study.control)
    require_digest(Path(cfg.manifest), study.meta["manifest_sha256"])
    return study


def job(model, bench, arm):
    folder = MEASURES / f"{model}-{bench}" / arm
    score = evaluation.score_job(model, bench, arm)
    outputs = tuple(folder / f"{name}.json" for name in ("complete", "runtime", "preflight", "endpoint-replay"))
    cmd = (*runner.command(model, MODULE), "measure", model, bench, arm)
    return BASE.Job(
        f"{model} {bench} {arm} drift",
        cmd,
        score.config,
        folder / "measure.log",
        1,
        outputs,
        (*score.outputs, score.config.with_name("verified.json")),
    )


def first_group(study, task):
    prompts = study.candidates[task]["token_ids"]
    answers = study.targets[task]["answers"]
    lengths = [len(x) + len(y) + 32 for x, y in zip(prompts, answers, strict=True)]
    return next(protocol.batches(lengths, worker.BUDGET[study.model], 64))


@torch.inference_mode()
def preflight(state, study, arm):
    task = "MeetingBank" if study.bench == "trace" else "binary_matrix"
    plan = study.plan(task, first_group(study, task))
    depths = tuple(range(2, DEPTH[study.model] + 1))
    bank = study.restore(state, arm, len(study.meta["order"]))
    if bank is not None:
        raise ValueError("Unexpected prompting path on shared LoRA.")
    old = worker.forward(state.backend, plan, depths, None, verify=True)
    new = worker.forward(state.backend, plan, depths, None)
    torch.testing.assert_close(new, old, atol=0.0, rtol=0.0)
    checks, values = worker.compare(state.backend, plan, old, new, None, None, worker.CHUNK[study.model])
    if any(abs(values["all"][k]).max() > 1e-12 for k in ("J", "M", "R", *(f"L{d}" for d in depths))):
        raise ValueError("Nonzero self-comparison.")
    return {
        "inputs": protocol.digest(study.meta),
        "code": worker.code_signature(),
        "checks": checks,
        "task": task,
        "positions": plan.size,
        "exact_native": True,
        "exact_repeat": True,
    }


def native_identity(study, arm):
    """Resolve the snapshot actually used by worker.runtime in the model's own interpreter."""
    cfg = protocol.config(study.record(arm))
    model = study.model
    trace_cfg = protocol.config(protocol.archive(model, "trace", "lora")[1])
    actual = BASE.MODEL_SNAPSHOT if model == "inkling" else model_snapshot(model, trace_cfg.cache_dir)
    identity = deferred._evaluator_identity(cfg)
    if actual.resolve() != model_snapshot(model, cfg.cache_dir).resolve() or identity != study.evaluator:
        raise ValueError("The drift worker and generation used different weights, model code or dependencies.")
    return protocol.digest(identity)


def check_identity(meta, runtime, evaluator):
    if runtime["native_identity"] != protocol.digest(evaluator) or meta["torch"] != evaluator["torch_version"]:
        raise ValueError("Drift runtime differs from the generation worker.")


def measure(model, bench, arm):
    gpu = runner.leased_gpu(job(model, bench, arm))
    study = control(model, bench, arm)
    directory = study.path / arm
    write_if_unset(directory / "inputs.json", study.meta)
    identity = native_identity(study, arm)
    with worker.runtime(model) as (backend, evidence):
        state = worker.Checkpoints(backend)
        write_if_unset(directory / "preflight.json", preflight(state, study, arm))
        worker.trajectory(state, study, arm, directory)
        replay = endpoint.replay(study, state)
    write_json(directory / "runtime.json", evidence | {"gpu": gpu, "native_identity": identity})
    write_json(directory / "endpoint-replay.json", replay)
    verified(study, arm)


def replay_lengths(replay, answers, group, selected):
    return replay["positions_per_checkpoint"] == sum(len(answers[j]) for j in group) and replay[
        "reference_positions"
    ] == sum(len(answers[j]) for j in selected)


def verified(study, arm):
    directory = study.path / arm
    model = study.model
    if read(directory / "inputs.json") != study.meta:
        raise ValueError("Inconsistent evaluation panel.")
    rows, endpoints, summary, logs = analysis.read_trajectory(directory, study.meta, arm, record=study.record(arm))
    meta, runtime = logs["metadata"], logs["runtime"]
    check_identity(meta, runtime, study.evaluator)
    if model == "inkling":
        ink = import_module("experiments.inkling-fisher-ablation-seed11.drift")
        ink.check_runtime(meta, runtime)
    proof = read(directory / "preflight.json")
    replay = read(directory / "endpoint-replay.json")
    task = "MeetingBank" if study.bench == "trace" else "binary_matrix"
    expected_positions = sum(len(study.targets[task]["answers"][j]) for j in first_group(study, task))
    checks = {"joint", "minimum", "groups"} if model == "ouro" else {"joint", "minimum"}
    if (
        proof["task"] != task
        or proof["positions"] != expected_positions
        or set(proof["checks"]) != checks
        or not all(abs(v) <= 1e-10 for v in proof["checks"].values())
    ):
        raise ValueError("Different preflight inputs or nonzero self-comparison.")
    first = study.meta["order"][0]
    group = first_group(study, first)
    expected = [group[0], group[len(group) // 2], group[-1]]
    last = len(study.meta["order"])
    target = read(directory / "complete.json")["cells"][f"1-{last}"]
    test = replay["results"][arm]
    if (
        meta["code"] != worker.code_signature()
        or meta["chunk"] != worker.CHUNK[model]
        or meta["padded_tokens"] != worker.BUDGET[model]
        or runtime["gpu"] not in BASE.PHYSICAL_GPUS
        or proof["inputs"] != meta["inputs"]
        or proof["code"] != meta["code"]
        or not proof["exact_native"]
        or not proof["exact_repeat"]
        or not replay_lengths(replay, study.targets[first]["answers"], group, expected)
        or replay["task"] != first
        or replay["zero_based_rows"] != expected
        or len(set(expected)) != 3
        or replay["depths"] != meta["depths"]
        or replay["batch"] != len(group)
        or not test["exact_native"]
        or test["cell_sha256"] != target
        or not 0 <= test["max_error"] <= 1e-10
    ):
        raise ValueError("Unverified readouts or independent CPU replay.")
    return rows, endpoints, summary, logs | {"preflight": proof, "endpoint_replay": replay}


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("measure", "check"))
    parser.add_argument("key", nargs="*")
    args = parser.parse_args()
    if args.mode == "measure":
        measure(*args.key)
    else:
        for name in DEPTH:
            for dataset in BASE.TASKS:
                checked = original(name, dataset)
                print(name, dataset, protocol.digest(checked.meta))
