"""Evaluate the Inkling controls on exactly the original readout and token panel."""

import argparse
from importlib import import_module
from pathlib import Path
import signal
import sys

import torch

from looplora.deferred import _read_json
from looplora.reproduce import require_digest, write_if_unset
from looplora.run import dataset_hash, write_json
from . import results, runner

DRIFT = "experiments.refinement-drift-seed11"
worker = import_module(DRIFT + ".worker")
protocol = import_module(DRIFT + ".protocol")
endpoint = import_module(DRIFT + ".endpoint_check")
analysis = import_module(DRIFT + ".analysis")
ROOT = runner.ROOT / "drift"
BASE = runner.BASE
MAIN = runner.MAIN
MODULE = f"{__package__}.drift"


def inputs_for(original, arm, record):
    if arm not in runner.ARMS or original["model"] != "inkling":
        raise ValueError("Only the three new Inkling controls belong to this measurement.")
    hashes = [protocol.checkpoint(record, k)[1] for k in range(1, len(original["order"]) + 1)]
    return original | {
        "original_inputs_sha256": protocol.digest(original),
        "ablation_worker_sha256": dataset_hash(Path(__file__)),
        "endpoint_check_sha256": dataset_hash(Path(endpoint.__file__)),
        "runs": {arm: {"archive_sha256": protocol.digest(record), "checkpoints": hashes}},
    }


class Study(worker.Study):
    def record(self, arm):
        if arm not in self.meta["runs"] or protocol.digest(self.control) != self.meta["runs"][arm]["archive_sha256"]:
            raise ValueError("Changed ablation run.")
        return self.control


def reference(bench):
    study = Study.load("inkling", bench, protocol.ROOT)
    record = results.read(bench, MAIN)["run"]
    proof = _read_json(study.path / "preflight.json")
    evidence = proof["results"][MAIN]
    old = _read_json(study.path / MAIN / "complete.json")
    if (proof["inputs"] != protocol.digest(study.meta) or proof["code"] != worker.code_signature()
            or old["metadata"]["code"] != proof["code"] or old["metadata"]["inputs"] != proof["inputs"]
            or not evidence["exact_native"] or not evidence["exact_repeat"]
            or study.meta["runs"][MAIN]["archive_sha256"] != protocol.digest(record)):
        raise ValueError("Original Inkling inputs, measurement or rank-8 archive changed.")
    return study


def control(bench, arm):
    base = reference(bench)
    data = results.read(bench, arm)
    record = data["run"]
    directory = runner.ROOT / bench / arm
    if (_read_json(directory / "config.json") != record["config"] or data["order"] != base.meta["order"]
            or dataset_hash(Path(record["config"]["manifest"])) != base.meta["manifest_sha256"]):
        raise ValueError("Incompatible ablation inputs.")
    for task, item in data["samples"].items():
        if any(base.meta["tasks"][task][k] != item[k] for k in ("ids_sha256", "count", "test_sha256")):
            raise ValueError("Diagnostic inputs differ from the generation panel.")
    for i in range(1, len(data["order"]) + 1):
        require_digest(*protocol.checkpoint(record, i))
    base.meta = inputs_for(base.meta, arm, record)
    base.path = ROOT / bench
    base.control = record
    return base


def job(bench, arm):
    root = runner.ROOT / bench / arm
    folder = ROOT / bench / arm
    outputs = tuple(folder / f"{p}.json" for p in ("complete", "runtime", "preflight", "endpoint-replay"))
    cmd = (sys.executable, "-m", MODULE, "worker", "--bench", bench, "--arm", arm)
    return BASE.Job(f"{bench} {arm} refinement drift", cmd, root / "config.json", folder / "measure.log", 1,
                    outputs, (root / "results.json", root / "frozen-storage.json", results.REPORT / bench / f"{arm}.json"))


@torch.inference_mode()
def preflight(state, study, arm):
    task = "MeetingBank" if study.bench == "trace" else "binary_matrix"
    prompts = study.candidates[task]["token_ids"]
    answers = study.targets[task]["answers"]
    lengths = [len(x) + len(y) + 32 for x, y in zip(prompts, answers, strict=True)]
    group = next(protocol.batches(lengths, worker.BUDGET["inkling"], 64))
    plan = study.plan(task, group)
    bank = study.restore(state, arm, len(study.meta["order"]))
    if bank is not None:
        raise ValueError("Unexpected soft prompts in rank-8 controls.")
    old = worker.forward(state.backend, plan, (2, 3), None, verify=True)
    new = worker.forward(state.backend, plan, (2, 3), None)
    torch.testing.assert_close(old, new, atol=0, rtol=0)
    checks, values = worker.compare(state.backend, plan, old, new, None, None, worker.CHUNK["inkling"])
    if any(abs(values["all"][key]).max() > 1e-12 for key in ("J", "M", "R", "L2", "L3")):
        raise ValueError("Failed the same-checkpoint drift check.")
    return {"inputs": protocol.digest(study.meta), "code": worker.code_signature(), "checks": checks,
            "task": task, "positions": plan.size, "exact_native": True, "exact_repeat": True}


def measure(bench, arm):
    task = job(bench, arm)
    gpu = runner.leased_gpu(task)
    study = control(bench, arm)
    directory = study.path / arm
    write_if_unset(directory / "inputs.json", study.meta)
    with worker.runtime("inkling") as (backend, evidence):
        state = worker.Checkpoints(backend)
        proof = preflight(state, study, arm)
        write_if_unset(directory / "preflight.json", proof)
        worker.trajectory(state, study, arm, directory)
        replay = endpoint.replay(study, state)
    write_json(directory / "runtime.json", evidence | {"gpu": gpu})
    write_json(directory / "endpoint-replay.json", replay)


def check_runtime(meta, runtime):
    proof = dataset_hash(runner.PACK.relative_runtime.CONTROL)
    if (meta["code"] != worker.code_signature() or meta["padded_tokens"] != worker.BUDGET["inkling"]
            or runtime["preflight_sha256"] != proof
            or meta["chunk"] != worker.CHUNK["inkling"] or runtime["weights"]["checked"] != 693
            or runtime["weights"]["state_sha256"] != runner.PACK.storage.STATE_SHA256
            or runtime["weights"]["expanded"] != 40):
        raise ValueError("Incompatible measurement model or code.")
    runner.PACK.relative_runtime.verify_binding(runtime, proof)


def check_selection(study, replay):
    task = study.meta["order"][0]
    prompts = study.candidates[task]["token_ids"]
    answers = study.targets[task]["answers"]
    lengths = [len(x) + len(y) + 32 for x, y in zip(prompts, answers, strict=True)]
    group = next(protocol.batches(lengths, worker.BUDGET["inkling"], 64))
    selected = [group[0], group[len(group) // 2], group[-1]]
    if (replay["task"] != task or replay["depths"] != [2, 3] or replay["batch"] != len(group)
            or replay["positions_per_checkpoint"] != sum(len(answers[i]) for i in group)
            or replay["zero_based_rows"] != selected or len(set(selected)) != 3
            or replay["reference_positions"] != sum(len(answers[i]) for i in selected)):
        raise ValueError("Incorrect native replay task or sample selection.")


def verified(study, arm, record):
    directory = study.path / arm
    if arm != MAIN and _read_json(directory / "inputs.json") != study.meta:
        raise ValueError("Mismatched diagnostic panel.")
    rows, endpoints, summary, logs = analysis.read_trajectory(directory, study.meta, arm, record=record)
    meta, runtime = logs["metadata"], logs["runtime"]
    check_runtime(meta, runtime)
    if arm != MAIN:
        proof = _read_json(directory / "preflight.json")
        replay = _read_json(directory / "endpoint-replay.json")
        check_selection(study, replay)
        probe = replay["results"][arm]
        last = len(study.meta["order"])
        expected = _read_json(directory / "complete.json")["cells"][f"1-{last}"]
        if (proof["inputs"] != meta["inputs"] or proof["code"] != meta["code"]
                or not proof["exact_native"] or not proof["exact_repeat"] or not probe["exact_native"]
                or probe["cell_sha256"] != expected or not 0 <= probe["max_error"] <= 1e-10
                or type(runtime.get("gpu")) is not int or runtime["gpu"] not in BASE.PHYSICAL_GPUS):
            raise ValueError(f"Failed native and CPU endpoint replay for {arm}.")
        logs = logs | {"preflight": proof, "endpoint_replay": replay}
    return rows, endpoints, summary, logs


def run(selected, gpus):
    queue = [job(b, a) for b, a in selected]
    for task in queue:
        task.log.parent.mkdir(parents=True, exist_ok=True)
    with BASE.SCHEDULER.supervisor(ROOT):
        BASE.schedule(runner.ROOT, queue, _read_json(runner.ROOT / "preparation.json"), gpus)
    for b, a in selected:
        study = control(b, a)
        verified(study, a, study.record(a))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("run", "worker", "check-reference"))
    parser.add_argument("--bench", choices=BASE.TASKS)
    parser.add_argument("--arm", choices=runner.ARMS)
    parser.add_argument("--gpus", type=int, choices=range(4), nargs="+", default=list(range(4)))
    options = parser.parse_args()

    def interrupt(_sig, _frame):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, interrupt)
    if options.mode == "worker":
        measure(options.bench, options.arm)
    elif options.mode == "check-reference":
        for b in BASE.TASKS:
            values = verified(reference(b), MAIN, results.read(b, MAIN)["run"])
            print(b, len(values[0]), values[2]["profile"]["all"]["terminal"]["R"])
    else:
        selected = [(b, a) for b, a in runner.PRIORITY if (not options.bench or b == options.bench)
                    and (not options.arm or a == options.arm)]
        run(selected, set(options.gpus))
