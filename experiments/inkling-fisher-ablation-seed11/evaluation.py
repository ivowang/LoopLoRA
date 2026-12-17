"""Generate complete depth-three Inkling test matrices with the native vLLM backend."""

import argparse
from importlib import import_module
from pathlib import Path
import signal
import sys

from looplora import deferred
from looplora.deferred import _read_json
from looplora.reproduce import require_digest, write_if_unset
from looplora.run import dataset_hash
from . import runner

BASE = runner.BASE
ROOT = runner.ROOT
NATIVE_DIR = Path(runner.STORAGE.__file__).parent
REUSE = import_module(runner.NATIVE + ".vllm_stage_reuse")
MODULE = f"{__package__}.evaluation"
RANGES = {"trace": ((1, 4), (5, 8)), "crg": ((1, 4), (5, 7), (8, 10))}


def main_result(bench):
    return _read_json(NATIVE_DIR / "report" / f"inkling-{bench}" / "ours-rank8.json")


def proof_file(bench):
    name = "inkling-trace-reuse.json" if bench == "trace" else "inkling-reuse.json"
    return NATIVE_DIR / "report/efficiency" / name


def check_reuse(proof, evaluator, protocol, order, samples):
    stages = proof["stages"]
    if (not proof["exact_parity"] or proof["differences"] or proof["model"] != "inkling" or proof["depth"] != 3
            or proof["evaluator"] != evaluator or proof["evaluation"] != protocol
            or len(set(stages)) < 2 or set(order) != set(samples)
            or sorted(map(int, proof["reference_journals_sha256"])) != stages
            or proof["predictions_compared"] != len(stages) * sum(v["count"] for v in samples.values())):
        raise ValueError("The two-row vLLM parity control must match the full test protocol.")


def check_protocol(bench, cfg):
    run = REUSE.ArchivedRun(cfg)
    original = main_result(bench)
    proof = _read_json(proof_file(bench))
    check_reuse(proof, run.evaluator, run.protocol, run.order, original["samples"])
    if run.order != original["order"] or not cfg.full_task_grid or cfg.eval_cap or cfg.eval_split != "test":
        raise ValueError("Expected the main task stream and complete evaluation grid.")
    for stage, digest in proof["reference_journals_sha256"].items():
        require_digest(Path(proof["run"]) / f"evaluation-{stage}-depth-3.json", digest)
    for task, item in original["samples"].items():
        if run.identities(task, 3)[0] != (item["count"], item["ids_sha256"]):
            raise ValueError(f"Changed test sample order for {task}.")
    return run


def trainer(bench, arm):
    job, = (j for j in runner.jobs(ROOT, dev=False)
            if j.config.parent == ROOT / bench / arm)
    return job


def blocks(bench, arm):
    job = trainer(bench, arm)
    folder = job.config.parent
    result = {}
    for first, last in RANGES[bench]:
        name = f"eval-{first}-{last}"
        cmd = (sys.executable, "-m", MODULE, "worker", "--bench", bench, "--arm", arm, "--first", str(first))
        result[first, last] = BASE.Job(f"{bench} {arm} vLLM {first}-{last}", cmd, job.config,
                                       folder / f"{name}.log", 1, (folder / f"{name}.json",), job.outputs)
    return result


def block_record(run, bench, first, last):
    journals = {}
    for stage in range(first, last + 1):
        header = run.shard_metadata(stage, 3, run.checkpoint_hash(stage))
        run.read_shard(stage, 3, header, complete=True)
        journals[str(stage)] = dataset_hash(run.journal(stage, 3))
    return {"depth": 3, "first": first, "last": last, "journals": journals,
            "reuse_proof_sha256": dataset_hash(proof_file(bench)),
            "evaluation_sha256": dataset_hash(Path(__file__)),
            "config_sha256": dataset_hash(run.root / "config.json"),
            "training_receipt_sha256": dataset_hash(run.root / "frozen-storage.json")}


def worker(bench, arm, first):
    (first, last), = (bounds for bounds in RANGES[bench] if bounds[0] == first)
    job = blocks(bench, arm)[first, last]
    gpu = runner.leased_gpu(job)
    training = trainer(bench, arm)
    runner.verify_worker(training, bench, False)
    cfg = runner.binding(training, bench, False)
    run = check_protocol(bench, cfg)
    REUSE.evaluate_range(cfg, first, last)
    record = block_record(run, bench, first, last)
    write_if_unset(job.outputs[0], record | {"gpu": gpu})


def finalize(bench, arm):
    job = trainer(bench, arm)
    runner.verify_worker(job, bench, False)
    cfg = runner.binding(job, bench, False)
    run = check_protocol(bench, cfg)
    for (first, last), block in blocks(bench, arm).items():
        record = _read_json(block.outputs[0])
        if (record.pop("gpu") not in BASE.PHYSICAL_GPUS
                or record != block_record(run, bench, first, last)):
            raise ValueError(f"Incomplete or changed evaluation for {block.name}.")
    return deferred.finalize(cfg)


def run(selected, gpus):
    jobs = [job for bench, arm in selected for job in blocks(bench, arm).values()]
    lock = ROOT / "generation"
    lock.mkdir(exist_ok=True)
    with BASE.SCHEDULER.supervisor(lock):
        BASE.schedule(ROOT, jobs, _read_json(ROOT / "preparation.json"), gpus)
        for bench, arm in selected:
            finalize(bench, arm)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("run", "worker", "finalize"))
    parser.add_argument("--bench", choices=RANGES)
    parser.add_argument("--arm", choices=runner.ARMS)
    parser.add_argument("--first", type=int)
    parser.add_argument("--gpus", type=int, choices=range(4), nargs="+", default=list(range(4)))
    options = parser.parse_args()

    def interrupt(_sig, _frame):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, interrupt)
    selected = [(b, a) for b, a in runner.PRIORITY
                if (not options.bench or b == options.bench) and (not options.arm or a == options.arm)]
    if options.mode == "worker":
        worker(options.bench, options.arm, options.first)
    elif options.mode == "run":
        run(selected, set(options.gpus))
    else:
        for b, a in selected:
            finalize(b, a)
