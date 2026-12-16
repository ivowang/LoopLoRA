"""Compare the first Ouro rank-8 checkpoints and their independent greedy evaluations."""

from hashlib import sha256
import json
from pathlib import Path

import torch
from safetensors import safe_open

from looplora.adapters import Basis
from looplora.backends import ouro_snapshot
from looplora.deferred import _read_json, _sample_identity
from looplora.reproduce import require_digest
from looplora.run import Config, write_json
from looplora.training import METHODS
from looplora.vllm_backend import projection_state
from . import comparison, trajectory


def read_predictions(path, point):
    rows = json.loads(require_digest(path, point["predictions_sha256"]).read_bytes())
    if _sample_identity(rows) != (point["count"], point["ids_sha256"]):
        raise ValueError(f"Test examples do not match the evaluation at {path}.")
    return rows


def differences(reference, current):
    if [r["id"] for r in current] != [r["id"] for r in reference]:
        raise ValueError("Mismatched first-stage test order.")
    return {"count": len(reference),
            **{key: sum(a[field] != b[field] for a, b in zip(reference, current, strict=True))
               for key, field in (("different_text", "prediction"), ("different_finish_reason", "finish_reason"))}}


def fingerprints(run, weights):
    """Use the production projection fold on CPU. No inference is performed here."""
    config = Config(**run["config"])
    method = METHODS[config.method]
    basis = Basis(method.basis, config.train_depth, config.half_life, config.continuation)
    directory = Path(run["run_directory"])
    files = run["artifacts"]["checkpoints"]
    checkpoint = files.get("1") or files["stage-1.pt"]
    path = require_digest(directory / "stage-1.pt", checkpoint["sha256"])
    bank = torch.load(path, map_location="cpu", weights_only=True, mmap=True)["bank"]
    factors = comparison.OURO.FISHER_REPORT.factor_digest(bank)
    if (factors != run["artifacts"]["stage1_factors_sha256"]
            or set(bank) != {f"core.{i}.{p}_proj" for i in range(24) for p in ("q", "v")}):
        raise ValueError(f"First-stage checkpoint differs from the run at {directory}.")
    digest = sha256()
    for key, part in sorted(bank.items()):
        _, layer, projection = key.split(".")
        tensor = weights.get_tensor(f"model.layers.{layer}.self_attn.{projection}.weight")
        shared, corrections = projection_state(tensor.to(getattr(torch, config.dtype)), part, method, basis, 4)
        if any(c is not None for c in corrections):
            raise ValueError("Unexpected per-depth update.")
        digest.update(key.encode())
        digest.update(shared.contiguous().view(torch.uint8).numpy().tobytes())
    return {"stage1_factors_sha256": factors, "cpu_fold_sha256": digest.hexdigest()}


def check_equal(records):
    for field in ("stage1_factors_sha256", "cpu_fold_sha256"):
        if len({row[field] for row in records}) != 1:
            raise ValueError(f"Different first-stage {field} within the same task stream.")


def audit(runs, weights):
    results = {}
    reference = {}
    for arm in ("ours-rank8", *comparison.OURO.ABLATION_ARMS):
        run = runs[arm]
        directory = Path(run["run_directory"]) / "predictions/stage-1-depth-4"
        cells = run["matrix"]["1"]
        tasks = {}
        for task, cell in cells.items():
            records = read_predictions(directory / f"{task}.json", cell)
            if arm == "ours-rank8":
                reference[task] = records
            tasks[task] = differences(reference[task], records)
        if tasks.keys() != reference.keys():
            raise ValueError("Incomplete task set.")
        totals = {key: sum(row[key] for row in tasks.values()) for key in next(iter(tasks.values()))}
        results[arm] = {**fingerprints(run, weights), "tasks": tasks, **totals,
                        "first_stage_average": sum(point["score"] for point in cells.values()) / len(cells)}
    check_equal(results.values())
    return results


def main():
    trace = {}
    for arm in trajectory.ABLATIONS:
        data = _read_json(trajectory.REPORT / "ouro-trace" / f"{arm}.json")
        trajectory.verify("ouro-trace", arm, data)
        trace[arm] = data["run"]
    crg, _ = comparison.audited_benchmark(comparison.OURO.ARCHIVE, "crg", 4)
    evaluator = comparison.evaluation_inputs("trace", 4)["evaluator"]
    expected = evaluator["hf_snapshot_weights_sha256"]
    if crg["frozen_reference"]["evaluator"]["hf_snapshot_weights_sha256"] != expected:
        raise ValueError("Different Ouro snapshots.")
    path = ouro_snapshot(trace["ours-rank8"]["config"]["cache_dir"]) / "model.safetensors"
    with safe_open(require_digest(path, expected), framework="pt", device="cpu") as weights:
        data = {"reference": "ours-rank8", "weights_sha256": expected,
                "trace": audit(trace, weights), "crg": audit(crg["ablations"], weights)}
    write_json(trajectory.REPORT / "first-stage.json", data)


if __name__ == "__main__":
    main()
