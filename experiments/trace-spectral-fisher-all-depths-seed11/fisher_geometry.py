"""Rebuild the first two stages' Fisher diagnostics from archived CPU weights.

Loop shares and overlaps describe the retained rank-24 sketches. The readout-one
trace inference uses the uncompressed trace at the matched first-stage anchor.
Endpoint costs use the saved second-stage update and omit the training multiplier.

Run with Python 3.11 and PyTorch. The archive manifests locate the checkpoints
on the data disk. Use --output to write the report to a separate location.
"""

import argparse
import hashlib
import json
import math
from pathlib import Path

import torch


BUNDLE = Path(__file__).resolve().parent
OLD, NEW = "fisher234", "fisher1234"
READOUTS = {OLD: [2, 3, 4], NEW: [1, 2, 3, 4]}
INDEX_PATHS = {
    OLD: BUNDLE.parent / "trace-spectral-fisher-depths-seed11" / "artifacts.json",
    NEW: BUNDLE / "artifacts.json",
}
ORDERS = ("order1", "order2")
STAGES = ("1", "2")
DEPTH = 4
RANK = 24


def load_checkpoint(entry, stage):
    path = Path(entry["path"])
    with path.open("rb") as source:
        if (path.stat().st_size != entry["bytes"]
                or hashlib.file_digest(source, "sha256").hexdigest() != entry["sha256"]):
            raise ValueError(f"Checkpoint size or SHA-256 differs from the archive for {path}.")
        source.seek(0)
        state = torch.load(source, weights_only=True, map_location="cpu")
    if state["done"] != int(stage):
        raise ValueError(f"Unexpected stage in {path}.")
    return state


def same_record(left, right):
    if isinstance(left, dict):
        return left.keys() == right.keys() and all(same_record(value, right[key]) for key, value in left.items())
    if isinstance(left, torch.Tensor):
        return torch.equal(left, right)
    return left == right


def hard_band_factors(branch):
    a, b, sigma = (branch["factors"][name].double() for name in ("a", "b", "sigma"))
    if (not branch["spectral"] or branch["gamma"] != 1 or "input_basis" in branch
            or a.shape[0] != b.shape[1] or b.shape[1] != sigma.numel()
            or branch.get("rank_budget", sigma.numel()) != 8 or sigma.numel() != 8):
        raise ValueError("Expected four hard, rank-two spectral bands.")
    left = (b * sigma).T.reshape(DEPTH, 2, -1).transpose(1, 2)
    right = a.reshape(DEPTH, 2, -1)
    return left, right


def analyze_order(checkpoints, order, manifest_sha256):
    states = {method: {stage: load_checkpoint(entry, stage) for stage, entry in stages.items()}
              for method, stages in checkpoints.items()}
    reference = states[OLD]["1"]
    projection_names = sorted(reference["bank"])
    tasks = {f"stage_{stage}": states[OLD][stage]["steps"][stage]["task"] for stage in STAGES}
    calibration = {method: stages["1"]["steps"]["1"]["calibration"] for method, stages in states.items()}
    tokens = calibration[OLD]["tokens"]
    if len(projection_names) != 48 or tokens <= 0:
        raise ValueError(f"Unexpected projection or token count for {order}.")
    for method, stages in states.items():
        counts = calibration[method]
        if (counts["rank"] != RANK or counts["tokens"] != tokens
                or counts["tokens_by_depth"] != dict.fromkeys(READOUTS[method], tokens)):
            raise ValueError(f"Calibration counts differ for {order} {method}.")
        for stage, state in stages.items():
            config = state["config"]
            if (config["order"] != order or config["seed"] != 11 or config["model"] != "ouro"
                    or config["method"] != "looplora_spectral" or config["train_depth"] != DEPTH
                    or config["spectral_fisher_depths"] != READOUTS[method] or config["probe_width"] != 8
                    or state["evaluation"]["manifest_sha256"] != manifest_sha256
                    or state["evaluation"]["model_revision"] != reference["evaluation"]["model_revision"]
                    or any(config[key] != reference["config"][key]
                           for key in ("calibration_cap", "calibration_batch", "max_length"))
                    or sorted(state["bank"]) != projection_names
                    or any(step["task"] != tasks[f"stage_{number}"] for number, step in state["steps"].items())):
                raise ValueError(f"Checkpoint protocol differs for {order} {method} stage {stage}.")

    block_trace = {method: torch.zeros(DEPTH, dtype=torch.float64) for method in states}
    full_trace = dict.fromkeys(states, 0.0)
    principal_cosines = []
    projected_trace = 0.0
    endpoint_cost = {method: {update: {"cost": 0.0, "loop_1_cost": 0.0} for update in states}
                     for method in states}
    movement_squared = dict.fromkeys(states, 0.0)
    for name in projection_names:
        columns, subspaces, bands = {}, {}, {}
        anchor = reference["bank"][name]["all"]["branches"][0]
        for method, stages in states.items():
            first, second = (stages[stage]["bank"][name]["all"] for stage in STAGES)
            snapshot, = first["history"]
            if (not same_record(first["branches"][0], anchor)
                    or not same_record(second["branches"][0], anchor)
                    or not same_record(second["history"][0], snapshot)
                    or first["active"] or second["active"] or len(second["branches"]) != 2):
                raise ValueError(f"Expected an unchanged first-stage anchor in {order} {method} {name}.")

            basis = snapshot["basis"].double()
            eigenvalues = snapshot["values"].double()
            if basis.shape[1] != RANK or eigenvalues.shape != (RANK,) or not (eigenvalues > 0).all():
                raise ValueError(f"Unexpected Fisher summary rank in {order} {method} {name}.")
            subspaces[method] = torch.linalg.qr(basis).Q
            # Each contiguous input-width block corresponds to one loop.
            columns[method] = (basis * eigenvalues.sqrt()).reshape(DEPTH, -1, RANK)
            block_trace[method] += columns[method].square().sum(dim=(1, 2))
            full_trace[method] += snapshot["trace"]

            left, right = bands[method] = hard_band_factors(second["branches"][1])
            # Compute the squared Frobenius norm from two small Gram matrices.
            movement_squared[method] += float(((left[0].T @ left[0]) * (right[0] @ right[0].T)).sum())

        cosines = torch.linalg.svdvals(subspaces[OLD].T @ subspaces[NEW])
        principal_cosines.append(float(cosines.square().mean()))
        projected_trace += float((subspaces[OLD].T @ columns[NEW].flatten(0, 1)).square().sum())

        for scoring_method, weighted_basis in columns.items():
            for update_method, (left, right) in bands.items():
                effects = left @ (right @ weighted_basis)
                cell = endpoint_cost[scoring_method][update_method]
                cell["cost"] += float(effects.sum(dim=0).square().sum())
                cell["loop_1_cost"] += float(effects[0].square().sum())

    captured = {method: float(trace.sum()) for method, trace in block_trace.items()}
    for method, counts in calibration.items():
        if (not math.isclose(full_trace[method], counts["trace_sum"], rel_tol=1e-10)
                or not math.isclose(captured[method], counts["captured_trace_sum"], rel_tol=1e-6)):
            raise ValueError(f"Recomputed trace differs from the calibration log for {order} {method}.")

    # At the same anchor, readouts 2–4 reuse their calibration examples and
    # sampling streams. The pre-truncation trace is averaged over readouts.
    pooled_trace = len(READOUTS[NEW]) * full_trace[NEW]
    readout_1_trace = pooled_trace - len(READOUTS[OLD]) * full_trace[OLD]
    if not 0 <= readout_1_trace <= pooled_trace:
        raise ValueError(f"Invalid inferred depth-one trace for {order}.")
    quantiles = torch.quantile(torch.tensor(principal_cosines, dtype=torch.float64),
                               torch.tensor([0, .25, .5, .75, 1], dtype=torch.float64))
    return {
        "tasks": tasks,
        "checkpoints": checkpoints,
        "stage_1": {
            "calibration_tokens_per_readout": tokens,
            "sketches": {method: {"full_trace": full_trace[method], "captured_trace": captured[method],
                                  "loop_block_share": (trace / captured[method]).tolist()}
                         for method, trace in block_trace.items()},
            "readout_1_full_trace": readout_1_trace,
            "readout_1_full_trace_share": readout_1_trace / pooled_trace,
            "subspace_overlap": {
                "mean_squared_principal_cosine": dict(zip(("min", "q25", "median", "q75", "max"),
                                                          quantiles.tolist(), strict=True)),
                "new_trace_in_old_subspace_share": projected_trace / captured[NEW],
            },
        },
        "stage_2": {
            "endpoint_cost": endpoint_cost,
            "loop_1_displacement_frobenius": {method: math.sqrt(value) for method, value in movement_squared.items()},
        },
    }


def round_floats(value):
    if isinstance(value, dict):
        return {key: round_floats(item) for key, item in value.items()}
    if isinstance(value, list):
        return [round_floats(item) for item in value]
    return round(value, 9) if isinstance(value, float) else value


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=BUNDLE / "report" / "fisher-geometry.json")
    args = parser.parse_args()
    torch.set_num_threads(2)

    raw = {method: path.read_bytes() for method, path in INDEX_PATHS.items()}
    digests = {method: hashlib.sha256(data).hexdigest() for method, data in raw.items()}
    indices = {method: json.loads(data) for method, data in raw.items()}
    manifest_sha256 = indices[NEW]["manifest_sha256"]
    if (digests[OLD] != indices[NEW]["fisher234_archive_sha256"]
            or indices[OLD]["manifest_sha256"] != manifest_sha256):
        raise ValueError("The three-readout index differs from the archive recorded by the four-readout experiment.")

    report = {
        "seed": 11, "history_rank": RANK, "projection_count": 48, "readouts": READOUTS,
        "data_manifest_sha256": manifest_sha256,
        "archive_indices": {method: {"path": str(path.relative_to(BUNDLE.parent.parent)), "sha256": digests[method]}
                            for method, path in INDEX_PATHS.items()},
        "orders": {},
    }
    for order in ORDERS:
        checkpoints = {method: {stage: index["checkpoints"][order][method][stage] for stage in STAGES}
                       for method, index in indices.items()}
        report["orders"][order] = analyze_order(checkpoints, order, manifest_sha256)
    args.output.write_text(json.dumps(round_floats(report), indent=2, sort_keys=True, allow_nan=False) + "\n",
                           encoding="utf-8")


if __name__ == "__main__":
    main()
