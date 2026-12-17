"""Seal preflight receipts, the CPU first-stage fold and per-block evaluation provenance."""

from hashlib import sha256
from importlib import import_module
import os
from pathlib import Path

import torch

from looplora.adapters import Basis
from looplora.deferred import _read_json
from looplora.reproduce import require_digest, write_if_unset
from looplora.run import Config, dataset_hash
from looplora.training import METHODS
from looplora.vllm_backend import projection_state
from . import evaluation, runner

compare = import_module(runner.NATIVE + ".comparison")


def bundle():
    return Path(os.environ.get("LOOPLORA_INKLING_ABLATION_BUNDLE", runner.HERE)).resolve()


PREFLIGHT = bundle() / "preflight"


@torch.inference_mode()
def anchor(run):
    """Fold the 24 original Q/V linears on CPU without using any history summaries."""
    cfg = Config(**run["config"])
    basis = Basis(METHODS[cfg.method].basis, cfg.train_depth, cfg.half_life, cfg.continuation)
    saved = run["artifacts"]["checkpoints"]["1"]
    file = require_digest(Path(cfg.run_dir) / "stage-1.pt", saved["sha256"])
    checkpoint = torch.load(file, map_location="cpu", weights_only=True)
    bank = checkpoint["bank"]
    storage = runner.PACK.storage
    records = _read_json(runner.CACHE / "weights.json")["state_dict"]
    if (storage.state_digest(records) != storage.STATE_SHA256 or checkpoint["done"] != 1
            or set(bank) != {f"core.{i}.{p}_proj" for i in range(6, 18) for p in ("q", "v")}):
        raise ValueError("Unexpected Inkling first-stage weights or frozen snapshot.")
    frozen = torch.load(runner.CACHE / "rest.pt", map_location="cpu", weights_only=True, mmap=True)
    digest = sha256()
    for key, part in sorted(bank.items()):
        _, layer, proj = key.split(".")
        name = f"model.layers.{layer}.self_attn.{proj}.linear.weight"
        weight = frozen[name]
        if storage.tensor_record(weight) != records[name]:
            raise ValueError(f"Different frozen weight for {name}.")
        shared, extra = projection_state(weight, part, METHODS[cfg.method], basis, 3)
        if any(x is not None for x in extra):
            raise ValueError("Unexpected depth-specific correction.")
        digest.update(key.encode() + shared.contiguous().view(torch.uint8).numpy().tobytes())
    return dict(first_factors=runner.SHARED.factor_digest(bank), cpu_fold_sha256=digest.hexdigest(), projections=len(bank))


def export():
    PREFLIGHT.mkdir(exist_ok=True, parents=True)
    for source, name in (("preflight/preparation.json", "dev-configs.json"),
                         ("preflight/receipt.json", "dev-receipt.json"), ("preparation.json", "test-configs.json")):
        path = runner.ROOT / source
        write_if_unset(PREFLIGHT / name, _read_json(path))
        require_digest(PREFLIGHT / name, dataset_hash(path))
    receipt = _read_json(PREFLIGHT / "dev-receipt.json")
    if receipt["status"] != "passed" or len(receipt["runs"]) != 6:
        raise ValueError("Expected six two-stage development runs.")
    values = {bench: anchor(evaluation.main_result(bench)["run"]) for bench in runner.STORAGE.ROOTS}
    write_if_unset(PREFLIGHT / "main-anchors.json", values)
    return values


def check_blocks(bench, arm, files, storage, blocks):
    prefix = f"{bench}/{arm}/"
    if not isinstance(blocks, list) or len(blocks) != len(evaluation.RANGES[bench]):
        raise ValueError("Missing vLLM block receipts.")
    for (first, last), block in zip(evaluation.RANGES[bench], blocks, strict=True):
        expected = {str(s): files[prefix + f"evaluation-{s}-depth-3.json"] for s in range(first, last + 1)}
        if (type(block.get("gpu")) is not int or block["gpu"] not in runner.BASE.PHYSICAL_GPUS or
                block != dict(first=first, last=last, depth=3, journals=expected, gpu=block["gpu"],
                              config_sha256=files[prefix + "config.json"],
                              training_receipt_sha256=compare.json_digest(storage),
                              evaluation_sha256=dataset_hash(Path(evaluation.__file__)),
                              reuse_proof_sha256=dataset_hash(evaluation.proof_file(bench)))):
            raise ValueError("Inconsistent vLLM generation record.")


def check_differences(samples, changes):
    if not isinstance(changes, dict) or set(changes) != set(samples):
        raise ValueError("Missing first-stage comparison.")
    for task, row in changes.items():
        if (set(row) != {"text", "count", "finish_reason"} or row["count"] != samples[task]["count"]
                or any(type(n) is not int or not 0 <= n <= row["count"] for n in row.values())):
            raise ValueError(f"Unexpected comparison counts for {task}.")


def verify(bench, arm, data):
    prior = _read_json(PREFLIGHT / "main-anchors.json")[bench]
    configs = _read_json(PREFLIGHT / "test-configs.json")
    storage = data["frozen_storage"]
    if (storage.get("development_sha256") != dataset_hash(PREFLIGHT / "dev-receipt.json")
            or storage.get("first_factors") != prior["first_factors"] or data.get("anchor") != prior
            or storage["config_sha256"] != configs["configs"][f"{bench}/{arm}/config.json"]):
        raise ValueError("Different first-stage factors, folded projections, configuration or preflight.")
    for stage, item in data["run"]["artifacts"]["checkpoints"].items():
        if item.get("file") != f"{bench}/{arm}/stage-{stage}.pt" or item.get("bytes", 0) <= 0:
            raise ValueError("Wrong stage checkpoint location or size.")
    check_blocks(bench, arm, data["run"]["artifacts"]["files"], storage, data.get("generation"))
    check_differences(data["samples"], data.get("first_differences"))


if __name__ == "__main__":
    print(export())
