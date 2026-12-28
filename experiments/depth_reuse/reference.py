"""Import externally trained Ouro factors into the depth-reuse evaluator."""
import argparse
from functools import partial
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from experiments.long_training_retention.catalog import digest, prefix, read_csv, require, sha
from experiments.loop_correction import deploy as legacy
from experiments.loop_correction.prefix import SOURCE, root
from . import evaluate


ARMS = ("fisher", "mixed", "historical", "fisher-packed", "mixed-packed")
TARGETS = [f"core.{i}.{p}_proj" for i in range(24) for p in ("q", "v")]
PACKED_TABLES = {
    "training": "992fe6ee6dca2f5a7251c82f25f51f02e1c8e7d759f9722091c870516f6e32b5",
    "scores": "8324a11593e8d7ab0d4e5339191ef6aac11ba4e97e754bfef6fbf9824784b4ce",
    "calibration": "b2d1491fd3a6c10bc209a89f25b607b3782ea37a9ab61631caf0ba065bbb1f02",
}


def convert(state, arm):
    """Preserve the archived FP32 product order before the single base-weight addition."""
    require(arm in ("fisher", "mixed", "historical") and state, "Unknown or empty reference")
    result = {}
    for name, record in state.items():
        if arm == "historical":
            require(record["subspace"] is None, "Unexpected InfLoRA training state")
            updates = list(record["updates"])
        else:
            updates = [(pair["a"], pair["b"]) for pair in record["all"]["branches"]]
            require(updates, "Missing LoRA branch")
        for a, b in updates:
            require(a.ndim == b.ndim == 2 and 0 < a.shape[0] == b.shape[1] <= 8
                    and a.dtype == b.dtype == torch.float32 and a.device.type == b.device.type == "cpu"
                    and torch.isfinite(a).all() and torch.isfinite(b).all(), "Invalid archived Q/V factors")
        if arm != "historical":
            updates = [(torch.cat([a for a, _ in updates]), torch.cat([b for _, b in updates], 1))]
        result[name] = dict(subspace=None, updates=updates)
    return result


def native(tag, method, budget, cuts):
    """Recheck the checkpoint file and each task fingerprint against the frozen records."""
    from experiments.inflora_scaling.protocol import REPO

    legacy.reference.cache_clear()
    _, _, proof = legacy.reference(method, tag, budget)
    if method == "mixed":
        path, key = legacy.mixed_checkpoint(REPO, tag, budget)
        table = REPO / "experiments/inflora_scaling/controls" / f"{tag}.csv"
        rows = [r for r in read_csv(table) if int(r["budget"]) == budget]
        end, = cuts.values()
        require(key == proof["model"] and all(r["tag"] == tag and int(r["step"]) == end["g"]
                and int(r["tokens"]) == end["tokens"] for r in rows), "Mixed endpoint mismatch")
        proof = dict(tag=tag, method=method, budget=budget, model=key, path=path,
                     steps=[end["g"]], hashes=[key], controls_sha256=sha(table))
    return proof, partial(legacy.checkpoint, method, tag, budget)


def packed(tag, method, budget, cuts):
    """The packed report commits to the full ordered branch list and all calibration steps."""
    from experiments.inflora_scaling.protocol import REPO
    from experiments.peft_replication.engine import hashes

    directory = REPO / "experiments/peft_replication/report/ouro-trace-packed"
    variant = "mixed" if method == "mixed" else "cl256"
    tables = {}
    for name, check in PACKED_TABLES.items():
        table = directory / f"{name}.csv"
        require(sha(table) == check, "Changed packed report")
        tables[name] = [r for r in read_csv(table) if r["arm"] == variant
                        and int(r.get("examples", budget)) == budget]
    train, = tables["training"]
    key = train["model_sha256"]
    end = cuts[8]
    require(int(train["updates"]) == end["g"] and int(train["target_tokens"]) == end["tokens"]
            and len(tables["scores"]) == 8 and all(r["model"] == key and r["training_path"] == "packed"
            and r["tag"] == tag for r in tables["scores"]), "Wrong packed run")
    if method == "fisher":
        require([(int(r["stage"]), int(r["update"])) for r in tables["calibration"]]
                == [(k, row["g"]) for k, row in cuts.items()], "Wrong packed calibration steps")
    path = f"replication-20261217/training/{tag}/{variant}/models/{budget}.pt"
    model = root() / "controls" / path
    require(sha(model) == key, "Wrong packed checkpoint")
    state = torch.load(model, weights_only=True, map_location="cpu")
    branches = hashes(state)
    require(len(branches) == len(cuts) and digest(branches) == train["branches_sha256"],
            "Changed packed branch sequence")
    proof = dict(tag=tag, method=method, budget=budget, path=path, model=key, tables=PACKED_TABLES,
                 branches_sha256=train["branches_sha256"], steps=[row["g"] for row in cuts.values()],
                 hashes=[key] if method == "mixed" else [digest(branches[:k]) for k in cuts])

    def checkpoint(k):
        if method == "mixed":
            return state, key
        part = prefix(state, k)
        return part, digest(hashes(part))

    return proof, checkpoint


def write(path, obj):
    path.write_text(json.dumps(obj, allow_nan=False, indent=2, sort_keys=True) + "\n")


def stage_archive(folder, expected, cuts, cfg, checkpoint):
    """Build a complete read-only evaluation stream without a local optimizer or training journal."""
    signature = digest(cfg)
    proof = cfg["archive"]
    arm = expected["arm"]
    write(folder / "manifest.json", cfg)
    for (k, cut), key in zip(cuts.items(), proof["hashes"], strict=True):
        state, fingerprint = checkpoint(k)
        require(fingerprint == key, "Wrong archived stage fingerprint")
        legacy.manifest(state, proof["method"], TARGETS, 4)
        model = folder / f"stage-{k}.pt"
        torch.save(convert(state, arm), model)
        prior = 0 if k == 1 or cfg["clock"] == "continuous" else cuts[k - 1]["g"]
        archive = dict(method=proof["method"], path=proof["path"], model=proof["model"], fingerprint=key)
        info = dict(cut, signature=signature, stage=k, weights=sha(model), archive=archive,
                    training=cfg["training"], source=cfg["source"], optimizer_step_source="archive_schedule",
                    optimizer_step=cut["g"] - prior)
        write(model.with_suffix(".json"), info)
    write(folder / "tip.json", dict(signature=signature, g=cuts[max(cuts)]["g"], training=cfg["training"]))
    for k in cuts:
        evaluate.stage(folder, expected, cuts, k)


def run(tag, arm, budget=256000):
    require(arm in ARMS, "Unknown archive arm")
    target = Path(os.environ["DEPTH_REUSE_ROOT"]).resolve()
    is_packed = arm.endswith("-packed")
    require(is_packed == ("packed" in target.name), "Use separate native and packed output roots")
    if "LOOP_CORRECTION_ROOT" in os.environ:
        require(not target.is_relative_to(root().resolve()), "Cannot publish into the original archive")
    if is_packed:
        require(tag == "ouro-trace" and budget == 256000, "Only packed TRACE 256k is archived")
        arm = arm.removesuffix("-packed")
    method = "inflora" if arm == "historical" else arm
    expected, cuts = evaluate.course(tag, arm, budget)
    folder = target / tag / str(budget) / arm
    require(folder.resolve() == folder and (not folder.exists() or (folder / "manifest.json").is_file()),
            "Refusing to change an existing run")
    loader = packed if is_packed else native
    proof, checkpoint = loader(tag, method, budget, cuts)
    require((proof["tag"], proof["method"], proof["budget"]) == (tag, method, budget)
            and proof["steps"] == [row["g"] for row in cuts.values()]
            and len(proof["hashes"]) == len(cuts), "Unexpected archive or task boundaries")
    compute = "packed" if is_packed else "native"
    cfg = dict(expected, archive=proof, training="external_archive", protocol=SOURCE,
               source=compute, compute=compute, clock="continuous" if arm == "mixed" else "stage")
    folder.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=folder.parent, prefix=f".{arm}-") as tmp:
        staged = Path(tmp)
        stage_archive(staged, expected, cuts, cfg, checkpoint)
        if folder.exists():
            require(all((folder / p.name).is_file() and not (folder / p.name).is_symlink()
                        and sha(folder / p.name) == sha(p) for p in staged.iterdir()),
                    "Refusing to replace a different run")
        else:
            staged.rename(folder)
    print(json.dumps(dict(tag=tag, budget=budget, arm=arm, source=cfg["source"], training=cfg["training"],
                          stages=list(cuts), model=proof["model"], signature=digest(cfg))), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("tag", choices=list(evaluate.REFERENCES))
    cli.add_argument("arm", choices=ARMS)
    cli.add_argument("--budget", type=int, choices=(256000, 128000), default=256000)
    run(**vars(cli.parse_args()))
