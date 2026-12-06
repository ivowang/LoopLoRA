"""Two-task TRACE mechanism studies using archived recipes and checkpoints."""

import argparse
from contextlib import contextmanager
from dataclasses import replace
import fcntl
from hashlib import sha256
import json
from pathlib import Path

import torch
from torch.nn import functional as F

from looplora.backends import MODEL_REVISIONS, load_backend
from looplora.inflora_memory import select_matched_memories, shared_readout_covariances
from looplora.run import (
    Config, configuration_recipe, configuration_settings, dataset_hash, encode_split, evaluate, evaluation_records, normalized_prompt,
    read_frozen_reference, run, signature_for_evaluation, source_hash, verify_split_hash, write_json, write_weights,
)
from looplora.training import AdapterBank, METHODS, encode_pair, microbatches, pack_examples


EXPERIMENTS = Path(__file__).resolve().parents[1] / "experiments"
ROUTES = {"hard": 1., "soft": .5, "shared": 0.}
MEMORIES = ("activation", "diag", "tied")


def _read(path):
    return json.loads(path.read_bytes())


def _settings(config):
    return json.loads(json.dumps(configuration_settings(config)))


def token_readout(teacher, student, labels):
    old = F.log_softmax(teacher.float(), dim=-1)
    new = F.log_softmax(student.float(), dim=-1)
    nll = -new.gather(-1, labels[:, None]).squeeze(-1)
    kl = F.kl_div(new, old, reduction="none", log_target=True).sum(dim=-1).clamp_min(0)
    return nll, kl


def _bank(config, checkpoint=None, *, calibrate=False):
    backend = load_backend(config.model, config.device, getattr(torch, config.dtype),
                           cache_dir=config.cache_dir, checkpointing=calibrate and config.activation_checkpointing,
                           toy_checkpoint=config.toy_checkpoint)
    bank = AdapterBank(backend, METHODS[config.method], config.train_depth, config.half_life,
                       config.continuation, config.survival)
    if checkpoint is not None:
        bank.restore(checkpoint["bank"])
    backend.model.eval()
    return bank


def _folded(config, directory):
    frozen = replace(config, method="frozen", run_dir=str(directory), frozen_reference=None)
    run(frozen)
    return str(directory / "results.json")


def _archive(config):
    root = EXPERIMENTS / f"trace-{config.order}-seed11"
    index = _read(root / "artifacts.json")
    reference_config = Config(**_read(root / "configs/inflora.json"))
    checkpoint = Path(reference_config.run_dir) / "stage-1.pt"
    sha = dataset_hash(checkpoint)
    if sha != index["methods"]["inflora"]["stages"]["1"]["sha256"]:
        raise ValueError("Archived InfLoRA checkpoint hash differs from the published index.")
    if index["data_manifest_sha256"] != dataset_hash(Path(config.manifest)):
        raise ValueError("The study must use the indexed TRACE split.")
    state = torch.load(checkpoint, map_location="cpu", weights_only=True, mmap=True)
    if state["done"] != 1 or state["config"] != _settings(reference_config):
        raise ValueError("Expected the completed archived first task of static InfLoRA.")
    return state, sha


def _prepare_memory(config, directory, tasks, archive, archive_sha):
    marker = directory / "memory.json"
    signature = signature_for_evaluation(config, dataset_hash(Path(config.manifest)))
    provenance = {"source": source_hash(), "parent_sha256": archive_sha, "evaluation": signature,
                  "order": tasks, "settings": _settings(config)}
    if marker.is_file():
        if _read(marker)["provenance"] != provenance:
            raise ValueError("Prepared memory belongs to a different study recipe.")
        if any(not (directory / arm / "checkpoint.pt").is_file() for arm in MEMORIES):
            raise FileNotFoundError("A prepared memory arm is missing its checkpoint.")
        return
    if any((directory / arm / "started.json").exists() for arm in MEMORIES):
        raise ValueError("Refusing to replace the checkpoint of a started memory arm.")

    bank = _bank(config, archive, calibrate=True)
    path = Path(config.manifest)
    verify_split_hash(path, _read(path), tasks[0], "calibration")
    examples = encode_split(bank.backend, path, tasks[0], "calibration", config.calibration_cap, config.max_length)
    collect = {"device": config.device, "micro_batch": config.calibration_batch}
    activation, _ = bank.collect_inflora(examples, depth=config.train_depth, **collect)
    grams, targets = shared_readout_covariances(bank, examples, width=config.probe_width,
                                               seed=config.seed * 1009 + 8, **collect)
    fork_banks, audit = {arm: {} for arm in MEMORIES}, {}
    for name, archived in archive["bank"].items():
        metric = activation.pop(name)
        diag, tied = grams.pop(name)
        memories, audit[name] = select_matched_memories(bank.layers[name].subspace, metric, diag, tied,
                                                        reserve=config.rank)
        for arm, memory in memories.items():
            fork_banks[arm][name] = archived | {"subspace": memory.export()}

    scores = {"0": read_frozen_reference(config.frozen_reference, signature),
              "1": evaluate(bank, config, path, {d: tasks for d in config.depths})}
    for arm, state in fork_banks.items():
        arm_dir = directory / arm
        arm_dir.mkdir(parents=True, exist_ok=True)
        settings = _settings(replace(config, run_dir=str(arm_dir)))
        write_weights(arm_dir / "checkpoint.pt", dict(config=settings, evaluation=signature,
                                                     done=1, bank=state, scores=scores, steps=archive["steps"]))
    write_json(marker, {"provenance": provenance, "targets": targets, "projections": audit})


def _readouts(backend, batch, depths):
    targets = batch.labels[:, 1:]
    valid = targets != -100
    states = backend.hidden_at_depths(batch.ids, batch.attention, depths)
    return {d: backend.project(h[:, :-1][valid]) for d, h in zip(depths, states, strict=True)}, targets[valid]


def _dev_items(config, backend, task):
    rows = evaluation_records(config, Path(config.manifest), task, 2)
    items = []
    for row in rows:
        item = encode_pair(backend.tokenizer, row, config.max_length)
        if item is not None:
            group = sha256(normalized_prompt(row).encode()).hexdigest()
            items.append((row["id"], group, item))
    if len(items) != len(rows):
        raise ValueError("Teacher-forced comparison requires all selected evaluation rows to encode.")
    return items


@torch.inference_mode()
def _paired_readouts(config, first, second, tasks):
    teacher = _bank(config, first)
    student = _bank(config, second)
    teacher.set_folded(True)
    student.set_folded(True)
    out = {}
    for task in tasks:
        items = _dev_items(config, teacher.backend, task)
        result = []
        index = 0
        examples = [item for _, _, item in items]
        for subset in microbatches(examples, config.calibration_batch, config.microbatch_tokens):
            batch = pack_examples(subset, teacher.backend.tokenizer.pad_token_id, config.device)
            old, gold = _readouts(teacher.backend, batch, config.depths)
            new, _ = _readouts(student.backend, batch, config.depths)
            counts = [len(x.target_ids) for x in subset]
            per_depth = {}
            for depth in config.depths:
                previous = F.cross_entropy(old[depth].float(), gold, reduction="none")
                nll, kl = token_readout(old[depth], new[depth], gold)
                per_depth[str(depth)] = [[x.sum().item() for x in vector.split(counts)]
                                         for vector in (previous, nll, kl)]
            for j, count in enumerate(counts):
                row_id, group, _ = items[index + j]
                result.append({"id": row_id, "group": group, "tokens": count,
                               "by_depth": {d: [v[j] for v in values] for d, values in per_depth.items()}})
            index += len(subset)
        out[task] = result
    return out


def _factor_norm(factors):
    a, b = (x.double() for x in factors)
    return ((a @ a.T) * (b.T @ b)).sum().clamp_min(0).sqrt()


@contextmanager
def diagnostic_route(bank, gamma, *, match_soft_norms=False):
    """Fold one stage's unchanged spectrum with an alternative route."""
    bank.set_folded(False)
    try:
        for part in bank.parts():
            branch, = part.branches
            if not branch.spectral or part.active is not None:
                raise ValueError("Routing diagnosis requires one committed spectral branch.")
            original = branch.gamma
            try:
                branch.gamma = gamma
                steps = range(1, part.train_depth + 1)
                factors = [part._factors(branch, step) for step in steps]
                if match_soft_norms:
                    branch.gamma = .5
                    targets = [_factor_norm(part._factors(branch, step)) for step in steps]
                    matched = []
                    for (a, b), target in zip(factors, targets, strict=True):
                        norm = _factor_norm((a, b))
                        if not norm and target:
                            raise ValueError("Cannot norm-match a zero-energy phase.")
                        scale = target / norm if norm else 1.
                        matched.append((a, b * scale))
                    factors = matched
                part._folded = tuple(factors)
            finally:
                branch.gamma = original
        yield
    finally:
        bank.set_folded(False)


@torch.inference_mode()
def _reroutes(config, first, task):
    bank = _bank(config, first)
    examples = [x for _, _, x in _dev_items(config, bank.backend, task)]
    result = {}
    for route, gamma, match in (("native_hard", 1., False), ("norm_matched_hard", 1., True), ("soft", .5, False)):
        sums = {d: 0. for d in config.depths}
        count = 0
        with diagnostic_route(bank, gamma, match_soft_norms=match):
            for subset in microbatches(examples, config.calibration_batch, config.microbatch_tokens):
                batch = pack_examples(subset, bank.backend.tokenizer.pad_token_id, config.device)
                logits, gold = _readouts(bank.backend, batch, config.depths)
                for d, tensor in logits.items():
                    sums[d] += F.cross_entropy(tensor.float(), gold, reduction="sum").item()
                count += len(gold)
        result[route] = {str(d): value / count for d, value in sums.items()}
    return result


def study(study_name, order, output, *, device="cuda"):
    directory = output / study_name / order
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / "study.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        _run_group(study_name, order, directory, device=device)


def _run_group(study_name, order, directory, *, device):
    ordered = EXPERIMENTS / f"trace-{order}-seed11"
    template = (EXPERIMENTS / "trace-spectral-inflora-seed11" / "configs" / f"{order}.json"
                if study_name == "routing" else ordered / "configs/inflora.json")
    base = replace(Config(**_read(template)), run_dir=str(directory), stage_limit=2, eval_split="dev", eval_cap=256,
                   primary_depths=(2, 4), panel_cap=0, exclude_test_prompt_duplicates=True, device=device,
                   deferred_evaluation=False, keep_stages=True, frozen_reference=None)
    if study_name == "memory":
        base = replace(base, probe_width=32)
    path = Path(base.manifest)
    plan_file = directory / "plan.json"
    plan = {"source": source_hash(), "study": study_name, "recipe": _settings(base),
            "model_revision": list(MODEL_REVISIONS[base.model]), "manifest_sha256": dataset_hash(path)}
    if plan_file.is_file() and _read(plan_file) != plan:
        raise ValueError("The previous run used a different source revision or recipe.")
    write_json(plan_file, plan)
    manifest = _read(path)
    tasks = manifest["orders"][order][:2]
    for task in tasks:
        for split in ("train", "calibration", "dev", "test"):
            verify_split_hash(path, manifest, task, split)
    base = replace(base, frozen_reference=_folded(base, directory / "frozen"))
    if study_name == "memory":
        archive, sha = _archive(base)
        _prepare_memory(base, directory, tasks, archive, sha)

    arms = ROUTES if study_name == "routing" else dict.fromkeys(MEMORIES, 1.)
    for arm, gamma in arms.items():
        arm_dir = directory / arm
        arm_dir.mkdir(parents=True, exist_ok=True)
        config = replace(base, run_dir=str(arm_dir), spectral_gamma=gamma)
        write_json(arm_dir / "config.json", configuration_recipe(config))
        result = run(config)
        if result["meta"]["source_sha256"] != plan["source"] or "initial_source_sha256" in result["meta"]:
            raise ValueError("An arm uses a different or mixed source revision.")
        stage_files = [arm_dir / f"stage-{s}.pt" for s in (1, 2)]
        first, second = [torch.load(p, map_location="cpu", weights_only=True, mmap=True) for p in stage_files]
        lineage = {"source": plan["source"], "stage_sha256": [dataset_hash(p) for p in stage_files]}
        readout_path = arm_dir / "readouts.json"
        if readout_path.is_file():
            if _read(readout_path)["lineage"] != lineage:
                raise ValueError("Readout metrics refer to different checkpoints.")
        else:
            write_json(readout_path, {"lineage": lineage, "fields": ["teacher_nll", "student_nll", "forward_kl"],
                                      "tasks": _paired_readouts(config, first, second, tasks)})
        if study_name == "routing" and arm == "hard":
            reroute_path = directory / "reroutes.json"
            if reroute_path.is_file():
                if _read(reroute_path)["lineage"] != lineage:
                    raise ValueError("Reroute metrics refer to different checkpoints.")
            else:
                write_json(reroute_path, {"lineage": lineage, "nll": _reroutes(config, first, tasks[0])})
        print(order, study_name, arm, result["summary"], flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", choices=("routing", "memory"), required=True)
    parser.add_argument("--order", choices=("order1", "order2"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    study(args.study, args.order, args.output)


if __name__ == "__main__":
    main()
