"""Sequential, fixed-depth training. The pilot sees train and development data only."""

import argparse
from pathlib import Path
import random
import statistics
import time
from types import SimpleNamespace

import torch

from looplora.run import generate_batched, measured_score
from looplora.training import batch_groups
from .common import (BATCH, CONTEXT, DEPTHS, RATES, SEED, TASKS, base_budget, digest, environment,
                     lock, log, pilot_dir, read, rows, run_dir, sha, stage_file, stage_hash,
                     stage_seed, verify_data, verify_model, weights, write, prefix_length,
                     training_identity)
from .model import FullSFT, encoded, save_state, teacher


def train_one(sft, root, seed, stage, rate, pilot):
    task = TASKS[stage-1]
    count, epochs = (512, 2) if pilot else (1600, 3)
    records = rows(root, task, "train")[:count]
    examples = encoded(sft.backend.tokenizer, records)
    numbers = {id(ex): idx for idx, ex in enumerate(examples)}
    if len(numbers) != count:
        raise ValueError(f"Expected exactly {count} examples")
    stage_rng = stage_seed(seed, stage)
    rng = random.Random(stage_rng)
    torch.manual_seed(stage_rng)
    torch.cuda.reset_peak_memory_stats()
    start = time.monotonic()
    sft.begin(rate)
    updates, schedule, epoch_stats = [], [], []
    for epoch in range(epochs):
        first = len(updates)
        for group in batch_groups(examples, BATCH, rng):
            if len(group) != BATCH:
                raise ValueError("Incomplete optimizer batch")
            schedule.append([numbers[id(e)] for e in group])
            tokens = sum(len(ex.target_ids) for ex in group)
            padded = max(len(ex.ids) for ex in group) * len(group)
            loss, norm, audit = sft.step(group, audit=not updates)
            item = dict(step=len(updates)+1, epoch=epoch+1, tokens=tokens,
                        padded=padded, loss=loss, grad_norm=norm, **audit)
            updates.append(item)
            if item["step"] == 1 or item["step"] % 20 == 0:
                log("train", depth=sft.depth, stage=stage, task=task, lr=rate, **item,
                    seconds=round(time.monotonic()-start, 3))
        if sorted(i for group in schedule[first:] for i in group) != list(range(count)):
            raise ValueError("Epoch did not consume each example exactly once")
        batch = updates[first:]
        tokens = sum(x["tokens"] for x in batch)
        epoch_stats.append(dict(epoch=epoch+1, tokens=tokens,
                                loss=sum(x["tokens"]*x["loss"] for x in batch)/tokens))
    weight_norm = sft.check()
    sft.end()
    result = dict(seed=seed, stage=stage, task=task, depth=sft.depth, lr=rate, pilot=pilot,
                  shuffle_seed=stage_rng, train_examples=count, example_exposures=count*epochs,
                  tokens=sum(x["tokens"] for x in updates), padded_tokens=sum(x["padded"] for x in updates),
                  updates=len(updates), epochs=epoch_stats, step_records=updates, weight_norm=weight_norm,
                  peak_bytes=torch.cuda.max_memory_allocated(), seconds=time.monotonic()-start,
                  clipped_steps=sum(x["grad_norm"] > 1 for x in updates),
                  train_ids_sha256=digest([item["id"] for item in records]), schedule_sha256=digest(schedule))
    if not pilot:
        check_budget(result)
    return result


def check_budget(result):
    reference = base_budget(result["stage"])
    fields = ["task", "updates", "tokens", "example_exposures", "train_examples"]
    if result["seed"] == SEED:
        fields.append("padded_tokens")
    if any(result[key] != reference[key] for key in fields):
        raise ValueError(f"Training budget differs from archive in {result['task']}")


def immediate(sft, root, task, folder):
    records = rows(root, task, "dev")
    backend = sft.backend
    likelihood = teacher(backend, encoded(backend.tokenizer, records), sft.depth)
    config = SimpleNamespace(max_new_tokens=0, max_length=CONTEXT, eval_cache_gib=12.,
                             eval_batch=64, device="cuda")
    predictions = generate_batched(backend, records, config, sft.depth, task)
    score = measured_score(task, records, predictions)
    details = [{"id": item["id"], "prediction": pred, "nll_sum": loss, "tokens": n}
               for item, pred, (loss, n) in zip(records, predictions, likelihood, strict=True)]
    path = folder / f"dev-{task}.json"
    write(path, details)
    nll = sum(x[0] for x in likelihood)/sum(x[1] for x in likelihood)
    torch.cuda.empty_cache()
    return dict(**score, nll=nll, predictions_sha256=sha(path))


def pilot_run(root, depth, rate):
    folder = pilot_dir(root, depth, rate)
    with lock(folder / ".train.lock"):
        if (folder / "pilot.json").exists():
            raise FileExistsError(f"Pilot already complete in {folder}")
        sft = FullSFT(depth)
        summary = dict(depth=depth, lr=rate, seed=SEED, env=environment(), stages=[], stable=True)
        for stage in range(1, 4):
            try:
                result = train_one(sft, root, SEED, stage, rate, pilot=True)
                result["dev"] = immediate(sft, root, TASKS[stage-1], folder)
            except (FloatingPointError, RuntimeError) as exc:
                if "nonfinite" not in str(exc).lower() and "non-finite" not in str(exc).lower():
                    raise
                summary.update(stable=False, failure=str(exc), failure_stage=stage)
                break
            log("immediate_dev", stage=stage, depth=depth, lr=rate, **result["dev"])
            write(stage_file(folder, stage), result)
            summary["stages"].append({key: val for key, val in result.items() if key != "step_records"})
        write(folder / "pilot.json", summary)
        log("pilot_done", depth=depth, lr=rate, stable=summary["stable"])


def selection(root):
    candidates = []
    schedules = {}
    identity = None
    for lr in RATES:
        entries, stable = [], True
        for d in DEPTHS:
            folder = pilot_dir(root, d, lr)
            summary = read(folder / "pilot.json")
            if (summary["depth"], summary["lr"], summary["seed"]) != (d, lr, SEED):
                raise ValueError("Wrong candidate")
            current = training_identity(summary["env"])
            if identity is None:
                identity = current
            if current != identity:
                raise ValueError("The nine development runs must share a training implementation")
            if not summary["stable"]:
                stable = False
                continue
            if len(summary["stages"]) != 3:
                raise ValueError("Incomplete pilot")
            for stage, point in enumerate(summary["stages"], 1):
                task = TASKS[stage-1]
                spec = (point["stage"], point["task"], point["lr"], point["depth"], point["pilot"],
                        point["train_examples"], point["updates"], point["dev"]["count"])
                if spec != (stage, task, lr, d, True, 512, 64, 256):
                    raise ValueError("Development protocol differs")
                record = read(stage_file(folder, stage))
                steps = record.pop("step_records")
                if record != point or len(steps) != 64 or sum(x["tokens"] for x in steps) != point["tokens"]:
                    raise ValueError("Pilot training trace is incomplete")
                schedule = (point["train_ids_sha256"], point["schedule_sha256"], point["tokens"])
                if schedules.setdefault(stage, schedule) != schedule:
                    raise ValueError("Pilot batches differ")
                path = folder / f"dev-{task}.json"
                pred, dev = read(path), rows(root, task, "dev")
                if (sha(path) != point["dev"]["predictions_sha256"]
                        or [x["id"] for x in pred] != [x["id"] for x in dev]):
                    raise ValueError("Pilot sample IDs or predictions changed")
                rescore = measured_score(task, dev, [x["prediction"] for x in pred])
                nll = sum(x["nll_sum"] for x in pred)/sum(x["tokens"] for x in pred)
                if point["dev"] != dict(**rescore, nll=nll, predictions_sha256=sha(path)):
                    raise ValueError("Inconsistent pilot score")
                entries.append(dict(depth=d, task=task, **point["dev"]))
        row = dict(lr=lr, stable=stable, cells=entries)
        if stable:
            row.update(correct=sum(v["correct"] for v in entries), count=9*256,
                       nll=statistics.mean(v["nll"] for v in entries))
        candidates.append(row)
    eligible = [c for c in candidates if c["stable"]]
    if not eligible:
        raise ValueError("No finite learning rate")
    best = min(eligible, key=lambda c: (-c["correct"], c["nll"], c["lr"]))
    return dict(lr=best["lr"], candidates=candidates, seed=SEED, identity=identity)


def lock_selection(root):
    with lock(root / ".select.lock"):
        for d in DEPTHS:
            check = read(root / "preflight" / f"d{d}.json")
            if (check["depth"] != d or not check["restore_identical"] or check["api_max_abs_error"]):
                raise ValueError("Missing genuine depth/restore validation")
        choice = selection(root)
        path = root / "selection.json"
        if path.exists() and choice != read(path):
            raise ValueError("Selection lock already exists and differs")
        if not path.exists():
            write(path, choice)
        log("learning_rate_locked", lr=choice["lr"], sha256=sha(path))


def formal_run(root, depth, seed, resume_dir):
    choice = root / "selection.json"
    rate = read(choice)["lr"]
    if read(choice) != selection(root):
        raise ValueError("Recomputed development choice differs from lock")
    folder = run_dir(root, seed, depth)
    resume = resume_dir / f"seed{seed}" / f"d{depth}"
    with lock(folder / ".train.lock"):
        info = environment()
        config = dict(seed=seed, depth=depth, lr=rate, selection_sha256=sha(choice),
                      batch=BATCH, epochs=3, optimizer="AdamW", betas=[.9, .999], eps=1e-8,
                      weight_decay=0., clip=1., max_length=CONTEXT, auxiliary_weight=0.,
                      reset_optimizer=True, full_sft=True, master="float32", compute="bfloat16",
                      saved="bfloat16", tasks=list(TASKS), environment=info)
        config_path = folder / "config.json"
        if config_path.exists():
            prior = read(config_path)
            if any(prior[k] != v for k, v in config.items() if k != "environment"):
                raise ValueError("Run configuration changed")
            if training_identity(prior["environment"]) != training_identity(info):
                raise ValueError("Resume environment or core training implementation changed")
        else:
            write(config_path, config)
        done = prefix_length(folder)
        for stage in range(1, done+1):
            previous = read(stage_file(folder, stage))
            if (previous["parent_sha256"] != stage_hash(folder, stage-1)
                    or previous["config_sha256"] != sha(config_path)
                    or previous["sha256"] != sha(weights(root, seed, depth, stage))):
                raise ValueError("Broken checkpoint chain")
            if (previous["stage"], previous["seed"], previous["lr"], previous["depth"]) != (stage, seed, rate, depth):
                raise ValueError("Stage identity mismatch")
            check_budget(previous)
        if done == 10:
            log("already_complete", depth=depth, seed=seed)
            return
        sft = FullSFT(depth)
        if done:
            prior_path = resume / f"master-{done}.safetensors"
            if sha(prior_path) != read(stage_file(folder, done))["master_sha256"]:
                raise ValueError("Missing exact resume state")
            sft.restore(prior_path)
        for stage in range(done+1, 11):
            result = train_one(sft, root, seed, stage, rate, pilot=False)
            master_file = resume / f"master-{stage}.safetensors"
            result.update(config_sha256=sha(config_path), parent_sha256=stage_hash(folder, stage-1),
                          master_sha256=save_state(sft.master, master_file),
                          sha256=save_state(sft.model.state_dict(), weights(root, seed, depth, stage)))
            write(stage_file(folder, stage), result)
            (resume / f"master-{stage-1}.safetensors").unlink(missing_ok=True)
            log("train_committed", stage=stage, task=result["task"], seed=seed, depth=depth,
                sha256=result["sha256"], seconds=result["seconds"])


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    commands = cli.add_subparsers(dest="action", required=True)
    pilot = commands.add_parser("pilot")
    pilot.add_argument("depth", type=int, choices=DEPTHS)
    pilot.add_argument("lr", type=float, choices=RATES)
    commands.add_parser("select")
    formal = commands.add_parser("formal")
    formal.add_argument("depth", type=int, choices=DEPTHS)
    formal.add_argument("--seed", type=int, default=SEED)
    formal.add_argument("--resume-dir", type=Path, required=True)
    args = cli.parse_args()
    verify_data(args.root)
    if args.action == "select":
        lock_selection(args.root)
    else:
        verify_model()
        if args.action == "pilot":
            pilot_run(args.root, args.depth, args.lr)
        else:
            formal_run(args.root, args.depth, args.seed, args.resume_dir)


if __name__ == "__main__":
    main()
