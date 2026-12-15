"""CPU-only audit of actual training traces and per-prompt greedy predictions."""

from dataclasses import dataclass
from functools import cache
import gzip
import hashlib
import json
import math

from looplora.crg_scoring import score_crg_example
from .common import (ACTIVE, ARCHIVE, DEPTHS, GATES, HERE, MANIFEST_SHA, RATES, SEED, SNAPSHOT_SHA,
                     STAGES, TASKS, WEIGHT_SHA, base_budget, digest, prefix_length, read, rows,
                     run_dir, sha, stage_file, stage_seed, training_identity, verify_data, weights)

# Independent copy for CPU-only verification. The tests compare this to the live caps.
CAPS = dict(zip(TASKS, (24, 12, 160, 96, 160, 12, 192, 192, 96, 128), strict=True))


@dataclass(frozen=True)
class Cell:
    stats: dict
    correct: frozenset[int]
    valid: frozenset[int]
    capped: frozenset[int]


def require(condition, message):
    if not condition:
        raise ValueError(message)


@cache
def manifest():
    require(sha(ARCHIVE) == MANIFEST_SHA, "Reference data manifest differs")
    return read(ARCHIVE)["tasks"]


@cache
def input_evidence():
    return read(HERE/"preflight"/"inputs.json")["tasks"]


def split(task, name):
    return manifest()[task]["splits"][name]


def check_selection(path):
    lock = read(path)
    singles = []
    for candidate in lock["candidates"]:
        if candidate["stable"]:
            cells = candidate["cells"]
            require([(x["depth"], x["task"]) for x in cells] ==
                    [(d, task) for d in DEPTHS for task in TASKS[:3]], "Pilot grid mismatch")
            require(all(x["ids_sha256"] == split(x["task"], "dev")["ids_sha256"]
                        and x["count"] == 256 for x in cells), "Pilot sample mismatch")
            require(sum(x["correct"] for x in cells) == candidate["correct"] and
                    candidate["count"] == 2304 and math.isclose(
                        sum(x["nll"] for x in cells)/9, candidate["nll"], abs_tol=1e-12),
                    "Incorrect development selection statistics")
            singles.append((-candidate["correct"], candidate["nll"], candidate["lr"]))
    require(tuple(r["lr"] for r in lock["candidates"]) == RATES and lock["seed"] == SEED,
            "Pilot learning rates or seed differ")
    require(singles and min(singles)[2] == lock["lr"], "Incorrect locked LR")
    return lock["lr"]


def source_matches(name, expected):
    """Replay ce39747 too. Its model loader differs by exactly the one-loop admission guard."""
    if sha(HERE/name) == expected:
        return True
    if name != "model.py" or expected != "40d55602b727bb394070704a59aeec15231cc098caf498faf77d92ba3e01b996":
        return False
    raw = (HERE/name).read_bytes()
    added = b"if depth not in (1, *DEPTHS) or"
    prior = raw.replace(added, b"if depth not in DEPTHS or")
    return raw.count(added) == 1 and hashlib.sha256(prior).hexdigest() == expected


def audit_source(env, names):
    expected = dict(archive=MANIFEST_SHA, weights=WEIGHT_SHA, model_code=SNAPSHOT_SHA)
    require(env["inputs"] == expected, "Wrong base model or data")
    require(all(source_matches(n, env["code"][n]) for n in names), "Study code changed")
    shared = ("backends.py", "training.py", "run.py", "crg_scoring.py", "fast_cache.py")
    require(all(sha(HERE.parents[1]/"looplora"/n) == env["shared"][n] for n in shared),
            "Repository training, generation or scoring code changed")


def audit_training(root, seed, d, schedules, with_weights):
    folder = run_dir(root, seed, d)
    config = read(folder/"config.json")
    choice = root/"selection.json"
    lr = check_selection(choice)
    expected = dict(depth=d, seed=seed, tasks=list(TASKS), lr=lr, selection_sha256=sha(choice),
                    batch=16, epochs=3, optimizer="AdamW", betas=[.9, .999], eps=1e-8,
                    weight_decay=0., clip=1., max_length=2048, auxiliary_weight=0.,
                    reset_optimizer=True, full_sft=True, master="float32", compute="bfloat16",
                    saved="bfloat16")
    env = config.pop("environment")
    require(config == expected, f"Unexpected training recipe at d={d}")
    audit_source(env, ("common.py", "model.py", "train.py"))
    require(prefix_length(folder) == 10, f"Incomplete checkpoint series at d={d}")
    hashes = [WEIGHT_SHA]
    training = []
    for i, task in enumerate(TASKS, start=1):
        path = stage_file(folder, i)
        record = read(path)
        budget = base_budget(i)
        fields = ("task", "train_examples", "updates", "tokens", "example_exposures")
        require(all(record[k] == budget[k] for k in fields) and
                (seed != SEED or record["padded_tokens"] == budget["padded_tokens"]),
                f"Unmatched training budget at {path}")
        require((record["depth"], record["stage"], record["seed"], record["task"], record["lr"],
                 record["shuffle_seed"], record["pilot"]) == (d, i, seed, task, lr, stage_seed(seed, i), False),
                f"Training stage does not match run at {path}")
        require(record["parent_sha256"] == hashes[-1] and
                record["config_sha256"] == sha(folder/"config.json") and
                record["train_ids_sha256"] == split(task, "train")["ids_sha256"],
                f"Training continuity or dataset mismatch at {path}")
        steps = record.pop("step_records")
        require(len(steps) == record["updates"] == 300 and
                all(s["step"] == j+1 and s["epoch"] == 1+j//100 and s["tokens"] > 0 and
                    s["tokens"] <= s["padded"] <= 8192 and math.isfinite(s["loss"]) and
                    math.isfinite(s["grad_norm"]) and s["grad_norm"] >= 0 for j, s in enumerate(steps)),
                f"Bad training trace at {path}")
        require(math.isfinite(record["weight_norm"]) and
                sum(x["tokens"] for x in steps) == record["tokens"] and
                sum(x["padded"] for x in steps) == record["padded_tokens"] and
                sum(x["grad_norm"] > 1 for x in steps) == record["clipped_steps"],
                f"Training accounting mismatch at {path}")
        require(len(record["epochs"]) == 3, f"Missing epoch summaries at {path}")
        for j, epoch in enumerate(record["epochs"], start=1):
            batch = steps[(j-1)*100:j*100]
            tokens = sum(x["tokens"] for x in batch)
            loss = math.fsum(x["tokens"]*x["loss"] for x in batch)/tokens
            require(epoch["epoch"] == j and epoch["tokens"] == tokens and
                    math.isclose(epoch["loss"], loss, rel_tol=1e-12, abs_tol=1e-12),
                    f"Epoch summary mismatch at {path}")
        first = steps[0]
        require(first["gradient_parameters"] == ACTIVE and first["gradient_tensors"] == 267 and
                first["inactive"] == list(GATES) and first["global_grad_after_clip"] <= 1.00001,
                f"Insufficient gradient coverage at {path}")
        paired = (record["schedule_sha256"], [(s["tokens"], s["padded"]) for s in steps])
        independent = input_evidence()[task]["train"][str(seed)]
        require(all(record[k] == independent[k] for k in ("tokens", "padded_tokens", "schedule_sha256"))
                and digest(paired[1]) == independent["step_budgets_sha256"],
                f"Independent tokenizer and batching audit failed at {path}")
        require(schedules.setdefault(i, paired) == paired, f"Unpaired schedule at {path}")
        if with_weights:
            require(sha(weights(root, seed, d, i)) == record["sha256"], f"Weights mismatch at {path}")
        hashes.append(record["sha256"])
        training.append(dict(**record, training_sha256=digest(training_identity(env)),
                             selection_sha256=config["selection_sha256"]))
    require(len(set(hashes)) == len(hashes), "Duplicate stage weights")
    require(sum(x["tokens"] for x in training) == 865647, "Incorrect optimization token total")
    return hashes, training, training_identity(env)


def audit_cell(task, path, point, references=None):
    require(sha(path) == point["predictions_sha256"], f"Predictions changed at {path}")
    with gzip.open(path, "rt", encoding="utf-8") as fp:
        details = [json.loads(line) for line in fp]
    test = split(task, "test")
    ids = [x["id"] for x in details]
    require(len(details) == len(set(ids)) == test["count"] == point["count"] == 400 and
            digest(ids) == point["ids_sha256"] == test["ids_sha256"], f"Test sample mismatch at {path}")
    cap = CAPS[task]
    require(cap == point["cap"], f"Generation cap differs at {path}")
    for j, x in enumerate(details):
        require(type(x["format_valid"]) is bool and type(x["correct"]) is bool and
                (not x["correct"] or x["format_valid"]) and isinstance(x["prediction"], str)
                and type(x["tokens"]) is int and x["tokens"] > 0 and
                type(x["generated_tokens"]) is int and 0 < x["generated_tokens"] <= cap and
                (x["finish_reason"] == "stop" or
                 (x["finish_reason"] == "length" and x["generated_tokens"] == cap)) and
                math.isfinite(x["nll_sum"]) and x["nll_sum"] >= 0, f"Invalid example {j} at {path}")
        if references is not None:
            require(x["id"] == references[j]["id"] and
                    (x["format_valid"], x["correct"]) ==
                    score_crg_example(task, x["prediction"], references[j]),
                    f"Re-scoring differs for {x['id']} at {path}")
    correct = frozenset(i for i, x in enumerate(details) if x["correct"])
    valid = frozenset(i for i, x in enumerate(details) if x["format_valid"])
    capped = frozenset(i for i, x in enumerate(details) if x["finish_reason"] == "length")
    tokens = sum(x["tokens"] for x in details)
    independent = input_evidence()[task]
    require(tokens == independent["test_tokens"] and
            digest([x["tokens"] for x in details]) == independent["test_target_sizes_sha256"],
            f"Reference lengths differ from the independently tokenized targets at {path}")
    nll = math.fsum(x["nll_sum"] for x in details) / tokens
    require(len(correct) == point["correct"] and len(valid) == point["format_valid"] and
            len(capped) == point["lengths"] and point["score"] == len(correct)/len(details)
            and point["generated_tokens"] == sum(x["generated_tokens"] for x in details)
            and point["tokens"] == tokens and math.isclose(nll, point["nll"], rel_tol=1e-12, abs_tol=1e-12),
            f"Incorrect aggregate at {path}")
    return Cell(point, correct, valid, capped), tuple(x["tokens"] for x in details)


def audit_seed(root, seed, *, rescore=False, with_weights=False, depths=DEPTHS):
    if rescore:
        verify_data(root)
    if with_weights:
        from .common import verify_model
        verify_model()
    test = {task: rows(root, task, "test") if rescore else None for task in TASKS}
    cube, train, schedules, token_counts = {}, {}, {}, {}
    training_id = None
    for d in depths:
        folder = run_dir(root, seed, d)
        hashes, train[d], current = audit_training(root, seed, d, schedules, with_weights)
        if training_id is None:
            training_id = current
        require(current == training_id, "Different training runtimes")
        cube[d] = {}
        for i in STAGES:
            dest = folder/"eval"/f"{i:02d}"
            result = read(dest/"result.json")
            spec, env = result["spec"], result["environment"]
            names = ("evaluate.py", "decode.py", "model.py")
            audit_source(env, names)
            require(training_identity(env) == training_id and spec == dict(
                seed=seed, depth=d, stage=i, batch=50, checkpoint_sha256=hashes[i],
                config_sha256=sha(folder/"config.json"), decode="ouro_hf_greedy",
                code={k: env["code"][k] for k in names}), f"Evaluation identity mismatch at {dest}")
            points = result["scores"]
            require(set(points) == set(TASKS), f"Missing tasks at {dest}")
            cube[d][i] = {}
            for task in TASKS:
                receipt = read(dest/f"{task}.json")
                require(receipt["task"] == task and receipt["spec"] == spec and
                        receipt["metrics"] == points[task], f"Inconsistent receipt at {dest}/{task}")
                cell, sizes = audit_cell(task, dest/f"{task}.jsonl.gz", points[task], test[task])
                require(token_counts.setdefault(task, sizes) == sizes, f"Reference token counts differ at {dest}")
                cube[d][i][task] = cell
    return cube, train
