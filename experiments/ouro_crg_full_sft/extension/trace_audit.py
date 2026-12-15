"""CPU checks shared by the TRACE learning-rate pilot and published trajectories."""

import math

from ..audit import require
from ..common import ACTIVE, CONTEXT, GATES, digest, read, sha, stage_seed
from .trace_data import CAPS, EPOCHS, ORDER, PILOT_EPOCHS, PILOT_TRAIN
from .trace_io import check_runtime, identity, metrics, read_examples


def verify_step_log(r, evidence, seed, k, d, lr, *, pilot):
    task = ORDER[k-1]
    spec = evidence["tasks"][task]["train"]
    plan = spec["pilot"] if pilot else spec["plans"][str(seed)]
    epochs = PILOT_EPOCHS if pilot else EPOCHS
    n = PILOT_TRAIN if pilot else spec["count"]
    expected = dict(depth=d, seed=seed, stage=k, task=task, lr=lr, pilot=pilot, train_examples=n,
                    train_ids_sha256=spec["pilot_ids_sha256" if pilot else "ids_sha256"],
                    shuffle_seed=stage_seed(seed, k), **plan)
    require(all(r[key] == v for key, v in expected.items()), f"Training protocol mismatch for {task}")
    steps = r["step_records"]
    require(len(steps) == plan["updates"] and 0 < r["weight_norm"] < math.inf
            and len(r["epochs"]) == epochs and len(steps) % epochs == 0, "Incomplete training")
    batches = len(steps)//epochs
    require(all(x["step"] == i+1 and x["epoch"] == i//batches+1
                and 0 <= x["loss"] < math.inf and 0 <= x["grad_norm"] < math.inf
                and 0 < x["tokens"] <= sum(x["padded"]) and all(0 < p <= evidence["limit"] for p in x["padded"])
                for i, x in enumerate(steps)), "Invalid training step")
    require(digest([(x["tokens"], x["padded"]) for x in steps]) == plan["step_budgets_sha256"]
            and sum(x["grad_norm"] > 1 for x in steps) == r["clipped_steps"]
            and sum(x["tokens"] for x in steps) == plan["tokens"]
            and sum(sum(x["padded"]) for x in steps) == plan["padded_tokens"], "Step budgets changed")
    for i, x in enumerate(r["epochs"]):
        ep = steps[i*batches:(i+1)*batches]
        require(x["epoch"] == i+1 and x["tokens"] == sum(v["tokens"] for v in ep)
                and x["loss"] == math.fsum(v["tokens"]*v["loss"] for v in ep)/x["tokens"],
                "Epoch summary does not match training steps")
    first = steps[0]
    require(first["gradient_tensors"] == 267 and first["gradient_parameters"] == ACTIVE
            and first["inactive"] == list(GATES) and 0 < first["global_grad_after_clip"] <= 1.00001,
            "Insufficient full-SFT gradient coverage")


def verify_batches(task, batches, n, capacity):
    require(sum(count for _, count in batches) == n and all(
        0 < width <= CONTEXT-CAPS[task] and 0 < count <= 64 and (width+CAPS[task])*count <= capacity
        for width, count in batches), f"Invalid TRACE decode batches on {task}")


def verify_check(root, d):
    item = read(root/f"checks/d{d}.json")
    env = item["environment"]
    check_runtime(env, "trace_check.py")
    require(item["depth"] == d and item["readout_max_error"] == 0 and
            (item["dev_capacity"], item["test_capacity"]) == (16384, 24576) and
            item["schedule_sha256"] == sha(root/"trace-inputs.json"), "Wrong depth or readout")
    require([x["task"] for x in item["parity"]] == list(ORDER)
            and all(x["count"] == sum(n for _, n in x["batches"]) ==
                    (12 if x["task"] in ("MeetingBank", "20Minuten") else 16) for x in item["parity"]),
            "Incomplete TRACE greedy comparison")
    require([x["task"] for x in item["train"]] == ["C-STANCE", "MeetingBank", "ScienceQA", "20Minuten"],
            "Missing long-batch checks")
    for row in item["parity"]:
        verify_batches(row["task"], row["batches"], row["count"], item["test_capacity"])
    limit = read(root/"trace-inputs.json")["limit"]
    for row in item["train"]:
        gradients = row["recurrent_grads"]
        require(0 < row["tokens"] <= sum(row["padded"]) and all(0 < p <= limit for p in row["padded"])
                and len(gradients) == d*len(row["padded"]) and all(0 < v < math.inf for v in gradients)
                and row["gradient_parameters"] == ACTIVE and row["nonzero_gradients"] == 267,
                "Missing recurrent gradients")
    return identity(env)


def verify_point(task, path, entry, spec, refs, *, capacity=24576):
    require(sha(path) == entry["predictions_sha256"], f"Answer digest mismatch for {task}")
    stats = metrics(task, read_examples(path), refs)
    stored = entry["metrics"]
    for k, v in stats.items():
        require(math.isclose(v, stored[k], rel_tol=1e-12, abs_tol=1e-12) if k in ("nll", "score", "trimmed")
                else v == stored[k], f"Wrong {task} {k}")
    require(all(stats[k] == spec[k] for k in ("count", "ids_sha256", "target_sizes_sha256"))
            and spec["target_tokens"] == stats["tokens"], "Wrong target token lengths")
    require(all(0 <= stored[k] <= 1 for k in ("score", "trimmed")), "Invalid scores")
    verify_batches(task, entry["batches"], stats["count"], capacity)
    return stored
