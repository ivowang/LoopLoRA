"""TRACE run specifications and checkpoint-chain checks, usable without Torch."""

from ..analysis import SEEDS
from ..audit import require
from ..common import (BATCH, CONTEXT, PARAMS, RATES, WEIGHT_SHA, prefix_length, read,
                      run_dir, sha, stage_file)
from .trace_audit import verify_step_log
from .trace_data import CAPS, DEPTHS, EPOCHS, EXT, ORDER, STAGES
from .trace_io import check_runtime, identity

TRAIN_FILES = ("trace_train.py", "trace_protocol.py", "trace_audit.py", "../checkpoints.py")
EVAL_FILES = ("trace_eval.py", "trace_protocol.py", "trace_audit.py")


def recipe(root, seed, d):
    path = root/"selection.json"
    choice = read(path)
    plan = root/"trace-inputs.json"
    require(seed in SEEDS and d in DEPTHS and choice["lr"] in RATES, "Unknown TRACE condition")
    require(sha(plan) == sha(EXT/"trace-preflight/trace-inputs.json") == choice["schedule_sha256"]
            and read(plan)["limit"] == 5120, "Unexpected TRACE plan")
    return dict(seed=seed, depth=d, lr=choice["lr"], order="order1", tasks=list(ORDER),
                selection_sha256=sha(path), schedule_sha256=sha(plan), batch=BATCH, epochs=EPOCHS,
                max_length=CONTEXT, micro_tokens=5120, optimizer="AdamW", betas=[.9, .999],
                eps=1e-8, weight_decay=0., clip=1., auxiliary_weight=0., reset_optimizer=True,
                full_sft=True, master="float32", compute="bfloat16", saved="bfloat16")


def check_config(root, seed, d):
    path = run_dir(root, seed, d)/"config.json"
    config = read(path)
    env = config.pop("environment")
    check_runtime(env, *TRAIN_FILES)
    require(config == recipe(root, seed, d)
            and identity(env) == read(root/"selection.json")["identity"], "Training protocol drift")
    return sha(path)


def check_inspection(result):
    row = result["inspection"]
    require(row["stage"] == result["stage"] and row["params"] == PARAMS and row["tensors"] == 269
            and row["master_checked"] and row["master_changed"] == 267 and row["gates_identical"]
            and 0 < row["changed_from_base"] == 267-len(row["unchanged_active"])
            and len(set(row["unchanged_active"])) == len(row["unchanged_active"]),
            "Checkpoint or FP32 master inspection failed")


def checked_prefix(root, seed, d, *, complete=False):
    config_hash = check_config(root, seed, d)
    folder = run_dir(root, seed, d)
    done = prefix_length(folder)
    require(done <= len(ORDER) and (not complete or done == len(ORDER)), "Wrong number of stages")
    evidence = read(root/"trace-inputs.json")
    choice = read(root/"selection.json")
    hashes = [WEIGHT_SHA]
    records = []
    for k in range(1, done+1):
        r = read(stage_file(folder, k))
        verify_step_log(r, evidence, seed, k, d, choice["lr"], pilot=False)
        check_inspection(r)
        require(r["parent_sha256"] == hashes[-1] and r["config_sha256"] == config_hash
                and all(len(r[name]) == 64 and len(bytes.fromhex(r[name])) == 32
                        for name in ("sha256", "master_sha256")), "Broken TRACE checkpoint chain")
        hashes.append(r["sha256"])
        records.append(r)
    require(len(set(hashes)) == done+1 and len({r["master_sha256"] for r in records}) == done,
            "Repeated checkpoint")
    return records, hashes


def evaluation_spec(root, seed, d, stage, checkpoint):
    require(stage in STAGES and (checkpoint == WEIGHT_SHA) == (stage == 0),
            "Bad frozen or trained checkpoint")
    path = run_dir(root, seed, d)/"config.json"
    return dict(seed=seed, depth=d, stage=stage, config_sha256=sha(path), checkpoint_sha256=checkpoint,
                greedy=True, backend="ouro_hf", batch=64, capacity=24576, max_length=2048, caps=CAPS,
                teacher_micro_tokens=8192, scores="looplora.scoring.score_task")
