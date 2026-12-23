"""Ouro execution-mode control. Re-evaluate archived Q/V weights through the eager path with M=0."""
import argparse
import fcntl
import os
from pathlib import Path
import subprocess
import time

import torch

from looplora import run
from looplora.memory.vllm import build_engine
from . import features
from .evaluate import evaluation_sources, stage_path, verify_rows
from .integrity import tensor_hash, worker_weights
from .protocol import BENCHES, MODELS, ROOT, check_data, device_load, digest, read, recipe, reference
from .report import OUTPUT, csv_file, frozen, metrics, regrade, render_matrix, scores, table
from .runner import GPU_LOCKS, REPO, Job, inventory, log, visible_ordinal, worker

FOLDER = ROOT / "ouro-eager-control"
ADAPTERS = {"inflora": "InfLoRA", "lora": "LoRA"}


def groups():
    # Same checkpoint groups and fresh-engine boundaries as the corresponding treatments.
    for bench, size, width in (("trace", 8, 2), ("crg", 10, 5)):
        for initial in range(1, size + 1, width):
            for adapter in ADAPTERS:
                yield bench, adapter, tuple(range(initial, initial + width))


def add_updates(base, state, adapter):
    if adapter == "lora":
        branch, = state["all"]["branches"]
        delta = branch["b"].to(base.device) @ branch["a"].to(base.device)
    elif adapter == "inflora":
        delta = torch.zeros_like(base, dtype=torch.float32)
        for a, b in state["updates"]:
            delta.addmm_(b.to(delta), a.to(delta))
    else:
        raise ValueError("Expected a previously trained reference.")
    return (base.float() + delta).to(base.dtype)


def compare_predictions(saved, observed):
    if [row["id"] for row in saved] != [row["id"] for row in observed]:
        raise ValueError("Item identities differ across runs.")
    return sum(old["prediction"] != current["prediction"] for old, current in zip(saved, observed, strict=True))


def state_digest(record, stage):
    return record["artifacts"]["checkpoints"][str(stage)]["sha256"]


def historical(record, stage):
    return Path(record["config"]["run_dir"]) / f"stage-{stage}.pt"


def comparison_binding(bench, adapter, stage, info):
    data, record = reference("ouro", bench, adapter)
    return {"adapter": adapter, "benchmark": bench, "depth": 4, "stage": stage,
            "source_sha256": run.dataset_hash(Path(__file__)), "inference": evaluation_sources(),
            "checkpoint": state_digest(record, stage), "controller": "zero", "feature_sha256": digest(info),
            "archived_ids": digest(data["samples"])}


@torch.no_grad()
def restore(engine, record, stage, adapter):
    from safetensors import safe_open
    path = historical(record, stage)
    if run.dataset_hash(path) != state_digest(record, stage):
        raise ValueError("Control checkpoint differs from paper archive.")
    state = device_load(path)
    if state["config"]["method"] != adapter or state["done"] != stage:
        raise ValueError("Wrong baseline checkpoint.")
    engine.restore(state["bank"])
    runner = engine.engine.llm_engine.model_executor.driver_worker.worker.model_runner
    observed = worker_weights(runner, "ouro")
    expected = {}
    with safe_open(engine.weights, framework="pt", device="cpu") as weights:
        for name, item in state["bank"].items():
            _, index, kind = name.split(".")
            weight = weights.get_tensor(f"model.layers.{index}.self_attn.{kind}.weight").cuda()
            expected[name] = tensor_hash(add_updates(weight, item, adapter))
    if observed != expected or len(observed) != 48:
        raise ValueError("Installed Q/V tensors do not match the archived update.")
    return expected


@torch.no_grad()
def evaluate(bench, adapter, stages):
    cfg = recipe("ouro", bench, "wm-" + adapter)
    check_data(cfg, bench, ["test"])
    data, record = reference("ouro", bench, adapter)
    info = features.receipt(cfg, bench)
    directory = FOLDER / bench / adapter
    (directory / "evaluation").mkdir(parents=True, exist_ok=True)
    engine, router = build_engine(cfg, len(data["order"]))
    zero = torch.zeros(3 * MODELS["ouro"][0], MODELS["ouro"][1], device=cfg.device)
    for stage in stages:
        marker = stage_path(directory, stage)
        binding = comparison_binding(bench, adapter, stage, info)
        if marker.is_file():
            if read(marker)["binding"] != binding:
                raise ValueError("Stale eager-mode control.")
            continue
        hashes = restore(engine, record, stage, adapter)
        predictions = directory / "predictions" / f"stage-{stage}"
        routes = {}

        def generate(rows, depth, task):
            ids = features.eval_inputs(engine.tokenizer, cfg, task, rows)
            keys = features.load_keys(cfg, info, task, cfg.eval_split, ids).to(cfg.device)
            router.configure(ids, torch.nn.functional.linear(keys, zero))
            result = engine.predict_details(rows, depth, task)
            routes[task] = router.validate()
            return result

        row = run.evaluate_scores(cfg, Path(cfg.manifest), {4: data["order"]}, generate,
                                  prediction_dir=predictions)["4"]
        verify_rows(data["samples"], row, routes)
        run.write_json(marker, {"binding": binding, "scores": row, "routing": routes, "qv_sha256": hashes})
        run.event("matched_evaluation", adapter=adapter, stage=stage, bench=bench)


def queue():
    """Use only free physical devices and share the primary queue's exclusive card leases."""
    FOLDER.mkdir(parents=True, exist_ok=True)
    (FOLDER / "logs").mkdir(exist_ok=True)
    lock = (FOLDER / "replay.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    todo = [item for item in groups() if not all(stage_path(FOLDER / item[0] / item[1], i).is_file()
                                                   for i in item[2])]
    active, failed = {}, []
    while todo or active:
        for gpu, (job, proc, lease) in list(active.items()):
            if proc.poll() is not None:
                log("finish", gpu, job.tag, proc.returncode)
                if proc.returncode:
                    failed.append(job.tag)
                del active[gpu]
                lease.close()
        if todo and len(active) < 4:
            for gpu, uuid in inventory().items():
                if not todo or gpu in active:
                    continue
                lease = (GPU_LOCKS / f"{gpu}.lock").open("a")
                try:
                    fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    lease.close()
                    continue
                bench, adapter, rows = todo.pop(0)
                job = Job("control", "ouro", bench, adapter, rows)
                command, env = worker(job, uuid, False)
                command[2] = "experiments.working_memory.replay"
                env["LOOPLORA_JOB_LEASE"] = str(lease.fileno())
                with (FOLDER / "logs" / f"{job.tag}.log").open("a") as out:
                    proc = subprocess.Popen(command, env=env, cwd=REPO, stdout=out, stderr=subprocess.STDOUT,
                                            pass_fds=(lease.fileno(), lock.fileno()))
                active[gpu] = job, proc, lease
                log("start", gpu, job.tag, proc.pid)
        time.sleep(4)
    if failed:
        raise RuntimeError(f"Some controls failed: {failed}")



def summarize():
    out = OUTPUT / "ouro-eager"
    out.mkdir(parents=True, exist_ok=True)
    comparisons, cells = [], []
    for bench in BENCHES:
        for adapter, name in ADAPTERS.items():
            cfg = recipe("ouro", bench, "wm-" + adapter)
            data, record = reference("ouro", bench, adapter)
            directory = FOLDER / bench / adapter
            info = features.receipt(cfg, bench)
            tasks = data["order"]
            samples = {t: run.evaluation_records(cfg, Path(cfg.manifest), t, cfg.train_depth) for t in tasks}
            matrix, changes, checks = {}, {}, {}
            for stage in range(1, len(tasks) + 1):
                key = str(stage)
                marker = read(stage_path(directory, stage))
                if (marker["binding"] != comparison_binding(bench, adapter, stage, info)
                        or len(marker["qv_sha256"]) != 48):
                    raise ValueError("Mismatched eager replay binding.")
                path = historical(record, stage)
                if run.dataset_hash(path) != state_digest(record, stage):
                    raise ValueError("Changed reference checkpoint.")
                row = marker["scores"]
                verify_rows(data["samples"], row, marker["routing"])
                changes[key] = {}
                for task in tasks:
                    old = path.parent / "predictions" / f"stage-{stage}-depth-4" / f"{task}.json"
                    fresh = directory / "predictions" / f"stage-{stage}" / f"{task}.json"
                    archived = record["matrix"][key][task]
                    if (run.dataset_hash(old) != archived["predictions_sha256"]
                            or run.dataset_hash(fresh) != row[task]["predictions_sha256"]):
                        raise ValueError("Changed control prediction.")
                    saved, obs = read(old), read(fresh)
                    regrade(task, samples[task], saved, archived)
                    regrade(task, samples[task], obs, row[task])
                    changes[key][task] = compare_predictions(saved, obs)
                    cells.append({"benchmark": bench, "adapter": adapter, "stage": stage, "task": task,
                                  "count": len(saved), "text_changed": changes[key][task],
                                  "historical": archived["score"] * 100, "eager": row[task]["score"] * 100})
                matrix[key] = row
                checks[key] = {"checkpoint": marker["binding"]["checkpoint"],
                               "weights": digest(marker["qv_sha256"]), "stage": digest(marker)}
            stats = metrics(tasks, frozen(data), matrix)
            previous = metrics(tasks, frozen(data), record["matrix"])
            case = f"{bench}-{adapter}"
            total = sum(sum(x.values()) for x in changes.values())
            delta = (stats["average"] - previous["average"]) * 100
            comparisons.append([bench.upper(), f"[{name}]({case}.md)", f"{100*previous['average']:.3f}",
                                f"{100*stats['average']:.3f}", f"{delta:+.3f}",
                                f"{sum(changes[str(len(tasks))].values()):,}", f"{total:,}"])
            run.write_json(out / f"{case}.json", {"matrix": matrix, "metrics": stats, "order": tasks,
                           "archived": previous, "differences": changes, "bindings": checks})
            text = "\n\n".join([
                f"# Ouro · {bench.upper()} · {name} 执行模式复测",
                f"[复测汇总](README.md) · [逐阶段核验]({case}.json)",
                table(["执行路径", "最终", "即时", "净习得", "BWT", "FWT"],
                      [["原记录", *scores(previous, bench)], ["eager 零控制", *scores(stats, bench)]]),
                render_matrix(tasks, matrix)])
            (out / f"{case}.md").write_text(text + "\n")
    csv_file(out / "prediction-differences.csv", cells)
    if sum(row["count"] for row in cells) != 204704:
        raise ValueError("Missing matched-mode predictions.")
    doc = "\n\n".join([
        "# Ouro 执行模式复测",
        "[工作记忆实验](../overview.md) · [逐阶段与逐任务差异](prediction-differences.csv)",
        "复用已归档的 36 个 LoRA、InfLoRA 阶段检查点。通过工作记忆的 vLLM eager 路径生成，"
        "固定控制器为零，逐投影核对合并的 Q/V 权重。共复测 204,704 条输出，无额外训练。"
        "分差为复测减原始归档，单位为百分点。文本改变按原始字符串计数。两个运行路径之间还可能存在批调度和数值差异。",
        table(["基准", "方法", "原最终", "复测最终", "分差", "末行文本改变", "全表文本改变"], comparisons, 2)])
    (out / "README.md").write_text(doc + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["control", "queue", "report"])
    parser.add_argument("model", nargs="?")
    parser.add_argument("bench", nargs="?")
    parser.add_argument("adapter", nargs="?")
    parser.add_argument("stages", nargs="*", type=int)
    args = parser.parse_args()
    if args.action == "queue":
        from .audit import verify_all
        verify_all(True)
        queue()
    elif args.action == "report":
        summarize()
    else:
        fd = int(os.environ.get("LOOPLORA_JOB_LEASE", "-1"))
        lease = Path(f"/proc/self/fd/{fd}").resolve()
        if (fd < 0 or lease.parent != GPU_LOCKS or args.model != "ouro"
                or (args.bench, args.adapter, tuple(args.stages)) not in groups()):
            parser.error("Use the controller queue for archived Ouro checks.")
        listing = subprocess.check_output(["nvidia-smi", "--query-gpu=index,uuid,pci.bus_id",
                                           "--format=csv,noheader"], text=True)
        os.environ["CUDA_VISIBLE_DEVICES"] = visible_ordinal(listing, os.environ["CUDA_VISIBLE_DEVICES"],
                                                           int(lease.stem))
        evaluate(args.bench, args.adapter, args.stages)

