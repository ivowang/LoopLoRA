"""Read-only comparison of deployed adapters against native full-prefix runs on development prompts."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
import fcntl
import math
import os
from pathlib import Path
from statistics import mean
import subprocess

import torch

from looplora import run
from looplora.memory.controller import prompt_matrix, write_mask
from looplora.memory.vllm import build_engine
from looplora.training import Encoded, pack_examples
from . import features, train
from .evaluate import evaluation_sources
from .integrity import tensor_hash, training_weights, worker_weights
from .protocol import (ARMS, BENCHES, LABEL, MODELS, ROOT, check_data, device_load, digest, native_backend,
                       order, read, recipe)
from .report import NAMES, OUTPUT, table
from .runner import GPU_IDS, GPU_LOCKS, REPO, Job, inventory, visible_ordinal, worker

FOLDER = ROOT / "trained-probe"
CAP = 4


def requests(cfg, bench):
    dev = replace(cfg, eval_split="dev", eval_cap=CAP)
    tasks = order(cfg, bench)
    result = []
    for task in tasks:
        rows = run.evaluation_records(dev, Path(cfg.manifest), task, cfg.train_depth)
        if len(rows) != CAP:
            raise ValueError("Missing development prompts.")
        result.extend((task, {"id": row["id"], "prompt": row["prompt"]}) for row in rows)
    if len(set((task, row["id"]) for task, row in result)) != len(result):
        raise ValueError("Repeated request identity.")
    return result


def prepare_prompts(tokenizer, cfg, bench):
    return [features.eval_inputs(tokenizer, cfg, task, [row])[0] for task, row in requests(cfg, bench)]


def prefix_batch(prompt, tokens, pad, device):
    if not prompt or len(tokens) != 2:
        raise ValueError("A prompt followed by exactly two decoder decisions is required.")
    batch = pack_examples([Encoded(prompt + tokens[:1], tokens[:1])], pad, device)
    return batch, write_mask(torch.tensor([len(prompt)], device=device), batch.attention)


def compare(logits, tokens):
    if logits.ndim != 2 or logits.shape[0] != 2 or len(tokens) != 2 or not torch.isfinite(logits).all():
        raise ValueError("Missing or nonfinite final-checkpoint readouts.")
    top = logits.argsort(dim=-1, descending=True, stable=True)[:, :10]
    gaps = logits.amax(dim=-1).float() - logits[range(2), tokens].float()
    return {"tokens": tokens, "top": top.tolist(), "gaps": gaps.tolist()}


def check_route(route, count, prompt_tokens):
    if (route["active_tokens"] != 2 * count or route["requests"] != count or route["reached"] != count
            or route["scheduled_tokens"] != prompt_tokens + count or route["boundaries"] != [1] * count):
        raise ValueError("Expected one prompt boundary and one cached decision per request.")


def summarize(records):
    if not records:
        raise ValueError("Empty comparison.")
    counts = {"requests": len(records), "first": 0, "second": 0, "first_top10": 0, "second_top10": 0}
    gaps = []
    for item in records:
        if any(len(item[key]) != 2 for key in ("tokens", "top", "gaps")):
            raise ValueError("Incomplete decision record.")
        for i, label in enumerate(("first", "second")):
            chosen, top, gap = item["tokens"][i], item["top"][i], item["gaps"][i]
            if len(set(top)) != 10 or len(top) != 10 or not math.isfinite(gap) or gap < 0:
                raise ValueError("Invalid top ten or logit gap.")
            counts[label] += chosen == top[0]
            counts[label + "_top10"] += chosen in top
            gaps.append(gap)
    return counts | {"mean_gap": mean(gaps), "max_gap": max(gaps)}


def identity(cfg, bench):
    check_data(cfg, bench, ["dev"])
    return {"source": run.dataset_hash(Path(__file__)), "evaluation": evaluation_sources(),
            "model": cfg.model, "bench": bench, "ids": digest(requests(cfg, bench)),
            "manifest": run.dataset_hash(Path(cfg.manifest)), "seed": cfg.eval_seed}


def directory(cfg, bench):
    return FOLDER / cfg.model / bench


@torch.no_grad()
def keys(cfg, bench):
    path = directory(cfg, bench)
    path.mkdir(parents=True, exist_ok=True)
    with native_backend(cfg, training=False) as (backend, _):
        backend.model.eval()
        prompts = prepare_prompts(backend.tokenizer, cfg, bench)
        G = prompt_matrix(*MODELS[cfg.model][:2], cfg.seed).to(cfg.device)
        store = features.extract(backend, cfg.model, prompts, G)
        store["prompt_tokens"] = sum(map(len, prompts))
        run.write_weights(path / "keys.pt", store)
        run.write_json(path / "keys.json", {"identity": identity(cfg, bench),
                       "sha256": run.dataset_hash(path / "keys.pt")})


def inputs(cfg, bench, arm):
    path = directory(cfg, bench)
    info = read(path / "keys.json")
    if info["identity"] != identity(cfg, bench) or info["sha256"] != run.dataset_hash(path / "keys.pt"):
        raise ValueError("Unverified development keys.")
    spec = train.signature(cfg, bench, arm, features.receipt(cfg, bench))
    state, meta = train.checkpoint(Path(cfg.run_dir), len(order(cfg, bench)), spec)
    if (state["bank"] is None) != (arm == "wm") or bool(meta["folded_qv"]) != (arm != "wm"):
        raise ValueError("Unexpected adapter configuration.")
    binding = {"input": info, "arm": arm, "signature": spec, "checkpoint": meta["sha256"]}
    return device_load(path / "keys.pt"), state, meta["folded_qv"], binding


@torch.no_grad()
def decode(cfg, bench, arm):
    store, state, reference, binding = inputs(cfg, bench, arm)
    engine, router = build_engine(cfg, len(order(cfg, bench)))
    if state["bank"] is not None:
        engine.restore(state["bank"])
        runner = engine.engine.llm_engine.model_executor.driver_worker.worker.model_runner
        if worker_weights(runner, cfg.model) != reference:
            raise ValueError("vLLM weights differ from the final checkpoint.")
    prompts = prepare_prompts(engine.tokenizer, cfg, bench)
    keys = features.gather_keys(prompts, store).to(cfg.device)
    controls = torch.nn.functional.linear(keys, state["controller"].to(cfg.device))
    router.configure(prompts, controls)
    sampling = engine.sampling_params(temperature=0., max_tokens=2, detokenize=False, ignore_eos=True)
    out = engine.engine.generate([{"prompt_token_ids": p} for p in prompts], sampling, use_tqdm=False)
    route = router.validate()
    route["boundaries"] = router.boundaries.tolist()
    check_route(route, len(prompts), store["prompt_tokens"])
    if [x.prompt_token_ids for x in out] != prompts:
        raise ValueError("Reordered or missing development prompts.")
    tokens = [list(x.outputs[0].token_ids) for x in out]
    if any(len(row) != 2 for row in tokens):
        raise ValueError("Incomplete two-token generation.")
    run.write_json(directory(cfg, bench) / f"{arm}-decode.json",
                   {"binding": binding, "controls": tensor_hash(controls), "tokens": tokens, "route": route})


@torch.no_grad()
def native(cfg, bench, arm):
    store, state, reference, binding = inputs(cfg, bench, arm)
    path = directory(cfg, bench)
    decoded = read(path / f"{arm}-decode.json")
    if binding != decoded["binding"]:
        raise ValueError("Wrong deployed adapter or different development data.")
    with native_backend(cfg, training=False) as (backend, _):
        learner = train.Learner(backend, cfg, arm)
        learner.restore(state)
        backend.model.eval()
        if training_weights(learner.bank) != reference:
            raise ValueError("HF weights differ from the final checkpoint.")
        if learner.bank:
            learner.bank.set_folded(True)
        prompts = prepare_prompts(backend.tokenizer, cfg, bench)
        controls = learner.controller(features.gather_keys(prompts, store).to(cfg.device))
        if tensor_hash(controls) != decoded["controls"]:
            raise ValueError("Different controller outputs in the two processes.")
        records = []
        for prompt, tokens, code in zip(prompts, decoded["tokens"], controls, strict=True):
            batch, mask = prefix_batch(prompt, tokens, backend.tokenizer.pad_token_id, cfg.device)
            with learner.hooks.bind(code[None], mask):
                hidden = backend.hidden(batch.ids, batch.attention, cfg.train_depth)
                records.append(compare(backend.project(hidden[0, -2:]), tokens))
        learner.hooks.remove()
    run.write_json(path / f"{arm}-native.json", {"binding": binding, "records": records,
                   "summary": summarize(records), "decode_sha256": digest(decoded)})


def run_case(model, bench, gpu, uuid):
    log = FOLDER / f"{model}-{bench}.log"
    with (GPU_LOCKS / f"{gpu}.lock").open("a") as lease, log.open("a") as stream:
        fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if inventory().get(gpu) != uuid:
            raise RuntimeError(f"Device {gpu} became occupied.")
        jobs = [Job("keys", model, bench)] + [Job(mode, model, bench, a) for a in ARMS
                                               for mode in ("decode", "native")]
        for job in jobs:
            args, env = worker(job, uuid, False)
            args[2] = "experiments.working_memory.trained_probe"
            env["LOOPLORA_JOB_LEASE"] = str(lease.fileno())
            print("running", gpu, job.tag, flush=True)
            if inventory().get(gpu) != uuid:
                raise RuntimeError(f"Unexpected device user between steps on {gpu}.")
            subprocess.run(args, env=env, cwd=REPO, stdout=stream, stderr=subprocess.STDOUT,
                           pass_fds=(lease.fileno(),), check=True)


def queue(settings):
    FOLDER.mkdir(parents=True, exist_ok=True)
    devices = sorted(inventory().items())
    if len(devices) < len(settings):
        raise RuntimeError("Run after the main queue, or use --only with one free device.")
    with ThreadPoolExecutor(len(settings)) as pool:
        jobs = [pool.submit(run_case, m, b, gpu, uuid) for (m, b), (gpu, uuid) in zip(settings, devices)]
        for job in jobs:
            job.result()


def report():
    rows, results = [], {}
    for m in MODELS:
        for b in BENCHES:
            for arm in ARMS:
                cfg = recipe(m, b, arm)
                path = directory(cfg, b)
                doc = read(path / f"{arm}-native.json")
                dec = read(path / f"{arm}-decode.json")
                store, _, _, bound = inputs(cfg, b, arm)
                obs = summarize(doc["records"])
                count = obs["requests"]
                check_route(dec["route"], count, store["prompt_tokens"])
                if (bound != doc["binding"] or bound != dec["binding"]
                        or doc["decode_sha256"] != digest(dec) or obs != doc["summary"]
                        or count != CAP * len(order(cfg, b)) or dec["route"]["reached"] != count
                        or [r["tokens"] for r in doc["records"]] != dec["tokens"]):
                    raise ValueError("Unverified trained probe.")
                results[f"{m}/{b}/{arm}"] = {"native": doc, "vllm": dec}
                rows.append([NAMES[m] + " " + b.upper(), LABEL[arm],
                             *(f"{obs[k]}/{count}" for k in ("first", "first_top10", "second", "second_top10")),
                             f"{obs['mean_gap']:.4f}", f"{obs['max_gap']:.4f}"])
    if sum(r["native"]["summary"]["requests"] for r in results.values()) != 432:
        raise ValueError("Incomplete development panel.")
    run.write_json(OUTPUT / "trained-probe.json", results)
    msg = "\n\n".join([
        "# 末阶段实训权重的跨引擎复核",
        "[主结果](overview.md) · [检查协议](../../../docs/studies/working-memory/README.md#末阶段检查点的跨引擎复核) · "
        "[权重摘要与逐位置记录](trained-probe.json)",
        "每项任务按子集种子 3417 取 4 条开发集提示。三组都使用正式训练的最后一个检查点。"
        "vLLM 贪心生成两步。训练端输入原提示和 vLLM 的首个 token，单条完整前向同时读取两个位置的 logits。"
        "第二步保留全部请求，包含首选不同的提示。逐位核验控制量，组合组还核对合并后的 Q/V。",
        table(["模型与基准", "方法", "首步同选", "首步前十", "次步同选", "次步前十", "平均差", "最大差"], rows, 2),
        "同选计数指 vLLM 生成 token 与训练端首选一致。前十表示 vLLM 选择出现在训练端的前十个候选中。"
        "差值为训练端最大 logit 减去其对 vLLM 生成 token 的 logit，按两步的全部位置统计。"
        "训练端对分数相同的 token 按编号从小到大排序。两个基准合计 72 条开发样本，其中 16 条曾用于预检。"
        "同一组样本在两种底座和三种方法上复用，共 432 个请求、864 次 token 选择，均不计入测试结果。"
    ])
    (OUTPUT / "trained-probe.md").write_text(msg + "\n", encoding="utf8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("queue", "report", "keys", "decode", "native"))
    parser.add_argument("model", nargs="?", choices=MODELS)
    parser.add_argument("bench", nargs="?", choices=BENCHES)
    parser.add_argument("arm", nargs="?", choices=ARMS)
    parser.add_argument("--only", choices=[f"{m}-{b}" for m in MODELS for b in BENCHES])
    opt = parser.parse_args()
    if opt.mode == "queue":
        queue([(m, b) for m in MODELS for b in BENCHES if not opt.only or opt.only == f"{m}-{b}"])
    elif opt.mode == "report":
        report()
    else:
        fd = int(os.environ.get("LOOPLORA_JOB_LEASE", "-1"))
        lease = Path(f"/proc/self/fd/{fd}").resolve()
        if fd < 0 or lease not in {GPU_LOCKS / f"{i}.lock" for i in GPU_IDS}:
            parser.error("Use queue to lease the device.")
        devices = subprocess.check_output(["nvidia-smi", "--query-gpu=index,uuid,pci.bus_id",
                                           "--format=csv,noheader"], text=True)
        os.environ["CUDA_VISIBLE_DEVICES"] = visible_ordinal(devices, os.environ["CUDA_VISIBLE_DEVICES"],
                                                            int(lease.stem))
        config = recipe(opt.model, opt.bench, opt.arm)
        if opt.mode == "keys":
            keys(config, opt.bench)
        else:
            (decode if opt.mode == "decode" else native)(config, opt.bench, opt.arm)
