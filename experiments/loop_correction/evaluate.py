"""Common frozen dev evaluation for a bank of immutable checkpoints."""
import argparse
from contextlib import contextmanager, nullcontext
import gzip
import json
import os
from pathlib import Path
import time
from types import SimpleNamespace

import torch

from experiments.long_training_retention.catalog import digest, require, sha
from experiments.long_training_retention.measure import grade
from looplora.scoring import score_task
from looplora.training import prompt_ids
from .deploy import Worker, checkpoint, decode_keys, expected_stages, install_native
from .prefix import root


def select(count, method, panels, stages):
    allowed = set(expected_stages(method, count))
    if "study" in panels:
        extra = ["matrix"] if method in ("ours", "shared", "plain") else ["readouts", "entry"]
        panels = [p for p in panels if p != "study"] + extra
    if stages is not None:
        allowed.intersection_update(stages)
    return sorted({(k, j) for panel in panels for k, j in decode_keys(count, panel) if k in allowed})


def complete(rows, outputs, tok):
    results = []
    for row, o in zip(rows, outputs, strict=True):
        ids = list(o.token_ids)
        require(ids and o.finish_reason in ("stop", "length"), "Partial greedy decoding")
        text = tok.decode(ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)
        results.append(dict(id=row["id"], prediction=text, token_ids=ids, generated_tokens=len(ids),
                            finish_reason=o.finish_reason))
    return results


def store_file(folder, src, dev, items, extra):
    task = src["task"]
    texts = [r["prediction"] for r in items]
    score = score_task(task, texts, dev)
    path = folder/(task+".jsonl.gz")
    folder.mkdir(parents=True, exist_ok=True)
    buf = "".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in items)
    tmp = path.with_suffix(".part")
    tmp.write_bytes(gzip.compress(buf.encode(), mtime=0))
    tmp.replace(path)
    doc = dict(extra, source=src, rows=len(items), score=score, texts=digest(texts),
               rows_sha256=digest(items), sha256=sha(path))
    dest = folder/(task+".json")
    tmp = dest.with_suffix(".part")
    tmp.write_text(json.dumps(doc, sort_keys=True, allow_nan=False))
    tmp.replace(dest)


def verify_file(folder, src, dev):
    task = src["task"]
    path = folder/(task+".jsonl.gz")
    meta = json.loads((folder/(task+".json")).read_bytes())
    require(meta["source"] == src and sha(path) == meta["sha256"], "Stale source or archive")
    with gzip.open(path, "rt") as f:
        items = [json.loads(row) for row in f]
    texts = [r["prediction"] for r in items]
    require(len(items) == len(dev) == meta["rows"] and digest(items) == meta["rows_sha256"] and
            digest(texts) == meta["texts"] and score_task(task, texts, dev) == meta["score"] and
            [r["id"] for r in dev] == [r["id"] for r in items], "Failed item audit")
    return meta, items


def check_vllm(meta, items, dev, tok):
    cap = meta["source"]["cap"]
    prompts = [prompt_ids(tok, r["prompt"], 2048-cap) for r in dev]
    require(meta["caps"] == cap and meta["calls"] > 0 and meta["prompts"] == digest(prompts)
            and len(items) == len(dev), "Wrong vLLM prompts, limit or call count")
    eos = tok.eos_token_id
    for item in items:
        ids = item["token_ids"]
        require(0 < len(ids) == item["generated_tokens"] <= cap and eos not in ids[:-1]
                and ((item["finish_reason"] == "stop" and ids[-1] == eos) or
                     (item["finish_reason"] == "length" and ids[-1] != eos and len(ids) == cap))
                and tok.decode(ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)
                    == item["prediction"], "Invalid vLLM output tokens, text or stop reason")


def base_identity(tag):
    from experiments.ouro_crg_full_sft import common
    if tag.startswith("ouro"):
        common.verify_model()
        return dict(weights=common.WEIGHT_SHA, snapshot=common.SNAPSHOT_SHA)
    from experiments.peft_replication.protocol import HERE
    from looplora.inkling import verified_weight_digest
    path = Path(os.environ["INKLING_SNAPSHOT"]).resolve()
    require(path == Path(os.environ["LOOPLORA_INKLING_SNAPSHOT"]).resolve(), "Wrong Inkling base")
    keys = common.read(HERE/"preflight"/tag/"dependencies.json")["snapshot"]
    for name, key in keys.items():
        actual = verified_weight_digest(path) if name.endswith(".safetensors") else sha(path/name)
        require(key == actual, f"Wrong Inkling file {name}")
    return keys


def implementation(tag):
    from importlib.util import find_spec
    lib = Path(find_spec("vllm").origin).parent
    paths = ([lib/"model_executor/models/ouro.py"] if tag.startswith("ouro")
             else list((lib/"models/inkling2").rglob("*.py")))
    require(paths, "Missing model implementation")
    base = Path(__file__).resolve().parents[2]/"looplora"
    names = ["vllm_backend.py", "inkling_vllm.py", "shared_loop/vllm.py", "training.py", "backends.py"]
    return dict(runtime={str(p.relative_to(lib)): sha(p) for p in paths},
                adapters={n: sha(base/n) for n in names})


def config(tag):
    model = tag.split("-")[0]
    return SimpleNamespace(model=model, train_depth=4 if model == "ouro" else 3, method="lora",
                           rank=8, residual_rank=0, cache_dir=None, dtype="bfloat16", max_length=2048,
                           max_new_tokens=0, vllm_gpu_memory_utilization=.65 if model == "ouro" else .85,
                           vllm_max_num_seqs=128, vllm_max_num_batched_tokens=8192, eval_batch=256)


@contextmanager
def engines(tag, engine, ev):
    if engine == "native":
        backend = ev.initialize(tag)
        backend.model.eval()
        if tag == "inkling-trace":
            ev.stage_vocabulary(backend)
        if tag.startswith("ouro"):
            ev.ouro.validate_model(backend)
        with ev.ink.native(backend) if tag.startswith("inkling") else nullcontext():
            yield backend, None
    else:
        from looplora.shared_loop.vllm import engine_for
        cfg = config(tag)
        backend = engine_for(cfg, 1)
        worker = Worker.from_engine(backend, cfg.model, cfg.train_depth)
        yield backend, worker


@contextmanager
def installed(backend, worker, state, method, depth):
    if worker is None:
        with install_native(backend, state, method, depth) as key:
            yield key
    else:
        require(not backend.engine.llm_engine.has_unfinished_requests(), "Requests pending on weight swap")
        yield worker.load(state, method)


def generate_vllm(backend, worker, dev, cap):
    from looplora.vllm_backend import VLLMBackend
    prompts = [prompt_ids(backend.tokenizer, row["prompt"], 2048-cap) for row in dev]
    # Keep all requests from the same task in one queue, in original order.
    outputs = VLLMBackend._completions(backend, prompts, cap)
    items = complete(dev, outputs, backend.tokenizer)
    return items, dict(calls=worker.check(), prompts=digest(prompts), caps=cap)


def run(tag, engine, jobs, panels, stages, tasks, suffix, ready=False):
    from importlib.metadata import version
    from experiments.inflora_scaling import evaluate as ev
    from experiments.ouro_crg_full_sft.common import lock, log, write
    require(os.environ.get("CUDA_VISIBLE_DEVICES") in tuple("0123"), "Unallocated device")
    require(os.environ.get("CUDA_DEVICE_ORDER") == "PCI_BUS_ID", "Expected PCI order")
    model, bench, names, depth = ev.settings(tag)
    dev = ev.inputs(tag, "dev")
    require(sum(map(len, dev)) == (2560 if bench == "crg" else 1683), "Wrong dev panel")
    decoder = dict(native=ev.code_id(), deploy=sha(Path(__file__).with_name("deploy.py")),
                   evaluate=sha(__file__), engine=engine, torch=str(torch.__version__),
                   transformers=version("transformers"), base=base_identity(tag),
                   vllm=version("vllm") if engine == "vllm" else "",
                   sources=implementation(tag) if engine == "vllm" else {},
                   config=vars(config(tag)) if engine == "vllm" else {})
    code = digest(decoder)
    write(root()/"eval"/(engine+suffix)/"decoders"/(code+".json"), decoder)
    with engines(tag, engine, ev) as (backend, worker):
        for job in jobs:
            method, budget = job.split("/")
            n = int(budget)
            cells = select(len(names), method, panels, stages)
            if ready and method in ("ours", "plain", "shared"):
                committed = root()/method/tag/budget
                cells = [(k,j) for k,j in cells if (committed/f"stage-{k}.json").exists()]
            if tasks is not None:
                cells = [(k, j) for k, j in cells if j in tasks]
            require(cells, f"No requested cells for {job}")
            for k in sorted({a for a, _ in cells}):
                state, key = checkpoint(method, tag, n, k)
                dest = root()/"eval"/(engine+suffix)/method/tag/budget/f"stage-{k}"
                dest.mkdir(exist_ok=True, parents=True)
                with lock(dest/"worker.lock"), installed(backend, worker, state, method, depth) as folded:
                    for stage, j in cells:
                        if stage != k:
                            continue
                        task = names[j-1]
                        rows = dev[j-1]
                        src = dict(task=task, position=j, model=key, kind="primary", engine=engine,
                                   tag=tag, budget=n, method=method, k=k, depth=depth, decoder=code,
                                   cap=ev.EVAL_TOKENS[task], ids=digest([r["id"] for r in rows]))
                        proof = digest(src)
                        if not (dest/(task+".json")).exists():
                            log("generate", tag=tag, method=method, n=n, k=k, j=j, task=task, engine=engine)
                            torch.cuda.reset_peak_memory_stats()
                            tic = time.monotonic()
                            if worker is None:
                                items, extra = ev.generate(tag, backend, src, rows, dest, proof)
                            else:
                                items, extra = generate_vllm(backend, worker, rows, src["cap"])
                            extra.update(elapsed=time.monotonic()-tic, projection_sha256=folded,
                                         hardware=torch.cuda.get_device_name(), torch=str(torch.__version__),
                                         gpu=str(torch.cuda.get_device_properties(0).uuid),
                                         peak=torch.cuda.max_memory_allocated())
                            store_file(dest, src, rows, items, extra)
                        meta, items = (ev.verified(dest, src, rows, proof) if worker is None else
                                       verify_file(dest, src, rows))
                        require(folded == meta["projection_sha256"], "Projection digest mismatch")
                        if worker is not None:
                            check_vllm(meta, items, rows, backend.tokenizer)
                        grade(task, rows, items, meta["score"])
                        log("scored", tag=tag, method=method, n=n, k=k, j=j, task=task, engine=engine,
                            percentage=round(meta["score"]*100, 5), elapsed=round(meta["elapsed"], 2))
                del state


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("tag")
    parser.add_argument("engine", choices=["native", "vllm"])
    parser.add_argument("jobs", nargs="+", help="e.g. ours/64000 mixed/64000")
    parser.add_argument("--panels", nargs="+", default=["readouts"],
                        choices=["readouts", "matrix", "entry", "final", "study"])
    parser.add_argument("--stages", nargs="+", type=int)
    parser.add_argument("--tasks", nargs="+", type=int)
    parser.add_argument("--suffix", default="")
    parser.add_argument("--ready", action="store_true", help="Process currently committed stages only")
    run(**vars(parser.parse_args()))
