"""TRACE provenance, aligned scoring and deterministic per-example records."""

import gzip
from importlib.metadata import version
import json
import math

from looplora.scoring import TRACE_EXACT_MATCH_TASKS, score_task
from ..audit import require
from ..common import (HERE, SNAPSHOT_SHA, WEIGHT_SHA, atomic, digest, environment, sha)
from .trace_data import CAPS, EXT, NATIVE_SHA, TRACE_SHA

SOURCES = ("trace_data.py", "trace_runtime.py", "trace_io.py")
STUDY = ("common.py", "model.py", "decode.py")
SHARED = ("backends.py", "training.py", "run.py", "fast_cache.py", "scoring.py", "data.py", "metrics.py")


def provenance(scripts):
    return dict(inputs=dict(archive=TRACE_SHA, native=NATIVE_SHA, weights=WEIGHT_SHA, model_code=SNAPSHOT_SHA),
                code={n: sha(HERE/n) for n in STUDY}, shared={n: sha(HERE.parents[1]/"looplora"/n) for n in SHARED},
                extension={n: sha(EXT/n) for n in (*SOURCES, *scripts)})


def runtime(*scripts):
    env = environment()
    env.update(provenance(scripts))
    env["packages"].update({k: version(k) for k in ("rouge", "sacrebleu")})
    check_runtime(env, *scripts)
    return env


def check_runtime(env, *scripts):
    require(all(env[k] == v for k, v in provenance(scripts).items()), "TRACE implementation drift")
    require(env["packages"]["rouge"] == "1.0.1" and env["packages"]["sacrebleu"] == "2.6.0",
            "TRACE metric dependency versions changed")


def identity(env):
    return {k: env[k] for k in ("inputs", "code", "shared", "python", "torch_version", "cuda", "packages")} | {
        "extension": {k: env["extension"][k] for k in SOURCES}}


def write_examples(path, examples):
    with atomic(path) as tmp:
        with tmp.open("wb") as f, gzip.GzipFile(filename="", mode="wb", fileobj=f, mtime=0) as out:
            for x in examples:
                out.write((json.dumps(x, ensure_ascii=False, separators=(",", ":"), allow_nan=False)+"\n").encode())
    return sha(path)


def read_examples(path):
    with gzip.open(path, mode="rt", encoding="utf-8") as fp:
        return [json.loads(x) for x in fp]


def metrics(task, results, refs=None):
    ids = [x["id"] for x in results]
    n = len(ids)
    cap = CAPS[task]
    require(n and len(set(ids)) == n and all(
        isinstance(x["prediction"], str) and type(x["tokens"]) is int and x["tokens"] > 0 and
        type(x["generated_tokens"]) is int and 0 < x["generated_tokens"] <= cap
        and 0 <= x["nll_sum"] < math.inf and (x["finish_reason"] == "stop" or
            (x["finish_reason"] == "length" and x["generated_tokens"] == cap)) for x in results),
        f"Invalid TRACE predictions for {task}")
    texts = [x["prediction"] for x in results]
    tokens = [x["tokens"] for x in results]
    point = dict(count=n, ids_sha256=digest(ids), tokens=sum(tokens), target_sizes_sha256=digest(tokens),
                 generated_tokens=sum(x["generated_tokens"] for x in results),
                 capped=sum(x["finish_reason"] == "length" for x in results), cap=cap,
                 trailing_newline=sum(s.endswith("\n") for s in texts), empty=texts.count(""),
                 nll=math.fsum(x["nll_sum"] for x in results)/sum(tokens))
    if refs is not None:
        require(ids == [x["id"] for x in refs], f"Unpaired test or dev IDs for {task}")
        point["score"] = point["trimmed"] = score_task(task, texts, refs)
        if task.casefold() in TRACE_EXACT_MATCH_TASKS:
            point["trimmed"] = score_task(task, [x.strip() for x in texts],
                                          [r | {"target": r["target"].strip()} for r in refs])
        require(all(0. <= point[k] <= 1. for k in ("score", "trimmed")), "Invalid score")
    return point
