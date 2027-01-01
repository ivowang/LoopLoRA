"""One frozen MMLU-Pro diagnostic. Rotate content, never the displayed letters."""

import argparse
import fcntl
import os
from pathlib import Path
import re
import string
import time

from .common import data_root, root, digest, sha, write, load
from .fixed_decode import ENDS
from .records import read

SUITE = "mmlu_pro"
N = 12032
SIZES = (29219, 28712, 29048, 27011)


def assign(i):
    return (i // 512) % 4


def rotate(x, j):
    opts = x["options"]
    g, k = x["answer_index"], len(opts)
    if (
        not 3 <= k <= 10
        or not 0 <= j < k
        or not 0 <= g < k
        or x["answer"] != string.ascii_uppercase[g]
    ):
        raise ValueError("Invalid label or offset")
    i = (g + j) % k
    return dict(
        x,
        options=opts[-j:] + opts[:-j],
        answer_index=i,
        answer=string.ascii_uppercase[i],
    )


def screened_out(x):
    options = x["options"]
    if len({" ".join(s.casefold().split()) for s in options}) != len(options):
        return True
    return any(
        re.search(
            r"(?i)\b(?:above|below|former|latter|options?|choices?|first|last)\b", s
        )
        or re.search(r"\b[A-J]\b", s)
        for s in options
    )


def clean_rows(rows):
    return [dict(p=r["p"], allow=r["allow"]) for r in rows]


def decode_tokens(rows, tokens):
    return [r["allow"].index(t) for r, t in zip(rows, tokens, strict=True)]


def validate_slots(indices, sizes, slots):
    if len(slots) != max(sizes[i] for i in indices) or any(
        v != [i for i in indices if sizes[i] > j] for j, v in enumerate(slots)
    ):
        raise ValueError("Incomplete, reordered or overlapping rotations")


def source():
    rows = list(load(data_root() / "external" / (SUITE + ".jsonl")))
    if len(rows) != N or sum(len(x["options"]) for x in rows) != sum(SIZES):
        raise ValueError("Unexpected benchmark size")
    return rows


def controls():
    return read(root() / "diagnostics" / "numeric" / "observe-g0-1.json")["events"]


def receipt(shard):
    return root() / "mmlu-check" / f"shard-{shard}.json"


def primary(rows):
    from .evaluate import validate_draw, parse, ensure_weights
    from .formatting import table
    from .records import panel_scores

    sha_prompts = digest([[r["uid"], r["p"]] for r in rows])
    cpu = {row["point"]: row["qkv_sha"] for row in table("folded-weights")}
    config = []
    for point in ENDS:
        folder = root() / "eval" / point / "d4" / "external" / SUITE
        cfg = read(folder / "generated.json")["settings"]
        validate_draw(cfg, ensure_weights(*parse(point, "external", 4)), SUITE)
        if cfg["prompt_sha256"] != sha_prompts or (
            cfg["temperature"],
            cfg["length"],
            cfg["group"],
        ) != (0, 1, 1):
            raise ValueError("Unmatched original")
        ref, info = panel_scores(folder)
        for row, item in zip(rows, ref, strict=True):
            if (
                item["uid"] != row["uid"]
                or not 0 <= item["choice"] < len(row["allow"])
                or item["score"] != (item["choice"] == row["truth"]["answer"])
            ):
                raise ValueError("Original order, option or score changed")
        config.append(
            dict(
                point=point,
                settings=cfg,
                draw=info["draw_sha"],
                score=info["score_sha"],
                qkv=cpu[point],
            )
        )
    return config


def inputs(tok, raw):
    from .external import examples

    rows = list(examples(SUITE, tok, True))
    if len(rows) != N or len(set(r["uid"] for r in rows)) != N:
        raise ValueError("Wrong split or repeated ID")
    for r, x in zip(rows, raw, strict=True):
        if r["truth"]["answer"] != x["answer_index"] or len(set(r["allow"])) != len(
            x["options"]
        ):
            raise ValueError("Wrong options")
    return rows, primary(rows)


def make_panel(tok, raw, rows, config, shard):
    from .decode import prompt_ids
    from .external import choice

    indices = [i for i in range(N) if assign(i) == shard]
    sizes = [len(x["options"]) for x in raw]
    slots = []
    parts = []
    marks = []
    for j in range(10):
        active = [i for i in indices if sizes[i] > j]
        rotated = []
        for i in active:
            x, r = raw[i], rows[i]
            prompt, letters, gold = choice(rotate(x, j))
            if (
                letters != r["truth"]["options"]
                or (gold - j) % sizes[i] != r["truth"]["answer"]
            ):
                raise ValueError("Incorrect scoring map")
            p = prompt_ids(tok, prompt)
            if (j == 0 and p != r["p"]) or len(p) + 1 > 4096:
                raise ValueError("Original prompt mismatch or overflow")
            rotated.append(dict(uid=r["uid"], allow=r["allow"], p=p))
        slots.append(active)
        parts.append(rotated)
        marks.append(digest([[q["uid"], q["p"], q["allow"]] for q in rotated]))
    validate_slots(indices, sizes, slots)
    if sum(map(len, parts)) != SIZES[shard]:
        raise ValueError("Incorrect rotation count")
    settings = dict(
        engines=config,
        shard=shard,
        inputs=marks,
        code=sha(Path(__file__)),
        source=sha(data_root() / "external" / (SUITE + ".jsonl")),
    )
    return parts, slots, settings


def choose(decoder, part):
    tokens = []
    for start in range(0, len(part), 512):
        batch = clean_rows(part[start : start + 512])
        replies = decoder.choose(batch)
        for x, y in zip(batch, replies, strict=True):
            if (
                y["end"] != "choice"
                or len(y["ids"]) != 1
                or y["ids"][0] not in x["allow"]
            ):
                raise ValueError("Invalid selection")
            tokens.append(y["ids"][0])
    return tokens


def draw(shard):
    from .common import verified_corpus
    from .decode_check import installed, tensor_sha
    from .decode import Decoder
    from .numeric_control import restrict
    from .numeric_report import verify_events
    from .policy import Policy
    from .evaluate import parse
    from .train import read_state, checkpoint, fingerprint
    from torch._inductor.runtime.triton_heuristics import CachingAutotuner

    path = receipt(shard)
    if os.environ["CUDA_VISIBLE_DEVICES"] != str(shard):
        raise ValueError("Use assigned GPU")
    for env in ("VLLM_CACHE_ROOT", "TRITON_CACHE_DIR", "TORCHINDUCTOR_CACHE_DIR"):
        if (
            not Path(os.environ[env])
            .resolve()
            .is_relative_to(path.parent.resolve() / "cache" / str(shard))
        ):
            raise ValueError("Use a private cache")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.with_suffix(".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if path.exists():
            raise FileExistsError("Control already complete")
        verified_corpus()
        ref = controls()
        with restrict(CachingAutotuner, ref, 0) as events:
            dec = Decoder(depth=4, memory=0.72, parallel=64, window=4096)
            verify_events(events, ref, 0)
            raw = source()
            rows, config = inputs(dec.tok, raw)
            parts, _, cfg = make_panel(dec.tok, raw, rows, config, shard)
            policy = Policy(
                os.environ["BASE_MODEL"],
                warm=read_state(checkpoint("warm", 96)),
                seed=102,
            )
            panels = []
            for item in config:
                point = item["point"]
                arm, t = parse(point, "external", 4)
                if t:
                    policy.restore(read_state(checkpoint(arm, t)))
                    if (
                        fingerprint(policy)
                        != read(root() / "runs" / arm / "steps" / f"{t:03d}.json")[
                            "adapter"
                        ]
                    ):
                        raise ValueError("Wrong adapter")
                dec.update(policy)
                qkv = tensor_sha(policy.effective)
                if qkv != item["qkv"] or dec.llm.apply_model(installed) != [qkv]:
                    raise ValueError("Incorrect QKV")
                tokens = []
                elapsed = []
                for j, part in enumerate(parts):
                    start = time.perf_counter()
                    tokens.append(choose(dec, part))
                    elapsed.append(time.perf_counter() - start)
                    print(shard, point, j, len(part), round(elapsed[-1], 2), flush=True)
                if dec.llm.apply_model(installed) != [qkv]:
                    raise ValueError("Weights changed")
                panels.append(
                    dict(point=point, qkv=qkv, tokens=tokens, elapsed=elapsed)
                )
        data = dict(
            device=os.environ["CUDA_VISIBLE_DEVICES"],
            settings=cfg,
            panels=panels,
            events=events,
        )
        write(path, dict(data=data, sha=digest(data)))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("shard", choices=range(4), type=int)
    draw(**vars(ap.parse_args()))
