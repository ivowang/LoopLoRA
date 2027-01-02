"""Private CPU pass. Retain only ordered binary rewards for each audited prompt."""

import gzip
import json
import os
from contextlib import contextmanager

from experiments.order_scale.design import out, SEEDS, Run, path
from experiments.posttraining.common import sha
from .metrics import require
from .schema import DOM, MAIN
from .source import read, verify
from .repeated import draws, joint, CONTRASTS


def decode_flags(groups, replies):
    require(len(groups) == 12 and len(replies) == 96, "Incomplete sampling step")
    result = []
    for i, g in enumerate(groups):
        block = replies[8 * i : 8 * i + 8]
        require(
            all(
                x["uid"] == g["uid"]
                and type(x["sample"]) is int
                and x["sample"] == j
                and type(x["score"]) is bool
                and x["ids"]
                and x["end"] in ("length", "stop")
                for j, x in enumerate(block)
            ),
            "Invalid reward or draw order",
        )
        flags = tuple(x["score"] for x in block)
        require(
            sum(flags) == g["wins"]
            and sum(len(x["ids"]) for x in block) == g["tokens"]
            and sum(x["end"] == "length" for x in block) == g["limit"],
            "Answer group differs from audit",
        )
        result.append(flags)
    return result


@contextmanager
def namespace(root):
    original = os.environ["OS_ROOT"]
    os.environ["OS_ROOT"] = str(root)
    try:
        yield
    finally:
        os.environ["OS_ROOT"] = original


def rewards(r, proof):
    result = {d: {} for d in DOM}
    for step, row in enumerate(proof.rows, 1):
        groups = proof.groups[(step - 1) * 12 : step * 12]
        file = path(r, step, "replies")
        require(row["rollout"] == sha(file), "Rollout digest changed")
        with gzip.open(file, "rt") as stream:
            flags = decode_flags(groups, json.load(stream))
        for g, values in zip(groups, flags, strict=True):
            dest = result[g["domain"]]
            require(g["uid"] not in dest, "Repeated prompt")
            dest[g["uid"]] = values
    return result


def extract():
    root = out()
    pool = None
    reference = {}
    trials = {}
    cfg0 = None
    sessions = None
    for seed in SEEDS:
        for name in (*MAIN, "copy") if seed == 211 else MAIN:
            duplicate = name == "copy"
            r = Run(seed, "rl", "MCI" if duplicate else name)
            with namespace(root / "technical-repeat" if duplicate else root):
                proof = read(r)
                if pool is None:
                    pool = [dict(uid=g["uid"], domain=g["domain"]) for g in proof.groups]
                verify(r, proof, pool, None)
                cfg = proof.config
                for key in (
                    "code",
                    "corpus",
                    "model",
                    "verifier",
                    "warm",
                    "initial",
                    "settings",
                ):
                    field = (key, seed if key == "initial" else None)
                    value = cfg[key]
                    if key == "settings":
                        value = {
                            k: v
                            for k, v in value.items()
                            if k not in ("seed", "adapter_seed", "sampling_stream")
                        }
                    require(
                        reference.setdefault(field, value) == value, "Study settings differ"
                    )
                if seed == 211 and r.order == "MCI":
                    current = {q["session"] for q in proof.rows}
                    engine = json.loads((r.folder / "engine.json").read_bytes())
                    require(
                        proof.seal["engine"] == sha(r.folder / "engine.json")
                        and engine["device"] == "0",
                        "Different technical repeat device",
                    )
                    if duplicate:
                        require(
                            cfg0 == cfg and not (sessions & current),
                            "Unmatched technical repeat",
                        )
                    else:
                        cfg0 = cfg
                        sessions = current
                trials[seed, name] = rewards(r, proof)
    counts, cross = [], []
    for contrast in CONTRASTS:
        left, right = ("MCI", "copy") if contrast == "repeat" else contrast.split("-")
        seeds = SEEDS[:1] if contrast == "repeat" else SEEDS
        for domain in DOM:
            values = {}
            common = sorted(trials[211, "MCI"][domain])
            require(len(common) == 768, "Incomplete domain")
            for seed in seeds:
                x = trials[seed, left][domain]
                y = trials[seed, right][domain]
                require(sorted(x) == sorted(y) == common, "Mismatched prompt universe")
                values[seed] = [draws(x[i], y[i]) for i in common]
            group, pairs = joint(contrast, domain, values)
            counts.extend(group)
            cross.extend(pairs)
    return counts, cross
