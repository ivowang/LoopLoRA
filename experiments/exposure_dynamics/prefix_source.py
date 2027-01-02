"""Audit the 45 proper mixed prefixes and five full-task comparators, by item ID."""

from collections import Counter
from hashlib import sha256
import json
from zipfile import ZipFile

from .schema import FULL, TAG, TASKS, METHODS, MOTIVATION, ROOT, indexed, require
from .source import BASE, MIXED, REPLAY, block, digest, decisions, serial_runs, mixed


def verify_record(source, step, b, k, ref):
    require(
        (source["tag"], source["method"], source["budget"], source["k"]) == (TAG, "lora", b, k)
        and source["examples"] == k * b // 10 == int(ref["examples"])
        and source["step"] * 16 == source["examples"] == step["examples"]
        and source["step"] == step["step"] == int(ref["steps"])
        and source["model"] == step["model"] == ref["mixed_model"]
        and source["training"] == step["signature"]
        and source["tokens"] == step["tokens"] == int(ref["target_tokens"]),
        "Changed prefix checkpoint",
    )


def prefix_scores(b, k, ids, refs):
    base, scope = (BASE / "extra", "extra-lora") if b <= 64000 else (BASE, "prefix-lora")
    stage = json.loads((base / f"evidence/{TAG}/lora-{b}-{k:02d}.json").read_bytes())
    key = f"{scope}/{TAG}/{k:02d}"
    number = f"{stage['step']:06d}"
    result = {}
    with ZipFile(base / f"records/{TAG}/lora-{k:02d}.zip") as z:
        raw = z.read(f"{key}/records/{number}.json")
        require(sha256(raw).hexdigest() == stage["record"], "Training record digest changed")
        rec = json.loads(raw)
        for t in TASKS[:k]:
            ref = refs[b, k, t]
            verify_record(stage, rec, b, k, ref)
            (item,) = [r for r in stage["scores"] if r["task"] == t]
            require(
                item["metric"] == "pass@1"
                and item["rows"] == 256
                and item["model"] == stage["model"],
                "Different readout",
            )
            for kind in ("primary", "replay"):
                meta, rows = block(z, f"{key}/eval/{number}/{kind}/{t}")
                source = meta["source"]
                require(
                    all(
                        source[field] == stage[field]
                        for field in (
                            "tag",
                            "method",
                            "budget",
                            "k",
                            "model",
                            "examples",
                            "tokens",
                            "step",
                            "decoder",
                        )
                    )
                    and source["training_record"] == stage["record"]
                    and source["kind"] == kind
                    and source["task"] == t
                    and source["ids"] == ids[t] == item["ids"]
                    and digest(meta) == item[kind]
                    and digest(rows) == meta["rows_sha256"] == item["responses"]
                    and 100 * meta["score"] == item["score"] == float(ref["mixed"]),
                    "Mixed evaluation identity changed",
                )
            flags = decisions(rows, ids[t])
            require(
                100 * sum(x[0] for x in flags) / 256 == item["score"], "Mixed score mismatch"
            )
            result[t] = flags
    return result


def histories():
    splits = indexed(
        ROOT / "docs/studies/peft-scaling-replication/splits.csv",
        lambda r: r["task"],
        lambda r: r["benchmark"] == "crg",
    )
    ids = {t: splits[t]["dev_ids_sha256"] for t in TASKS}
    controls = indexed(BASE / "controls/ouro-crg.csv", lambda r: (int(r["budget"]), r["task"]))
    replay = indexed(
        REPLAY, lambda r: (int(r["examples"]), r["task"]), lambda r: r["arm"] == "mixed"
    )
    refs = indexed(
        MOTIVATION / "tasks.csv",
        lambda r: (int(r["budget"]), int(r["k"]), r["task"]),
        lambda r: int(r["budget"]) in FULL and r["seen"] == "1",
    )
    output = []
    triples = []
    with ZipFile(MIXED) as archive:
        for b in FULL:
            runs = serial_runs(b, ids)
            prefix = {k: prefix_scores(b, k, ids, refs) for k in range(1, 10)}
            prefix[10] = {
                t: mixed(archive, b, t, ids[t], controls[b, t], replay[b, t]) for t in TASKS
            }
            for i, t in enumerate(TASKS, 1):
                cells = Counter(
                    (
                        runs["plain", t, i][j][0],
                        runs["inflora", t, i][j][0],
                        prefix[i][t][j][0],
                        runs["plain", t, 10][j][0],
                        runs["inflora", t, 10][j][0],
                        prefix[10][t][j][0],
                    )
                    for j in range(256)
                )
                for (a, b0, c, x, y, z), n in sorted(cells.items()):
                    triples.append(
                        dict(
                            budget=b,
                            task=t,
                            plain_first=a,
                            inflora_first=b0,
                            mixed_first=c,
                            plain_last=x,
                            inflora_last=y,
                            mixed_last=z,
                            count=n,
                        )
                    )
                for arm in METHODS:

                    def path(j):
                        s = "".join(str(runs[arm, t, k][j][0]) for k in range(i, 11))
                        m = "".join(str(prefix[k][t][j][0]) for k in range(i, 11))
                        return s, m

                    for (s, m), n in sorted(Counter(path(j) for j in range(256)).items()):
                        output.append(
                            dict(method=arm, budget=b, task=t, serial=s, mixed=m, count=n)
                        )
    return output, triples
