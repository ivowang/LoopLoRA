"""仅在本地读取归档，按固定顺序核对开发题，再输出三个匿名联合频数表。"""

import gzip
import hashlib
import json
from collections import Counter
from contextlib import ExitStack
from zipfile import ZipFile

from .schema import (
    BUDGETS,
    FULL,
    JOINT,
    METHODS,
    PAIR,
    ROOT,
    TAG,
    TASKS,
    WINDOWS,
    indexed,
    require,
)

BASE = ROOT / "experiments/inflora_scaling"
MIXED = ROOT / "docs/motivation/archive/looplora/ouro-crg/report/records.zip"
REPLAY = ROOT / "experiments/peft_replication/diagnostics/ouro-crg-dynamic/comparison.csv"


def digest(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def decisions(rows, ids_sha256, size=256):
    ids = [r["id"] for r in rows]
    require(len(rows) == len(set(ids)) == size and digest(ids) == ids_sha256, "题目顺序或集合不同")
    flags = []
    for r in rows:
        correct, valid, stop = r["correct"], r["format_valid"], r["finish_reason"]
        require(
            type(correct) is bool
            and type(valid) is bool
            and (valid or not correct)
            and stop in ("stop", "length"),
            "判定或停止原因无效",
        )
        flags.append((int(correct), int(not valid), int(stop == "length")))
    return flags


def block(archive, stem):
    meta = json.loads(archive.read(stem + ".json"))
    data = archive.read(stem + ".jsonl.gz")
    require(
        hashlib.sha256(data).hexdigest() == meta.get("metrics", meta)["sha256"], f"回答压缩包摘要不同 {stem}"
    )
    return meta, [json.loads(line) for line in gzip.decompress(data).splitlines()]


def mixed(archive, budget, task, ids, control, replay):
    """原混合记录与原生重放共有字段的摘要相同。这里无需重新生成或解码。"""
    step = int(control["step"])
    stem = f"dev/mixed/{step:04}/{task}"
    meta, rows = block(archive, stem)
    src, metrics = meta["source"], meta["metrics"]
    key = digest(rows)
    changes = ("changed_correct", "changed_valid", "changed_text", "changed_length", "changed_reason")
    require(
        (src["arm"], src["kind"], src["examples"], src["step"], src["task"])
        == ("mixed", "dev", budget, step, task)
        and src["checkpoint"] == replay["model"] == control["model"]
        and key == replay["original"] == replay["native"]
        and all(int(replay[k]) == 0 for k in changes)
        and digest([r["prediction"] for r in rows]) == control["texts"]
        and ids == metrics["ids_sha256"] == control["ids"],
        f"混合对照不一致 {stem}",
    )
    flags = decisions(rows, ids)
    hits = sum(x[0] for x in flags)
    require(
        hits == metrics["correct"] == int(replay["native_correct"]) == int(replay["original_correct"])
        and 100 * hits / len(rows) == float(control["score"]),
        f"混合分数不一致 {stem}",
    )
    return flags


def serial(archive, folder, budget, k, task, ids, item):
    """逐份核验主评与重放，包括检查点、题目、原始逐题记录和已发布得分。"""
    method = "sequential_lora" if folder == "sequential_lora" else "inflora"
    prefix = f"{folder}/{TAG}/{budget}/eval/{item['step']:06}"
    require(
        (item["tag"], item["budget"], item["task"], item["metric"], item["rows"])
        == (TAG, budget, task, "pass@1", 256),
        f"串行记录的任务或范围不符 {prefix}",
    )
    for kind in ("primary", "replay"):
        stem = f"{prefix}/{kind}/{task}"
        meta, rows = block(archive, stem)
        src = meta["source"]
        require(
            (src["method"], src["tag"], src["kind"], src["budget"], src["k"], src["task"])
            == (method, TAG, kind, budget, k, task)
            and src["model"] == item["model"]
            and src["step"] == item["step"]
            and src["ids"] == ids == item["ids"]
            and digest(meta) == item[kind]
            and digest(rows) == meta["rows_sha256"] == item["responses"]
            and 100 * meta["score"] == item["score"],
            f"串行记录不一致 {stem}",
        )
    flags = decisions(rows, ids)
    require(100 * sum(x[0] for x in flags) / len(rows) == item["score"], f"串行分数不一致 {prefix}")
    return flags


def serial_runs(budget, ids):
    plain = json.loads((BASE / f"plain/evidence/{budget}.json").read_text())
    diag = json.loads((BASE / f"diagonal/evidence/{TAG}/{budget}.json").read_text())
    batches = {}
    with ExitStack() as stack:
        seq = stack.enter_context(ZipFile(BASE / f"plain/records/{budget}.zip"))
        inf = stack.enter_context(ZipFile(BASE / f"records/{TAG}/inflora-{budget}.zip"))
        early = stack.enter_context(ZipFile(BASE / f"diagonal/records/{TAG}/{budget}.zip"))
        extra = budget in (4000, 16000, 64000)
        if extra:
            recovered = stack.enter_context(ZipFile(BASE / f"extra/records/{TAG}/recovered-{budget}.zip"))
        for k, task in enumerate(TASKS, 1):
            stage = plain["stages"][k - 1]
            require(stage["k"] == k, "普通 LoRA 阶段次序不同")
            seen = TASKS[:k] if budget in FULL or k == 10 else [task]
            for t in seen:
                (item,) = (r for r in stage["scores"] if r["task"] == t)
                batches["plain", t, k] = serial(seq, "sequential_lora", budget, k, t, ids[t], item)

            # 五档完整记录在旧任务上还提供中间阶段。4k、16k、64k 来自原方案恢复的阶段。
            if budget in FULL or k == 10:
                use_extra = extra and k < 10
                home = BASE / "extra" if use_extra else BASE
                file = home / f"evidence/{TAG}/inflora-{budget}-{k:02}.json"
                point = json.loads(file.read_text())
                require(
                    point["training"] == diag["training"]
                    and point["k"] == k
                    and (k != 10 or point["model"] == diag["terminal"]),
                    f"InfLoRA 阶段不匹配 {budget} {k}",
                )
                archive, folder = (recovered, "recovered") if use_extra else (inf, "inflora")
                for t in seen:
                    (item,) = (r for r in point["scores"] if r["task"] == t)
                    if t == task:
                        ref = diag["scores"][k - 1]
                        require(
                            item["responses"] == ref["responses"] and item["model"] == ref["model"],
                            "InfLoRA 即时记录不一致",
                        )
                        if k < 10:
                            continue
                    batches["inflora", t, k] = serial(archive, folder, budget, k, t, ids[t], item)
            if k < 10:
                item = diag["scores"][k - 1]
                batches["inflora", task, k] = serial(early, "diagonal", budget, k, task, ids[task], item)
    return batches


def frequencies():
    """题目序号只在摘要核对后用于本地连接，保留联合状态频数。"""
    splits = indexed(
        ROOT / "docs/studies/peft-scaling-replication/splits.csv",
        lambda r: r["task"],
        lambda r: r["benchmark"] == "crg",
    )
    ids = {t: splits[t]["dev_ids_sha256"] for t in TASKS}
    controls = indexed(BASE / "controls/ouro-crg.csv", lambda r: (int(r["budget"]), r["task"]))
    replay = indexed(REPLAY, lambda r: (int(r["examples"]), r["task"]), lambda r: r["arm"] == "mixed")
    joint, windows, paths = [], [], []
    states = {}
    with ZipFile(MIXED) as archive:
        for b in BUDGETS:
            runs = serial_runs(b, ids)
            for pos, task in enumerate(TASKS, 1):
                m = mixed(archive, b, task, ids[task], controls[b, task], replay[b, task])
                for arm in METHODS:
                    states[arm, b, task] = [
                        (i[0], *f) for i, f in zip(runs[arm, task, pos], runs[arm, task, 10], strict=True)
                    ]
                    if b in FULL:
                        series = [runs[arm, task, j] for j in range(pos, 11)]
                        counts = Counter(
                            (mix[0], "".join(str(x[0]) for x in row))
                            for mix, *row in zip(m, *series, strict=True)
                        )
                        for (hit, path), n in sorted(counts.items()):
                            paths.append(dict(method=arm, budget=b, task=task, mixed=hit, path=path, count=n))
                cells = Counter(
                    (mix[0], *plain[:2], *inf[:2], *plain[2:], *inf[2:])
                    for mix, plain, inf in zip(
                        m, states["plain", b, task], states["inflora", b, task], strict=True
                    )
                )
                for cell, n in sorted(cells.items()):
                    joint.append(dict(budget=b, task=task, **dict(zip(JOINT, cell, strict=True)), count=n))
    for arm in METHODS:
        for left, right in WINDOWS:
            for task in TASKS:
                counts = Counter(
                    (*a[:2], *b[:2], *a[2:], *b[2:])
                    for a, b in zip(states[arm, left, task], states[arm, right, task], strict=True)
                )
                for cell, n in sorted(counts.items()):
                    windows.append(
                        dict(
                            method=arm,
                            left_budget=left,
                            right_budget=right,
                            task=task,
                            **dict(zip(PAIR, cell, strict=True)),
                            count=n,
                        )
                    )
    return dict(joint=joint, windows=windows, paths=paths)
