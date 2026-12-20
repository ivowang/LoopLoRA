"""Verify CPU replay, compare the same old cases across paths and write a separate sensitivity table."""

from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from . import aggregate, facts, reading as r, tables
from .present import fmt, table
from .schema import ARMS, EXPORT, GROUPS

COUNT = 4
NAMES = dict(full="原面板", subset="原部署同题", rounded="CPU 重折", delta="CPU 原位移", fixed="CPU 固定专家")


def modes(depth):
    if depth not in (3, 4):
        raise ValueError("Unknown native depth.")
    return tuple(NAMES) if depth == 3 else tuple(NAMES)[:-1]


def measured(rows, depth):
    keys = ["all", *(f"t{j + 1}" for j in range(depth))]
    if set(rows) != set(keys):
        raise ValueError("Missing or extra single-call observation.")
    values = np.asarray([rows[k] for k in keys], dtype=float)
    if values.shape != (depth + 1, COUNT) or not np.isfinite(values).all() or values.min() < -1.0e-11:
        raise ValueError("Unexpected per-question CPU panel.")
    y = values.mean(1)
    return dict(
        together=float(y[0]),
        single=float(y[1:].sum()),
        difference=float(y[0] - y[1:].sum()),
        **{k: float(v) for k, v in zip(keys[1:], y[1:], strict=True)},
    )


def deployed(cell, count=None):
    """Original K, signs and finite-step L, all over precisely the same question rows."""

    def mean(tag):
        return float(cell.kl[tag][:count].mean())

    joint = mean("raw")
    single = {f"t{t + 1}": mean(f"raw.t{t + 1}") for t in range(cell.depth)}
    separate = sum(single.values())
    signed = float(np.mean([mean(tag) for tag in aggregate.sign_patterns(cell.depth)]))
    matrix = cell.K["raw"][:count].mean(0)
    local = 0.5 * (matrix.sum() - np.trace(matrix))
    r.require_equal((joint - signed) + (signed - separate), joint - separate)
    return dict(
        together=joint,
        single=separate,
        difference=joint - separate,
        **single,
        local=float(local),
        signed=signed,
        together_minus_signed=joint - signed,
        signed_minus_single=signed - separate,
    )


def export(group):
    """Use the original tokenizer and bindings. No model weights or text in the exported packet."""
    import torch
    from transformers import AutoTokenizer
    from looplora.backends import model_snapshot
    from . import inputs as inp, updates as op, precision as proto

    model, bench = group.split("-")
    folder = inp.ROOT / "verified" / group
    audit = inp.read(folder / "receipt.json")
    verified = inp.read(folder / "records.json")
    if inp.digest(verified) != audit["manifest"] or inp.order(model, bench) != audit["order"]:
        raise ValueError("Different audited panels.")
    packet = dict(group=group, source=audit["manifest"], cells=[])
    expected = {f"{i:02}-{arm}.json" for i in range(1, len(audit["order"])) for arm in ARMS}
    base = inp.ROOT / "precision" / group
    if {p.name for p in base.glob("*.json")} != expected:
        raise ValueError("Expected the complete CPU precision inventory.")
    path = model_snapshot(model, inp.config(model, bench).cache_dir)
    tokenizer = AutoTokenizer.from_pretrained(str(path), local_files_only=True, trust_remote_code=True)
    arrays = {}
    for i, task in enumerate(audit["order"][:-1], 1):
        examples, tokens = map(proto.select, inp.panel(model, bench, task, tokenizer))
        ids = [x["id"] for x in examples]
        for arm in ARMS:
            pair = op.Pair(model, bench, i, i + 1, arm)
            filename = proto.destination(model, bench, i, arm)
            doc = inp.read(filename)
            data = doc["data"]
            proof = {} if model == "ouro" else dict(weights=audit["fp32"]["weights"])
            identity = proto.identity(pair, ids, tokens, proof)
            identity["threads"] = 20 if model == "ouro" else 24
            if (
                doc["identity"] != identity
                or inp.digest(data) != doc["sha256"]
                or proto.COUNT != COUNT
                or data["lengths"] != [len(a) for _, a in tokens]
                or identity["torch"] != str(torch.__version__)
            ):
                raise ValueError("Different CPU replay or question subset.")
            for marker, ref in identity["references"].items():
                target = proto.ev.directory(pair) / f"{marker}.json"
                if ref != verified[str(target.relative_to(inp.ROOT))]:
                    raise ValueError("Numerical comparison bound to another deployment.")
            if set(data["rows"]) != set(modes(pair.depth)[2:]):
                raise ValueError("Unexpected routing conditions.")
            for code, result in data["rows"].items():
                measured(result, pair.depth)
                for mask, row in result.items():
                    arrays[f"{i}/{arm}/{code}/{mask}"] = np.array(row, dtype=np.float64)
            packet["cells"].append(
                dict(
                    identity=identity,
                    seconds=doc["seconds"],
                    data={k: v for k, v in data.items() if k != "rows"},
                    receipt=inp.sha(filename),
                    digest=doc["sha256"],
                )
            )
    out = EXPORT / group / "precision.npz"
    digest = facts.pack(out, packet, arrays)
    out.with_suffix(".sha256").write_text(digest + "\n")
    print(group, len(packet["cells"]), len(arrays), digest)


def compare(name, study, cells, packet, arrays):
    audit = study["audit"]
    if packet["group"] != name or packet["source"] != audit["manifest"]:
        raise ValueError("Different precision packet.")
    expected = {(i, arm) for i in range(1, len(audit["order"])) for arm in ARMS}
    switches, seen, keys, questions = [], {}, set(), {}
    meta = []
    for doc in packet["cells"]:
        identity = doc["identity"]
        pair = identity["pair"]
        i, arm = pair["i"], pair["arm"]
        if (i, arm) not in expected or (i, arm) in seen:
            raise ValueError("Unexpected or repeated method and task.")
        seen[i, arm] = doc["receipt"]
        c = cells[i, i + 1, arm]
        d = c.depth
        group = doc["data"]
        if (
            identity["n"] != COUNT
            or any(getattr(c, k) != v for k, v in pair.items())
            or group["lengths"] != [int(n) for n in group["lengths"]]
            or len(group["lengths"]) != COUNT
            or min(group["lengths"]) <= 0
            or doc["seconds"] <= 0
        ):
            raise ValueError("Mismatched native checkpoint or CPU inputs.")
        for k in ("ids", "inputs"):
            if questions.setdefault((i, k), identity[k]) != identity[k]:
                raise ValueError("Different CPU questions across arms.")
        distances = np.array([group["deployed"], group["reconstructed"]], dtype=float)
        if (
            distances.shape != (2, 48 if d == 4 else 24)
            or distances.min() <= 0
            or not np.isfinite(distances).all()
        ):
            raise ValueError("Invalid Q/V energy check.")
        for value in (c.precision["raw"]["retained"], c.precision["zero"]["change"]):
            r.require_equal(distances[0].sum(), value)
        r.require_equal(group["max_distance_error"], np.max(np.abs(distances[1] / distances[0] - 1.0)))
        obs = dict(full=deployed(c), subset=deployed(c, COUNT))
        reconstructed = {}
        for code in modes(d)[2:]:
            raw = {}
            for mask in ("all", *(f"t{n + 1}" for n in range(d))):
                key = f"{i}/{arm}/{code}/{mask}"
                keys.add(key)
                raw[mask] = arrays[key].tolist()
            obs[code] = measured(raw, d)
            reconstructed[code] = raw
        source = json.dumps(group | dict(rows=reconstructed), sort_keys=True, separators=(",", ":"))
        if sha256(source.encode()).hexdigest() != doc["digest"]:
            raise ValueError("CPU scores do not match their original receipt.")
        ref = tables.ref(c) | dict(arm=arm)
        previous = None
        for code, value in obs.items():
            delta = value["difference"]
            row = ref | dict(
                mode=code, n=len(c.kl["raw"]) if code == "full" else COUNT, **value, positive=delta > 0
            )
            if previous is not None:
                row.update(
                    reference=previous,
                    shift=delta - obs[previous]["difference"],
                    sign_change=int(np.sign(delta) != np.sign(obs[previous]["difference"])),
                )
            switches.append(row)
            previous = code
        meta.append(
            ref
            | dict(
                questions=identity["ids"],
                inputs=identity["inputs"],
                position_count=sum(group["lengths"]),
                padded=group["padded"],
                seconds=doc["seconds"],
                distance_error=group["max_distance_error"],
                receipt=doc["receipt"],
                **{key: group[key] for key in ("start", "rounded", "delta", "ref")},
            )
        )
    if set(seen) != expected or keys != set(arrays):
        raise ValueError("Incomplete measurements or extra numerical entries.")
    return switches, meta


def summarize(rows, depth, n):
    output = []
    for arm in ARMS:
        for mode in modes(depth):
            group = [z for z in rows if z["arm"] == arm and z["mode"] == mode]
            if sorted(z["i"] for z in group) != list(range(1, n + 1)):
                raise ValueError("Unpaired precision summary.")
            info = dict(arm=arm, mode=mode, n=n, positive=sum(z["positive"] for z in group))
            for metric in (
                "together",
                "single",
                "difference",
                "local",
                "signed",
                "together_minus_signed",
                "signed_minus_single",
                "shift",
            ):
                if metric in group[0]:
                    info[metric] = float(np.mean([x[metric] for x in group]))
            if "shift" in info:
                info.update(reference=group[0]["reference"], sign_change=sum(x["sign_change"] for x in group))
            r.require_equal(info["together"] - info["single"], info["difference"])
            output.append(info)
    return output


def write(group, root=EXPORT, out=tables.OUT):
    study, cells = facts.load_group(group, root)
    path = Path(root) / group / "precision.npz"
    digest = path.with_suffix(".sha256").read_text().strip()
    packet, arrays = facts.unpack(path, digest)
    rows, meta = compare(group, study, cells, packet, arrays)
    n = len(study["audit"]["order"]) - 1
    macro = summarize(rows, study["audit"]["depth"], n)
    folder = Path(out) / "precision" / group
    folder.mkdir(parents=True, exist_ok=True)
    for name, items in dict(switches=rows, summary=macro, checks=meta).items():
        tables.save_csv(folder / (name + ".csv"), items)
    verification = dict(
        group=group,
        source=packet["source"],
        packet=digest,
        cells=len(meta),
        inputs=COUNT * len(meta),
        queries=COUNT * n,
        paths=len(rows),
        max_distance_error=max(x["distance_error"] for x in meta),
        measurements=sum(len(x) for x in arrays.values()),
    )
    (folder / "verification.json").write_text(json.dumps(verification, indent=2, sort_keys=True) + "\n")
    return verification


def proof(panel):
    import csv

    path = panel.path.parent / "precision" / panel.name
    info = json.loads((path / "verification.json").read_bytes())
    k = panel.n * len(ARMS)
    if (
        info["group"] != panel.name
        or info["source"] != panel.audit["manifest"]
        or info["cells"] != k
        or info["inputs"] != COUNT * k
        or info["paths"] != len(modes(panel.depth)) * k
        or info["measurements"] != (panel.depth + 1) * COUNT * k * (len(modes(panel.depth)) - 2)
    ):
        raise ValueError("Mismatched CPU verification.")
    with (path / "summary.csv").open() as f:
        macro = list(csv.DictReader(f))
    with (path / "switches.csv").open() as f:
        rows = list(csv.DictReader(f))
    with (path / "checks.csv").open() as f:
        evidence = list(csv.DictReader(f))
    if len(macro) != len(ARMS) * len(modes(panel.depth)) or len(rows) != info["paths"] or len(evidence) != k:
        raise ValueError("Incomplete CPU release.")
    for i in range(1, panel.n + 1):
        checks = r.select(evidence, i=i)
        if {v["arm"] for v in checks} != set(ARMS) or len({v["questions"] for v in checks}) != 1:
            raise ValueError("Inconsistent CPU comparison.")
    for row in macro:
        pieces = r.select(rows, mode=row["mode"], arm=row["arm"])
        if sorted(int(x["i"]) for x in pieces) != list(range(1, panel.n + 1)):
            raise ValueError("Different precision switches.")
        for field in ("together", "single", "difference"):
            r.require_equal(row[field], np.mean(r.defined(pieces, field)))
        if sum(x > 0 for x in r.defined(pieces, "difference")) != int(row["positive"]):
            raise ValueError("Wrong count of positive gaps.")
        if row["mode"] == "full":
            base = panel.get("cross", arm=row["arm"], label="raw")
            for k, v in (
                ("together", "L"),
                ("single", "separate"),
                ("signed", "signed"),
                ("difference", "excess"),
            ):
                r.require_equal(row[k], base[v])
            r.require_equal(row["local"], float(base["X"]) / 2)
    return info, macro


def present(panels, out=tables.OUT):
    page = [
        "# 完整步长对计算路径的敏感性",
        "[总览](overview.md) · [跨轮分解](cross-calls.md) · [协议与复算](../README.md)",
        "以下检查在得到完整步长的正负号结果后增加。六种轨迹保留各自原生的旧检查点和更新。在同一组旧题上测量全轮更新后的 KL，记作 $L_+$。只在第 $t$ 次调用使用更新后的 Q/V 投影，测得 $L_t$。差值 $\\Delta=L_+-\\sum_t L_t$ 的正负表示全轮 KL 高于或低于各轮 KL 之和。单位为 nat。",
        "原面板使用全部旧题。其余列对每项任务取同一组四题，顺序由原面板的哈希排序固定，评测完整答案位置。各表方括号内为差值为正的切换数。均值先在各次切换内按题平均，再对切换等权。",
        "CPU 重折使用 BF16 底座重建两端投影，再把模型提升到 FP32 执行。CPU 原位移在相同旧点加合并舍入前的位移。仅 Inkling 另存固定专家结果，锁定锚点选择的专家索引，重新计算其权重。",
        "原面板到同题子集只改变入选题目。同题部署到 CPU 重折同时改变算子、设备、分批与精度。CPU 重折到原位移固定了旧锚，改变两端之差。原位移到固定专家只改变是否重新选择专家。CPU 未复算局部导数。四题子集用于数值核查。",
    ]
    for panel in panels:
        info, macro = proof(panel)
        p = "precision/" + panel.name + "/"
        page += [
            f"## {panel.title}",
            f"[逐切换]({p}switches.csv) · [方法均值]({p}summary.csv) · [数值校验]({p}checks.csv) · [记录摘要]({p}verification.json)",
            f"共 {panel.n} 次切换，{info['queries']} 道旧题。六条轨迹共 {info['cells']} 组 CPU 复算。旧新端点的逐投影平方距离与原部署记录的最大相对差为 {info['max_distance_error']:.3g}。距离相同不能保证投影逐元素相同。",
        ]
        data = []
        for arm in ARMS:
            row = [r.METHODS[arm]]
            for code in modes(panel.depth):
                entry = r.one(macro, arm=arm, mode=code)
                row.append(f"{fmt(entry['difference'], 6)} [{entry['positive']}/{panel.n}]")
            data.append(row)
        page.append(table(["方法", *(NAMES[m] + " Δ" for m in modes(panel.depth))], data))
        page.append("下表逐列对相邻的计算方式作差，方括号内列出符号变化次数。")
        data = []
        for arm in ARMS:
            row = [r.METHODS[arm]]
            for code in modes(panel.depth)[1:]:
                entry = r.one(macro, arm=arm, mode=code)
                row.append(f"{fmt(entry['shift'], 6)} [{entry['sign_change']}/{panel.n}]")
            data.append(row)
        path = modes(panel.depth)
        page.append(table(["方法", *(NAMES[j] + " − " + NAMES[i] for i, j in zip(path, path[1:]))], data))
        page.append(
            "对全部旧题，按实测正负号组合的平均 KL 分拆 Δ。两个差值之和等于 Δ。局部二阶近似下，第一项对应 X/2，第二项为零。"
        )
        data = []
        for arm in ARMS:
            base = r.one(macro, arm=arm, mode="full")
            sub = r.one(macro, arm=arm, mode="subset")
            data.append(
                [
                    r.METHODS[arm],
                    fmt(base["local"], 6),
                    fmt(sub["local"], 6),
                    fmt(base["together_minus_signed"], 6),
                    fmt(base["signed_minus_single"], 6),
                    fmt(base["difference"], 6),
                ]
            )
        page.append(
            table(["方法", "全样本 X/2", "四题 X/2", "全轮减符号均值", "符号均值减单轮和", "全样本 Δ"], data)
        )
    (Path(out) / "precision.md").write_text("\n\n".join(page) + "\n", encoding="utf8")


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("export", "summary", "present"))
    parser.add_argument("group", choices=GROUPS, nargs="?")
    parser.add_argument("--root", type=Path, default=EXPORT)
    parser.add_argument("--out", type=Path, default=tables.OUT)
    args = parser.parse_args()
    if args.action == "present":
        if args.group:
            parser.error("Present requires all four groups.")
        present(r.load(args.out), args.out)
    elif not args.group:
        parser.error("Specify the model and benchmark group.")
    elif args.action == "export":
        export(args.group)
    else:
        print(write(args.group, root=args.root, out=args.out))
