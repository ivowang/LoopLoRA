"""Compare historical O-LoRA input spaces with old-task sensitivity on the same six updates."""

from argparse import ArgumentParser
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from . import facts, ordering, reading as r, tables
from .present import table
from .schema import ARMS, BASE, EXPORT, GROUPS

REFERENCE = "o-lora"
SOURCES = ARMS[4:]
OTHERS = ARMS[:4]


def spaces(history, rank=8):
    """Put the latest rows first so one QR supplies two nested orthonormal bases."""
    if not history or rank < 1 or any(a.ndim != 2 or a.shape != history[0].shape
                                     or a.shape[0] != rank for a in history):
        raise ValueError("Expected a fixed positive rank for all previous tasks.")
    rows = np.concatenate(history[::-1], axis=0).astype(np.float64)
    if len(rows) > rows.shape[1] or not np.isfinite(rows).all():
        raise ValueError("Unsupported history.")
    q, u = np.linalg.qr(rows.T, mode="reduced")
    if (np.linalg.svd(u, compute_uv=False).min() < 1.e-9
            or not np.allclose(q.T @ q, np.eye(len(rows)), rtol=0., atol=1.e-10)):
        raise ValueError("Historical factors are not full row rank.")
    return q[:, :rank], q


def fractions(projected, energy, scales):
    """Share of total matched energy inside each of the two input spaces."""
    z, u = np.asarray(projected), np.asarray(energy)
    if (u.ndim != 1 or z.shape != (len(u), 2) or np.any(u <= 0) or np.any(z[:, 0] > z[:, 1] + 1.e-10*u)
            or np.any(z[:, 1] > (1+1.e-10)*u)):
        raise ValueError("Inconsistent projections onto nested spaces.")
    budget = ordering.total(u, scales)
    return [ordering.total(t, scales)/budget for t in z.T]


def counts(rows, key, others=OTHERS, sources=SOURCES):
    """For each switch count smaller, tied and larger, with the same tolerance as ordering."""
    if (not rows or not others or not sources or len(set(others)) != len(others)
            or len(set(sources)) != len(sources) or set(sources) & set(others)
            or not (set(others) | set(sources)) <= set(ARMS)):
        raise ValueError("Expected two disjoint sets of methods.")
    pairs = defaultdict(dict)
    for z in rows:
        switch = pairs[z["group"], z["i"]]
        if z["arm"] in switch or not np.isfinite(float(z[key])):
            raise ValueError("Duplicate method or invalid value.")
        switch[z["arm"]] = float(z[key])
    result = [0, 0, 0]
    for switch in pairs.values():
        if set(switch) != set(ARMS):
            raise ValueError("Expected six methods per switch.")
        for a in sources:
            for b in others:
                x, y = switch[a], switch[b]
                tie = abs(x-y) <= 1.e-10 * max(abs(x), abs(y))
                result[1 if tie else (0 if x < y else 2)] += 1
    return tuple(result)


def export(name):
    import torch
    from . import inputs, transfer, updates

    torch.set_num_threads(1)
    folder = EXPORT / name
    study, moved, source = ordering.load_sources(folder)
    model, bench = name.split("-")
    if (inputs.read(inputs.ROOT / "verified" / name / "receipt.json") != study["audit"]
            or tuple(inputs.ARMS) != ARMS or updates.Q != 8):
        raise ValueError("Expect audited rank-eight transfers.")
    arrays = {}
    for i, (geo, c) in enumerate(zip(study["geometry"], moved["cells"], strict=True), 1):
        cases = transfer.pairs(model, bench, i)
        teacher = cases[REFERENCE]
        plans = transfer.budgets(cases)
        if (i != c["i"] or c["tasks"] != list(teacher.tasks) or geo["signatures"] != c["config"]["trajectories"]
                or any(p.signature() != geo["signatures"][arm] or p.keys != teacher.keys
                       or plans[arm]["layer"] != c["rows"][arm+".layer"]["plan"] for arm, p in cases.items())):
            raise ValueError("Different weights or projection budgets.")
        data = np.empty((len(ARMS), len(teacher.keys), 2))
        for j, key in enumerate(teacher.keys):
            factors = [z["a"].numpy() for z in teacher.old[key]["all"]["branches"]]
            if len(factors) != i:
                raise ValueError("Unexpected number of historical branches.")
            latest, full = spaces(factors)
            for n, arm in enumerate(ARMS):
                a, b = (x.numpy() for x in cases[arm].delta[key])
                # The first eight columns are the most recent task's subspace.
                inside = np.square(b @ (a @ full)).sum(axis=0)
                data[n, j] = inside[:latest.shape[1]].sum(), inside.sum()
        arrays[str(i)] = data
        print(name, i, data.shape, flush=True)
    digest = facts.pack(folder/"history.npz", source | dict(implementation=inputs.sha(Path(__file__))), arrays)
    (folder/"history.sha256").write_text(digest+"\n")


def summary(name, root=EXPORT, out=r.OUT):
    from .replication_report import load_tables

    folder = root / name
    study, moved, source = ordering.load_sources(folder)
    digest = (folder / "history.sha256").read_text().strip()
    meta, arrays = facts.unpack(folder / "history.npz", digest)
    panel = r.Panel(name, out)
    info, _ = ordering.proof(panel)
    if (any(meta[key] != val for key, val in source.items()) or info["study"] != source["study"]
            or panel.transfer["packet"] != source["transfer"] or len(arrays) != panel.n):
        raise ValueError("Mismatch between input responses and transfers.")
    sizes = dict(responses=panel.n*len(ARMS)*3,
                 switches=panel.n*3*len(ordering.POOLS)*len(ordering.METRICS)*len(ordering.DIRECTIONS))
    scores = load_tables(out / "ordering" / name, info | dict(tables=sizes))["responses"]
    results = []
    for i, (geo, cell) in enumerate(zip(study["geometry"], moved["cells"], strict=True), 1):
        raw = arrays[str(i)]
        if (cell["i"] != i or cell["config"]["trajectories"] != geo["signatures"]
                or cell["tasks"] != panel.order[i-1:i+1] or raw.shape[0] != len(ARMS)
                or (i == 1 and not np.array_equal(raw[:, :, 0], raw[:, :, 1]))):
            raise ValueError("Wrong switch or history.")
        for j, arm in enumerate(ARMS):
            u = cell["rows"][arm + ".natural"]["plan"]["blocks"]
            plan = cell["rows"][arm + ".layer"]["plan"]
            r.require_equal(ordering.total(u, plan["scale"]), plan["energy"])
            a, b = fractions(raw[j], u, plan["scale"])
            src = r.one(scores, i=i, arm=arm, mode="layer")
            base = panel.get("adjacent_test", i=i, arm=arm)
            r.require_equal(np.sum(u), base["U"])
            vals = {k: float(src[k]) for k in ("L", "loss", "old", "new", "activation", "joint", "tied")}
            results.append(dict(group=name, i=i, old_task=cell["tasks"][0], new_task=cell["tasks"][1],
                                arm=arm, reference=REFERENCE, history_rank=8*i, recent=a, history=b,
                                anchor_recent=float(src["own"])/float(plan["energy"]), native_L=float(base["L"]),
                                native_U=float(base["U"]), per_energy=float(base["S"])/float(base["U"]), **vals))
    dest = out / "history" / name
    dest.mkdir(parents=True, exist_ok=True)
    path = dest / "responses.csv"
    tables.save_csv(path, results)
    receipt = meta | dict(packet=digest, scores=info["scores"], ordering=info["packet"],
                          sha256={"responses": sha256(path.read_bytes()).hexdigest()})
    (dest/"verification.json").write_text(json.dumps(receipt, sort_keys=True, indent=2)+"\n")
    print(name, "history", len(results))
    return results


def proof(panel):
    from .replication_report import load_tables

    folder = panel.path.parent / "history" / panel.name
    meta = json.loads((folder / "verification.json").read_bytes())
    src, _ = ordering.proof(panel)
    if (any(meta[k] != src[k] for k in ("study", "transfer", "group", "arms", "directions", "scores"))
            or meta["ordering"] != src["packet"]):
        raise ValueError("Unexpected sources for the historical subspace check.")
    rows = load_tables(folder, meta | dict(tables={"responses": panel.n * len(ARMS)}))["responses"]
    for i in range(1, panel.n+1):
        for arm in ARMS:
            row = r.one(rows, group=panel.name, i=i, arm=arm)
            if (row["reference"] != REFERENCE or int(row["history_rank"]) != 8*i
                    or not 0 <= float(row["recent"]) <= float(row["history"])+1.e-10 <= 1+2.e-10
                    or [row["old_task"], row["new_task"]] != panel.order[i-1:i+1]):
                raise ValueError("Mismatched historical space or task.")
            rec = panel.get("adjacent_test", i=i, arm=arm)
            r.require_equal(row["native_L"], rec["L"])
            r.require_equal(row["native_U"], rec["U"])
            r.require_equal(row["per_energy"], float(rec["S"])/float(rec["U"]))
    return meta, rows


def median_share(rows, arm):
    values = [float(row["history"]) for row in rows if row["arm"] == arm]
    if not values or not all(0. <= x <= 1. for x in values):
        raise ValueError("Invalid energy share.")
    return f"{100*np.median(values):.4f}%"


def present(panels, out=r.OUT):
    combined, by_task = [], []
    for p in panels:
        _, rows = proof(p)
        combined.extend(rows)
        by_task.append((f"[{p.title}](history/{p.name}/responses.csv)", rows))

    def smaller(data, field, against=OTHERS, source=SOURCES):
        t = counts(data, field, against, source)
        return f"{t[0]}/{sum(t)}"

    def directions(subsets, against):
        return table(["设置", "无 Fisher 旧 A", "O-LoRA 上一任务 A", "O-LoRA 全部历史 A", "激活响应",
                      "联合响应", "旧 KL"],
                     [[title]+[smaller(z, key, against) for key in
                               ("anchor_recent", "recent", "history", "activation", "joint", "L")]
                      for title, z in subsets])

    def three(data, field, against):
        return " / ".join(map(str, counts(data, field, against)))

    subsets = by_task + [("全部切换", combined)]
    intro = [
        "# 历史输入因子与旧任务敏感方向",
        "[总览](overview.md) · [各方法原生位移](methods.md) · [共同旧模型上的生成](transfer-scores.md) · [估计量与复算](../README.md#历史输入因子与旧任务敏感方向)",
        "在看到六个方法的排序后，把 InfLoRA 和 LoopLoRA 各自与无 Fisher、LoRA、O-LoRA 和 SD-LoRA 分别比较。每次切换有 2 × 4 对。先列各自训练轨迹，再对同一无 Fisher 旧模型上的位移逐投影对齐能量。再单列 O-LoRA 这一对照。各对复用了同一组模型、历史和题目。",
        "## 各自训练轨迹上的比较",
        "每格是 InfLoRA 或 LoopLoRA 一侧更小的次数 / 总比较次数。U 为 Q/V 位移的总能量。S/U 为逐轮局部二阶响应之和除以 U。旧 KL 用原部署精度下的实际更新测量。每种方法有自己的起始检查点。",
        table(["对比方法", "U", "S/U", "旧 KL"],
              [[name]+[smaller(combined, key, against) for key in ("native_U", "per_energy", "native_L")]
               for name, against in [(r.METHODS[x], [x]) for x in OTHERS]+[("合计", OTHERS)]]),
        "## 相同旧模型与逐投影能量",
        "下两表都统计 InfLoRA 或 LoopLoRA 一侧的值更小的次数。前三列为位移在对应输入因子行空间内的能量比例。前两列取上一任务新分支的 8 维行空间。第三列拼接 O-LoRA 的全部历史输入因子后正交化，维度为 8 乘以已学任务数。分母为每个更新的总能量，按投影相加之后取比。后两种响应按共同无 Fisher 旧模型上估计的前 8 个特征值加权。",
        "所有方法使用相同参照子空间。O-LoRA 历史 A 取自它自己的检查点。它的训练正则项对新旧输入因子的交叉 Gram 矩阵各元素取绝对值再求和。表内量度使用完整更新 BA 的投影能量。除无 Fisher 外，移植会改变各方法训练时所用的旧模型。每组名称链接到完整的六方法逐切换数据。",
        "### 对比另外四种方法",
        directions(subsets, OTHERS),
        "### 仅对比 O-LoRA",
        directions(subsets, [REFERENCE]),
        "下表为各方法在 O-LoRA 全部历史输入因子行空间内的能量比例中位数。每次切换先对 Q/V 投影求和，再取占比。末行取全部 32 次切换的中位数。",
        table(["设置"]+[r.METHODS[a] for a in ARMS],
              [[title]+[median_share(data, a) for a in ARMS] for title, data in subsets]),
        "位移的能量在合并前对齐，KL 在激活端相加后评测。生成分数使用合并到 BF16 后的部署模型。旧题丢分为逐题下降量的均值。旧题净变化和新题净变化均指相对共同旧模型的分差。",
        "## 对齐后逐题得分的变化",
        "每格为 InfLoRA 或 LoopLoRA 一侧较小 / 相同 / 较大的次数。单独列出每个对手。各方法的新题增益允许不同。",
        table(["对比方法", "旧 KL", "旧题丢分", "旧题净变化", "新题净变化"],
              [[name]+[three(combined, key, against) for key in ("L", "loss", "old", "new")]
               for name, against in [(r.METHODS[x], [x]) for x in OTHERS]+[("合计", OTHERS)]]),
        "## 分开统计两种方法",
        "表内每格仍为左侧方法较小的次数 / 总比较次数。前三列使用各自训练轨迹，其余列使用共同旧模型和逐投影对齐的更新。",
        table(["位移来源", "对比", "U", "S/U", "原生 KL", "O-LoRA 全历史 A", "激活响应", "联合响应", "移植 KL"],
              [[r.METHODS[x], r.METHODS[y]]+[smaller(combined, k, [y], [x]) for k in
                ("native_U", "per_energy", "native_L", "history", "activation", "joint", "L")]
               for x in SOURCES for y in OTHERS]),
    ]
    (out/"history.md").write_text("\n\n".join(intro)+"\n", encoding="utf8")


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("export", "summary", "present"))
    parser.add_argument("group", nargs="?", choices=GROUPS)
    parser.add_argument("--root", type=Path, default=EXPORT)
    parser.add_argument("--out", type=Path, default=r.OUT)
    args = parser.parse_args()
    if args.action == "present":
        present(r.load(args.out), args.out)
    elif args.group is None:
        parser.error("Supply a group to export or summarize.")
    elif args.action == "export":
        export(args.group)
    else:
        summary(args.group, args.root, args.out)
