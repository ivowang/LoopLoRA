"""Descriptive pair agreement at one old anchor, using only archived directions and updates."""

from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from . import facts, reading as r, tables, transfer_scores
from .present import table
from .schema import ARMS, BASE, DIRECTIONS, EXPORT, GROUPS
from .transfer_report import MODES

POOLS = {"all": ARMS, "other": ARMS[:4], "two": ARMS[4:]}
METRICS = {"L": "旧 KL", "loss": "旧题丢分", "net_loss": "旧题净损失"}


def block(a, b, basis, spectrum):
    """trace(E U diag(spectrum) U^T E^T) without materializing E = BA."""
    return float(np.square(b @ (a @ basis)).sum(0) @ spectrum)


def total(values, scales):
    v, s = np.asarray(values), np.asarray(scales)
    if (v.ndim != 1 or not v.size or v.shape != s.shape or not np.isfinite([v, s]).all()
            or v.min() < 0 or s.min() <= 0 or s.max() > 1 + 1.e-12):
        raise ValueError("Incompatible projection energies or scales.")
    return float(v @ np.square(s))


def agreement(exposure, outcome):
    x, y = np.asarray(exposure, dtype=float), np.asarray(outcome, dtype=float)
    if x.ndim != 1 or x.size < 2 or y.shape != x.shape or not np.isfinite([x, y]).all():
        raise ValueError("Invalid method vectors.")
    i, j = np.triu_indices(x.size, 1)
    # Use a symmetric relative tolerance for quantities with different physical units.
    def order(z):
        gap = z[i] - z[j]
        scale = np.maximum(np.abs(z[i]), np.abs(z[j]))
        return np.where(np.abs(gap) <= 1e-10 * scale, 0, np.sign(gap))
    signs = order(x) * order(y)
    count = int((signs > 0).sum())
    ties = int((signs == 0).sum())
    return dict(pairs=len(i), agree=count, ties=ties, rate=(count + 0.5 * ties) / len(i))


def compare(rows):
    if (len(rows) != len(ARMS) or {x["arm"] for x in rows} != set(ARMS)
            or len({(x["i"], x["mode"]) for x in rows}) != 1):
        raise ValueError("Need six transfers at one switch and scale rule.")
    by_arm = {x["arm"]: x for x in rows}
    for pool, arms in POOLS.items():
        z = [by_arm[a] for a in arms]
        for key in METRICS:
            outcomes = [-x["old"] if key == "net_loss" else x[key] for x in z]
            for label in DIRECTIONS:
                yield dict(i=z[0]["i"], mode=z[0]["mode"], pool=pool, metric=key, label=label,
                           **agreement([x[label] for x in z], outcomes))


def load_sources(folder):
    body = (folder / "study.json").read_bytes()
    study = json.loads(body)
    transfer_hash = (folder / "transfer.sha256").read_text().strip()
    transfer, _ = facts.unpack(folder / "transfer.npz", transfer_hash)
    if (transfer["reference"] != study["audit"]["manifest"] or transfer["name"] != folder.name
            or len(transfer["cells"]) != len(study["audit"]["order"]) - 1):
        raise ValueError("Inconsistent transfer manifest.")
    return study, transfer, dict(study=sha256(body).hexdigest(), transfer=transfer_hash, group=folder.name,
                                 arms=list(ARMS), directions=list(DIRECTIONS))


def export(name):
    import torch
    from . import calibrate, inputs, transfer, updates

    torch.set_num_threads(1)
    folder = EXPORT / name
    study, moved, source = load_sources(folder)
    model, bench = name.split("-")
    q = updates.Q
    if (q != 8 or tuple(updates.DIRECTIONS) != DIRECTIONS or tuple(inputs.ARMS) != ARMS
            or inputs.read(inputs.ROOT / "verified" / name / "receipt.json") != study["audit"]):
        raise ValueError("Check the method and direction manifests.")
    arrays = {}
    for i, (geo, cal, c) in enumerate(zip(study["geometry"], study["calibration"], moved["cells"], strict=True), 1):
        cases = transfer.pairs(model, bench, i)
        ref = cases[BASE]
        path = calibrate.destination(model, bench, i).with_suffix(".json")
        doc = inputs.read(path)
        if (geo["calibration"] != inputs.sha(path) or ref.keys != doc["keys"]
                or any(doc[k] != v for k, v in cal.items()) or c["i"] != i
                or c["config"]["trajectories"] != geo["signatures"]
                or any(p.keys != ref.keys or p.signature() != geo["signatures"][a] for a, p in cases.items())):
            raise ValueError("Different trajectory, basis, or projection order.")
        plans = transfer.budgets(cases)
        frames = ref.frames.numpy()
        for arm, p in cases.items():
            if any(plans[arm][m] != c["rows"][arm + "." + m]["plan"] for m in MODES):
                raise ValueError("Weights do not match the measured transfer.")
            for j, label in enumerate(DIRECTIONS):
                spectrum = np.ones((len(p.keys), q)) if label == "own" else np.asarray(cal["stats"][label]["spectrum"])
                v = np.array([
                    block(a.numpy(), b.numpy(), frames[k, :, j*q:(j+1)*q], spectrum[k])
                    for k, (a, b) in enumerate(p.delta.values())
                ])
                baseline = next(x for x in geo["exposures"]
                                if x["subset"] == "all" and x["arm"] == arm and x["label"] == label)
                r.require_equal(v.sum(), baseline["exposure"])
                arrays[f"{i}/{arm}/{label}"] = v
        print(name, i, len(arrays), flush=True)
    digest = facts.pack(folder / "ordering.npz", source | dict(implementation=inputs.sha(Path(__file__))), arrays)
    (folder / "ordering.sha256").write_text(digest + "\n")


def summary(name, root=EXPORT, out=r.OUT):
    folder = root / name
    study, moved, source = load_sources(folder)
    digest = (folder / "ordering.sha256").read_text().strip()
    meta, arrays = facts.unpack(folder / "ordering.npz", digest)
    panel = r.Panel(name, out)
    proof, behavior = transfer_scores.proof(panel)
    if (any(meta[k] != v for k, v in source.items()) or panel.transfer["packet"] != source["transfer"]
            or proof["packet"] != (folder / "transfer_scores.sha256").read_text().strip()
            or len(arrays) != panel.n * len(ARMS) * len(DIRECTIONS)):
        raise ValueError("Inconsistent response or score packet.")
    scores, pairs = [], []
    for i, (geo, c) in enumerate(zip(study["geometry"], moved["cells"], strict=True), 1):
        if c["i"] != i or c["tasks"] != panel.order[i-1:i+1] or c["config"]["trajectories"] != geo["signatures"]:
            raise ValueError("Inconsistent switch.")
        for mode in MODES:
            subset = []
            for arm in ARMS:
                target = r.one(behavior["switches"], i=i, arm=arm, mode=mode)
                scales = c["rows"][arm + "." + mode]["plan"]["scale"]
                row = dict(i=i, mode=mode, arm=arm, **{k: float(target[k]) for k in ("L", "loss", "old", "new")})
                for label in DIRECTIONS:
                    v = arrays[f"{i}/{arm}/{label}"]
                    original = panel.get("exposures", subset="all", i=i, arm=arm, label=label)
                    r.require_equal(v.sum(), original["exposure"])
                    row[label] = total(v, scales)
                subset.append(row)
            scores.extend(subset)
            pairs.extend(compare(subset))
    directory = out / "ordering" / name
    directory.mkdir(parents=True, exist_ok=True)
    record = meta | dict(packet=digest, scores=proof["packet"], sha256={})
    for key, entries in (("responses", scores), ("switches", pairs)):
        path = directory / (key + ".csv")
        tables.save_csv(path, entries)
        record["sha256"][key] = sha256(path.read_bytes()).hexdigest()
    (directory / "verification.json").write_text(json.dumps(record, indent=2, sort_keys=True) + "\n")
    print(name, "ordering", len(scores), len(pairs))
    return pairs


def proof(p):
    from .replication_report import load_tables

    folder = p.path.parent / "ordering" / p.name
    meta = json.loads((folder / "verification.json").read_bytes())
    certificate, moved = transfer_scores.proof(p)
    if (meta["group"] != p.name or meta["transfer"] != p.transfer["packet"]
            or meta["scores"] != certificate["packet"]
            or meta["directions"] != list(DIRECTIONS) or meta["arms"] != list(ARMS)):
        raise ValueError("Inconsistent ranking sources.")
    n = p.n * len(MODES)
    sizes = dict(responses=n * len(ARMS), switches=n * len(POOLS) * len(DIRECTIONS) * len(METRICS))
    data = load_tables(folder, meta | dict(tables=sizes))
    result = []
    for i in range(1, p.n + 1):
        for mode in MODES:
            subset = r.select(data["responses"], i=i, mode=mode)
            for row in subset:
                target = r.one(moved["switches"], i=i, mode=mode, arm=row["arm"])
                for key in ("L", "old", "loss", "new"):
                    r.require_equal(row[key], target[key])
                    row[key] = float(row[key])
            result.extend(compare(subset))
    if [{k: str(v) for k, v in x.items()} for x in result] != data["switches"]:
        raise ValueError("Incorrect pair or support.")
    return meta, result


def entry(rows, mode, pool, metric, label):
    hits = [x for x in rows if (x["mode"], x["pool"], x["metric"], x["label"]) == (mode, pool, metric, label)]
    if not hits or len(set(x["i"] for x in hits)) != len(hits):
        raise ValueError("Invalid ranking support.")
    rate = np.mean([x["rate"] for x in hits])
    ties, pairs = (sum(x[k] for x in hits) for k in ("ties", "pairs"))
    return f"{100 * rate:.1f}% ({ties}/{pairs})"


def present(panels, out=r.OUT):
    page = [
        "# 输入方向与旧题变化的排序一致率",
        "[总览](overview.md) · [移植条件](methods.md) · [移植后的得分](transfer-scores.md) · [定义和复算](../README.md#输入方向与旧题变化的排序一致率)",
        "复用同一无 Fisher 旧检查点上的六种位移。对每个输入方向估计器，在固定切换和幅度规则内比较两种方法。若在所选方向上加权响应更小的方法实测旧题变化也较小，计 1 分。相反计 0 分。任一侧平局计半分。逐切换取平均，随后切换等权。各对共享模型、旧检查点与题目，不能把配对次数当作独立试验次数。",
        "旧 KL 和逐题丢分分别测分布漂移和逐题扣掉的分数。旧题净损失为更新前平均分减更新后平均分，允许负值。每格括号内为平局数 / 总对数。平局越多，一致率越接近 50%。响应使用共同旧检查点的标定方向或旧 A 行空间，以及已有位移。旧 A 取上一任务的八维行空间，方向等权。能量在合并前对齐。KL 采用激活端加法，得分使用 BF16 合并权重生成。该描述性比较在观察移植的教师强制结果后添加，未用结果拟合任何系数。各方法的新题增益仍可不同。",
        "全体六种方法构成 15 对。另在无 Fisher、LoRA、O-LoRA、SD-LoRA 四种方法之间比较 6 对，再单列 InfLoRA 与 LoopLoRA 这一对。所有子集使用原来的六方法能量预算。逐投影对齐是主要比较，在其余两种幅度下另列全体结果。",
    ]
    modes = [("layer", "all", "逐投影对齐，六种方法"), ("layer", "other", "逐投影对齐，去掉 InfLoRA 和 LoopLoRA"),
             ("layer", "two", "逐投影对齐，仅 InfLoRA 与 LoopLoRA"),
             ("global", "all", "对齐总能量，六种方法"), ("natural", "all", "原幅度，六种方法")]
    for p in panels:
        _, rows = proof(p)
        prefix = f"ordering/{p.name}/"
        page += ["## " + p.title, f"[逐方法响应]({prefix}responses.csv) · [逐切换配对与平局]({prefix}switches.csv)"]
        for mode, pool, caption in modes:
            page.append("### " + caption)
            headings = ["旧题指标"] + [r.CUTS[k] for k in DIRECTIONS]
            page.append(table(headings, [[metric] + [entry(rows, mode, pool, k, d) for d in DIRECTIONS]
                                         for k, metric in METRICS.items()]))
    (out / "ordering.md").write_text("\n\n".join(page) + "\n", encoding="utf8")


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
