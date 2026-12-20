"""Paired generation outcomes at the common transfer anchor, with deployed energy checks."""

from argparse import ArgumentParser
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from . import aggregate as a, facts, reading as r, tables
from .present import fmt, table
from .schema import ARMS, BASE, EXPORT, GROUPS
from .transfer_report import MODES

SIDES = ("old", "new")
RAW = BASE + ".natural"
ARMS_BY_MODE = {arm + "." + mode for arm in ARMS for mode in MODES}
LABELS = ARMS_BY_MODE | {"zero", "repeat-zero", "repeat-" + RAW}


def effects(anchor, current):
    delta = {}
    for side in SIDES:
        x, y = anchor[side], current[side]
        if (
            x.ndim != 1
            or not len(x)
            or x.shape != y.shape
            or not all(np.all((z >= 0) & (z <= 1)) for z in (x, y))
        ):
            raise ValueError("Unpaired or invalid scores.")
        delta[side] = 100 * (y - x)
    return delta | dict(loss=np.maximum(-delta["old"], 0))


def pair(cells, left, right):
    return {
        k: a.paired(cells, [x[k] - y[k] for x, y in zip(left, right, strict=True)], int(k == "new"))
        for k in ("old", "new", "loss")
    }


def export(name):
    import torch
    from . import audit, transfer_generate as g

    torch.set_num_threads(1)
    inp, ev = g.inp, g.ev
    model, bench = name.split("-")
    folder = inp.ROOT / "verified" / name
    main = inp.read(folder / "receipt.json")
    primary = inp.read(folder / "records.json")
    forced = inp.read(folder / "transfer.json")
    packet = EXPORT / name / "transfer.npz"
    trans, _ = facts.unpack(packet, packet.with_suffix(".sha256").read_text().strip())
    order = main["order"]
    path = inp.ROOT / f"panel-{bench}.json"
    if (
        inp.digest(primary) != main["manifest"]
        or inp.digest(forced) != trans["manifest"]
        or main["manifest"] != trans["reference"]
        or main["panel"] != inp.sha(path)
        or order != inp.order(model, bench)
        or LABELS != set(g.PLAN)
        or main["vllm"] != g.version("vllm")
    ):
        raise ValueError("Unverified transfer or different original generation.")
    tasks = inp.read(path)["tasks"]
    rows, arrays, records = {}, {}, {}
    for task in order:
        index = {v["id"]: v for v in inp.rows(model, bench, task, "dev")}
        rows[task] = [index[k] for k in tasks[task]["ids"]]
    data = dict(
        group=name,
        source=main["manifest"],
        transfer=trans["manifest"],
        cells=[],
        checks=[],
        completions=0,
        seconds=0.0,
        version=main["vllm"],
    )
    root = inp.ROOT / g.STUDY / name
    n = len(order) - 1
    if {str(p.parent.relative_to(root)) for p in root.glob("*/*/*.json")} != {
        f"{BASE}/{i:02}-{i + 1:02}" for i in range(1, n + 1)
    }:
        raise ValueError("Unexpected transfer stage.")
    for i in range(1, n + 1):
        cases = g.t.pairs(model, bench, i)
        plans = g.t.budgets(cases)
        base = cases[BASE]
        directory = ev.directory(base, g.STUDY)
        doc = g.completed(cases, directory)
        audit.require_inventory(directory, g.PLAN)
        audit.require_inventory(directory / "predictions", g.PLAN, (".json",))
        engine = directory / "proof" / "engine.json"
        records[str(engine.relative_to(inp.ROOT))] = inp.sha(engine)
        cell = dict(i=i, tasks=list(base.tasks), proof=doc, keys=base.keys, runs={})
        anchors = {}
        for tag in g.PLAN:
            target = directory / f"{tag}.json"
            rec = inp.read(target)
            origin = tag.removeprefix("repeat-")
            ref = ev.directory(base, "transfer") / f"{origin}.json"
            _, fields = g.state(cases, plans, tag)
            if (
                not all(rec[k] == value for k, value in fields.items())
                or rec["transfer"] != forced[str(ref.relative_to(inp.ROOT))]
            ):
                raise ValueError("Different displacement, factors or scaling.")
            records[str(target.relative_to(inp.ROOT))] = inp.sha(target)
            output = inp.read(inp.require_digest(directory / "predictions" / target.name, rec["predictions"]))
            with np.load(
                inp.require_digest(target.with_suffix(".npz"), rec["rows"]), allow_pickle=False
            ) as f:
                samples = dict(f)
            if not all(set(z) == set(base.tasks) for z in (samples, output, rec["tasks"])):
                raise ValueError("Missing old or new generation task.")
            for side, task in zip(SIDES, base.tasks, strict=True):
                values, point = g.gen.score(task, rows[task], output[task])
                if not np.array_equal(values, samples[task]) or point != rec["tasks"][task]:
                    raise ValueError("Different saved transfer scores.")
                arrays[f"{i}/{tag}/{side}"] = values
                data["completions"] += len(values)
                if origin in ("zero", RAW):
                    z = (task, output[task], values)
                    if origin == tag:
                        anchors[tag, side] = z
                        label = "zero" if tag == "zero" else "raw"
                        old = ev.directory(base, "generation") / f"{label}.json"
                        first = inp.read(inp.require_digest(old, primary[str(old.relative_to(inp.ROOT))]))
                        if first["factors"] != rec["factors"]:
                            raise ValueError("Different shared anchor.")
                        predicted = inp.read(
                            inp.require_digest(old.parent / "predictions" / old.name, first["predictions"])
                        )
                        with np.load(
                            inp.require_digest(old.with_suffix(".npz"), first["rows"]), allow_pickle=False
                        ) as f:
                            initial = task, predicted[task], f[task]
                        mode = "between"
                    else:
                        initial = anchors[origin, side]
                        mode = "within"
                    delta = audit.generation_delta(initial, z)
                    data["checks"].append(dict(i=i, side=side, label=origin, mode=mode, **delta))
            cell["runs"][tag] = fields | dict(distances=rec["distances"])
            data["seconds"] += rec["seconds"]
        data["cells"].append(cell)
        print(name, i, data["completions"], flush=True)
    if len(records) != n * 22 or data["completions"] != main["completions"] // 44 * 21:
        raise ValueError("Incomplete transfer replay.")
    data["manifest"] = inp.digest(records)
    inp.run.write_json(folder / "transfer_generation.json", records)
    output = EXPORT / name / "transfer_scores.npz"
    digest = facts.pack(output, data, arrays)
    output.with_suffix(".sha256").write_text(digest + "\n")


def summary(name, root=EXPORT, out=r.OUT):
    def load(stem):
        file = root / name / (stem + ".npz")
        digest = file.with_suffix(".sha256").read_text().strip()
        return *facts.unpack(file, digest), digest

    study = json.loads((root / name / "study.json").read_bytes())
    main = study["audit"]
    meta, arrays, digest = load("transfer_scores")
    transfer, actual, _ = load("transfer")
    order = main["order"]
    n = len(order) - 1
    if (
        meta["group"] != name
        or meta["source"] != main["manifest"]
        or meta["transfer"] != transfer["manifest"]
        or meta["completions"] != main["completions"] // 44 * 21
        or len(meta["cells"]) != n
        or len(meta["checks"]) != 8 * n
        or len(arrays) != 42 * n
        or meta["version"] != main["vllm"]
    ):
        raise ValueError("Invalid transfer scores inventory.")
    cells, rows, paired, macro = [], [], [], []
    checks = {(x["i"], x["side"], x["label"], x["mode"]): x for x in meta["checks"]}
    if len(checks) != 8 * n:
        raise ValueError("Repeated check record.")
    for i, (info, ref) in enumerate(zip(meta["cells"], transfer["cells"], strict=True), 1):
        proof = info["proof"]
        labels = info["runs"]
        if (
            i != info["i"]
            or not info["tasks"] == order[i - 1 : i + 1] == ref["tasks"]
            or set(labels) != LABELS
            or set(proof["projections"]) != LABELS
            or set(proof["order"]) != LABELS
            or len(proof["order"]) != 21
            or len(info["keys"]) != len(set(info["keys"]))
        ):
            raise ValueError("Different switch or generation plan.")
        outputs = {}
        path = f"{i:02}-{i + 1:02}-{BASE}.npz"
        _, original = facts.unpack(root / name / path, study["cells"][path])
        for tag in sorted(LABELS):
            distances = np.asarray(labels[tag]["distances"])
            if (
                distances.shape != (len(info["keys"]),)
                or not np.isfinite(distances).all()
                or not (np.all(distances == 0.0) if tag.endswith("zero") else np.all(distances > 0.0))
            ):
                raise ValueError("Invalid deployed energy.")
            outputs[tag] = {side: arrays[f"{i}/{tag}/{side}"] for side in SIDES}
            for side in SIDES:
                if outputs[tag][side].shape != (ref[side],):
                    raise ValueError("Missing questions.")
        for tag in ("zero", RAW):
            repeated = "repeat-" + tag
            if labels[tag] != labels[repeated] or proof["projections"][tag] != proof["projections"][repeated]:
                raise ValueError("Unverified endpoint deployment.")
            primary = "zero" if tag == "zero" else "raw"
            for side in SIDES:
                first = original[("before" if side == "old" else "after") + ":" + primary]
                for mode, (before, after) in (
                    ("within", (outputs[tag][side], outputs[repeated][side])),
                    ("between", (first, outputs[tag][side])),
                ):
                    report = checks[i, side, tag, mode]
                    diff = np.abs(after - before)
                    if report["changed"] != np.count_nonzero(diff) or report["count"] != ref[side]:
                        raise ValueError("Different repetition counts.")
                    r.require_equal(report["avg"], diff.mean())
                    r.require_equal(report["max"], diff.max())
        obs = {}
        cells.append(SimpleNamespace(i=i, bench=main["bench"], tasks=info["tasks"], obs=obs))
        for mode in MODES:
            for arm in ARMS:
                tag = f"{arm}.{mode}"
                plan = ref["rows"][tag]["plan"]
                values = obs[arm, mode] = effects(outputs["zero"], outputs[tag])
                rounded = np.asarray(labels[tag]["distances"])
                budget = np.asarray(plan["blocks"])
                if rounded.shape != budget.shape:
                    raise ValueError("Different projection budget.")
                r.require_equal(budget.sum(), plan["energy"])
                rows.append(
                    dict(
                        i=i,
                        previous=info["tasks"][0],
                        following=info["tasks"][1],
                        arm=arm,
                        mode=mode,
                        energy=plan["energy"],
                        deployed=float(rounded.sum()),
                        ratio=float(rounded.sum() / budget.sum()),
                        max_relative=float(np.max(np.abs(rounded / budget - 1.0))),
                        L=float(actual[f"{i}/{tag}/L"].mean()),
                        G=float(actual[f"{i}/{tag}/G"].mean()),
                        **a.means(values),
                    )
                )
    for mode in MODES:
        sequence = {arm: [c.obs[arm, mode] for c in cells] for arm in ARMS}
        for arm in ARMS:
            selected = [u for u in rows if u["mode"] == mode and u["arm"] == arm]
            columns = ("energy", "deployed", "ratio", "L", "G", "old", "new", "loss")
            macro.append(
                dict(mode=mode, arm=arm, **{k: float(np.mean([u[k] for u in selected])) for k in columns})
            )
        for right, left in combinations(ARMS, 2):
            for key, val in pair(cells, sequence[left], sequence[right]).items():
                paired.append(dict(mode=mode, left=left, right=right, metric=key, **val))
    dest = out / "transfer-scores" / name
    dest.mkdir(exist_ok=True, parents=True)
    data = dict(macro=macro, switches=rows, paired=paired, checks=meta["checks"])
    for k, v in data.items():
        tables.save_csv(dest / f"{k}.csv", v)
    rec = {k: v for k, v in meta.items() if k not in ("cells", "checks")}
    rec.update(
        packet=digest,
        conditions=21 * n,
        sessions=[x["proof"] for x in meta["cells"]],
        sha256={k: sha256((dest / f"{k}.csv").read_bytes()).hexdigest() for k in data},
    )
    (dest / "verification.json").write_text(json.dumps(rec, indent=2, sort_keys=True) + "\n")
    print(name, rec["conditions"], rec["completions"], len(rows), len(paired))


def proof(p):
    from .replication_report import load_tables

    folder = p.path.parent / "transfer-scores" / p.name
    rec = json.loads((folder / "verification.json").read_bytes())
    if (
        rec["group"] != p.name
        or rec["source"] != p.audit["manifest"]
        or rec["transfer"] != p.transfer["manifest"]
        or rec["conditions"] != p.n * 21
        or rec["completions"] != p.audit["completions"] // 44 * 21
        or len(rec["sessions"]) != p.n
    ):
        raise ValueError("Unexpected transfer generation manifest.")
    expected = dict(macro=18, switches=18 * p.n, paired=135, checks=8 * p.n)
    data = load_tables(folder, rec | dict(tables=expected))
    for z in data["macro"]:
        original = p.get("transfer_macro", arm=z["arm"], mode=z["mode"])
        rows = r.select(data["switches"], arm=z["arm"], mode=z["mode"])
        if sorted(int(row["i"]) for row in rows) != list(range(1, p.n + 1)):
            raise ValueError("Different transfer stages.")
        for key in ("L", "G"):
            r.require_equal(z[key], original[key])
        for key in ("old", "new", "loss", "ratio", "L", "G"):
            r.require_equal(z[key], np.mean(r.defined(rows, key)))
    for z in data["paired"]:
        left, right = [r.one(data["macro"], arm=z[k], mode=z["mode"]) for k in ("left", "right")]
        r.require_equal(z["mean"], float(left[z["metric"]]) - float(right[z["metric"]]))
    return rec, data


def present(panels, out=r.OUT):
    page = [
        "# 六种方法的更新放到同一旧检查点，生成得分如何变化",
        "[总览](overview.md) · [六条原生轨迹与位移移植](methods.md) · [实验协议](../README.md)",
        "固定无 Fisher 分支训练得到的旧检查点。只替换下一步位移，以零更新为基准，比较各自原幅度、对齐总能量和逐投影对齐三种设置。每个切换在一个 vLLM 引擎内生成，两侧采用同一模型。原生列来自各方法自己检查点的全量测试集，移植列使用共同锚点和固定开发题。两者的起点和题目均可能不同。",
        "旧分差和新分差均为更新后减去更新前的任务分数，单位为百分点。旧丢分先逐题将得分下降取正，再取均值。每个切换内题目等权，切换之间等权。KL 和 NLL 增益 G 来自激活端加法复核，单位为 nat。生成采用实际 BF16 合并权重。两种方式共用合并前的位移与幅度。重复生成核查表 checks 中 avg 和 max 以 0 至 1 的原始单位记录逐题得分绝对差的平均值和最大值。",
        "![固定旧检查点并逐投影对齐能量后，六种更新的旧任务 KL 与实际生成得分](figures/common-anchor.png)",
    ]
    modes = dict(natural="原幅度", **{"global": "对齐总能量"}, layer="逐投影对齐")
    for p in panels:
        doc, data = proof(p)
        prefix = f"transfer-scores/{p.name}"
        page.extend(
            [
                f"## {p.title}",
                " · ".join(
                    f"[{title}]({prefix}/{f}.csv)"
                    for f, title in [
                        ("switches", "各次切换"),
                        ("macro", "六种均值"),
                        ("paired", "全部配对差"),
                        ("checks", "重复生成"),
                    ]
                )
                + f" · [计算记录]({prefix}/verification.json)",
            ]
        )
        checks = [r.select(data["checks"], mode=k) for k in ("within", "between")]
        page.append(
            f"本组额外生成 {doc['completions']:,} 条。两个端点共核对 {sum(int(z['count']) for z in checks[0]):,} 条。"
            f"同一引擎内首尾重复的分数有 {sum(int(z['changed']) for z in checks[0])} 条不同，与原方向实验端点的分数有 {sum(int(z['changed']) for z in checks[1])} 条不同。"
        )
        rows = []
        for arm in ARMS:
            native = p.rows("adjacent_test", arm=arm)
            values = [" / ".join(fmt(np.mean(r.defined(native, k)), 2) for k in ("old_delta", "new_delta"))]
            for mode in modes:
                row = r.one(data["macro"], arm=arm, mode=mode)
                values.append(" / ".join(fmt(row[k], 2) for k in ("old", "new")))
            rows.append([r.METHODS[arm], *values])
        page.append("每格依次为旧分差 / 新分差。原生列与三个移植列分开阅读。")
        page.append(table(["方法", "原生测试", *modes.values()], rows))
        page.append("### 逐投影对齐时的旧题变化和新题习得")
        rows = []
        for arm in ARMS:
            val = r.one(data["macro"], arm=arm, mode="layer")
            rows.append(
                [
                    r.METHODS[arm],
                    fmt(val["L"], 5),
                    fmt(val["G"], 4),
                    *[fmt(val[k], 2) for k in ("old", "loss", "new")],
                    fmt(val["ratio"], 3),
                ]
            )
        page.append(
            table(["位移来源", "旧 KL", "新 G", "旧分差", "旧丢分", "新分差", "合并后 / 合并前能量"], rows)
        )
        spreads = []
        for mode in ("global", "layer"):
            values = []
            for i in range(1, p.n + 1):
                energy = r.defined(r.select(data["switches"], mode=mode, i=i), "deployed")
                values.append(max(energy) / min(energy))
            spreads.append(f"{modes[mode]}时为 {fmt(min(values), 3)} 至 {fmt(max(values), 3)}")
        page.append(
            "合并后能量取部署权重相对于部署锚点的平方距离，对所有 Q/V 投影求和。能量比先在切换内计算，再对切换平均。"
            f"六种方法中最大与最小部署能量的比值，在 {p.n} 次切换中，" + "，".join(spreads) + "。"
        )
        page.append("### 两种能量对齐方式下的配对差")
        rows = []
        for mode in ("global", "layer"):
            for left, right in (("ours-rank8", "inflora"), ("ours-rank8", BASE), ("inflora", BASE)):

                def cell(k):
                    val = r.one(data["paired"], mode=mode, left=left, right=right, metric=k)
                    return fmt(val["mean"], 2) + " [" + fmt(val["lo"], 2) + ", " + fmt(val["hi"], 2) + "]"

                rows.append(
                    [
                        modes[mode],
                        r.METHODS[left] + " − " + r.METHODS[right],
                        cell("old"),
                        cell("loss"),
                        cell("new"),
                    ]
                )
        page.append("按左减右计算，方括号为固定切换和位移后，开发题配对重采样的 95% 区间。")
        page.append(table(["对齐方式", "位移来源", "旧分差之差", "旧丢分之差", "新分差之差"], rows))
    (Path(out) / "transfer-scores.md").write_text("\n\n".join(page) + "\n", encoding="utf8")


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("export", "summary", "present"))
    parser.add_argument("group", choices=GROUPS, nargs="?")
    parser.add_argument("--root", type=Path, default=EXPORT)
    parser.add_argument("--out", type=Path, default=r.OUT)
    args = parser.parse_args()
    if args.action == "present":
        if args.group:
            parser.error("Present requires all four reports.")
        present(r.load(args.out), args.out)
    elif not args.group:
        parser.error("Specify the model and benchmark.")
    elif args.action == "export":
        export(args.group)
    else:
        summary(args.group, root=args.root, out=args.out)
