"""Rescore full-process replays. Keep the initial measurements and the forced curves unchanged."""

from argparse import ArgumentParser
from copy import copy
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from . import aggregate as a, facts, reading as r, score_match as sm, score_packet, tables
from .present import fmt, table
from .schema import BASE, EXPORT, GROUPS

REPLAYS = tuple(key for key in GROUPS if key.startswith("ouro-"))
SIDES = ("old", "new")
REPEATS = {"repeat-zero", "repeat-raw"}
KEYS = facts.expected(4, True, BASE)["before"] | set(score_packet.keys())
ROLES = ("before", "after")
MEASURES = ("L", "old", "new", "loss")


def weights(mixture):
    return sm.observe(np.eye(5), mixture)


def compare_fit(initial, replay, raw, repeat_raw, goal, fold):
    """Hold the original mixture fixed and separately allow a refit of target and dose."""
    if not np.array_equal(initial["L"], replay["L"]):
        raise ValueError("The forced curve must not change when rescoring generation.")
    first = sm.evaluate(initial, raw, goal, fold)
    second = sm.evaluate(replay, repeat_raw, goal, fold)
    out = dict(original=first, refit=second, tv=None)
    if first["fit"]["reason"] == "matched":
        out["fixed"] = {}
        for key, matrix in replay.items():
            mask = sm.partition(len(matrix), fold)[1]
            out["fixed"][key] = sm.observe(matrix, first["fit"])[mask]
        if not np.array_equal(out["fixed"]["L"], first["L"]):
            raise ValueError("Changed the original weights or held-out prompts.")
        if second["fit"]["reason"] == "matched":
            out["tv"] = float(np.abs(weights(first["fit"]) - weights(second["fit"])).sum() / 2)
    return out


def pooled(estimates, *, common, indices=None):
    """Pool held-out questions within each switch first. Never compare different sets of folds."""
    steps = ("original", "fixed", "refit") if common else ("original", "fixed")
    entries = []
    indices = range(1, len(estimates) + 1) if indices is None else indices
    for i, folds in zip(indices, estimates, strict=True):
        good = [
            (x, y)
            for x, y in folds
            if all("fixed" in z and (not common or z["tv"] is not None) for z in (x, y))
        ]
        if not good:
            continue
        row = dict(i=i, folds=len(good), complete=len(good) == len(folds))
        for step in steps:
            for metric in MEASURES:
                values = [x[step][metric] - y[step][metric] for x, y in good]
                row[f"{step}_{metric}"] = float(np.concatenate(values).mean())
                if metric == "new":
                    row[f"{step}_abs_new"] = float(
                        np.average([abs(z.mean()) for z in values], weights=[len(z) for z in values])
                    )
        if common:
            row["tv"] = float(np.mean([z["tv"] for pair in good for z in pair]))
        entries.append(row)
    info = dict(
        n=len(entries),
        switches=" ".join(str(row["i"]) for row in entries),
        folds=sum(row["folds"] for row in entries),
        complete=sum(row["complete"] for row in entries),
    )
    if entries:
        for key in entries[0].keys():
            if key not in ("i", "folds", "complete"):
                info[key] = float(np.mean([v[key] for v in entries]))
    return info


def sensitivity(cells, replays):
    indices = [c.i for c in cells]
    if indices != sorted(set(indices)) or any(
        sm.ref(x) != sm.ref(y) for x, y in zip(cells, replays, strict=True)
    ):
        raise ValueError("Mismatched switches in the repetition.")
    paths = [{k: [sm.curve(c, k) for c in panel] for k in sm.MAIN} for panel in (cells, replays)]
    support, shifts = [], []
    for goal in sm.s.GOALS:
        for mode, folds in (("whole", [None]), ("heldout", range(sm.FOLDS))):
            fits = {}
            for i, cell in enumerate(cells):
                raw, repeat_raw = [p["raw"][i]["new"][:, -1] for p in paths]
                for x in sm.MAIN:
                    for f in folds:
                        result = compare_fit(paths[0][x][i], paths[1][x][i], raw, repeat_raw, goal, f)
                        fits[i, x, f] = result
                        info = sm.ref(cell) | dict(
                            label=x, goal=goal, fold=-1 if f is None else f, tv=result["tv"]
                        )
                        for name in ("original", "refit"):
                            info.update({f"{name}_{k}": v for k, v in result[name]["fit"].items()})
                        shifts.append(info)
            for x, y in a.CONTRASTS:
                estimates = [[(fits[i, x, f], fits[i, y, f]) for f in folds] for i in range(len(cells))]
                for common in (False, True):
                    info = dict(
                        left=x, right=y, goal=goal, mode=mode, support="common" if common else "original"
                    )
                    support.append(info | pooled(estimates, common=common, indices=indices))
    return dict(sensitivity=support, weights=shifts)


def export(name):
    """Check all scores against original text, all fingerprints against audited source records."""
    import torch
    from . import audit, inputs as inp, replicate as rp

    torch.set_num_threads(1)
    model, bench = name.split("-")
    folder = inp.ROOT / "verified" / name
    main = inp.read(folder / "receipt.json")
    primary = inp.read(folder / "records.json")
    grid = inp.read(folder / "score_grid.json")
    order = main["order"]
    n = len(order) - 1
    path = EXPORT / name / "score_grid.npz"
    grid_data, _ = facts.unpack(path, path.with_suffix(".sha256").read_text().strip())
    plan = rp.inventory(model)
    panel = inp.ROOT / f"panel-{bench}.json"
    if (
        set(plan) != KEYS
        or len(KEYS) != 167
        or inp.digest(primary) != main["manifest"]
        or inp.digest(grid) != grid_data["manifest"]
        or grid_data["source"] != main["manifest"]
        or inp.order(model, bench) != order
        or main["panel"] != inp.sha(panel)
    ):
        raise ValueError("Different original receipts or panel.")
    tasks = inp.read(panel)["tasks"]
    rows = {}
    for task in order:
        index = {u["id"]: u for u in inp.rows(model, bench, task, "dev")}
        rows[task] = [index[k] for k in tasks[task]["ids"]]
    data = dict(
        group=name,
        source=main["manifest"],
        grid=grid_data["manifest"],
        cells=[],
        changes=[],
        seconds=0.0,
        completions=0,
    )
    engine_dir = inp.ROOT / rp.STUDY / name
    expected = {f"{BASE}/{i:02}-{i + 1:02}" for i in range(1, n + 1)}
    if {str(f.parent.relative_to(engine_dir)) for f in engine_dir.glob("*/*/*.json")} != expected:
        raise ValueError("Unexpected replay stages.")
    arrays, receipts = {}, {}
    previous = None

    def checked(p, source):
        return inp.read(inp.require_digest(p, source[str(p.relative_to(inp.ROOT))]))

    def compare(kind, key, side, first, second, **kwargs):
        delta = audit.generation_delta(first, second)
        shift = float(100 * (second[-1] - first[-1]).mean())
        data["changes"].append(dict(i=i, kind=kind, label=key, side=side, shift=shift, **kwargs, **delta))

    for i in range(1, n + 1):
        pair = rp.op.Pair(model, bench, i, i + 1)
        root = rp.ev.directory(pair, rp.STUDY)
        audit.require_inventory(root, plan)
        audit.require_inventory(root / "predictions", plan, (".json",))
        doc = rp.completed(pair, root)
        session = doc["engine"]
        meta = rp.identity(pair, session)
        proof = root / "proof" / "engine.json"
        audit.bind(receipts, str(proof.relative_to(inp.ROOT)), inp.sha(proof))
        projections = doc["projections"]
        info = dict(
            i=i,
            tasks=list(pair.tasks),
            proof=doc,
            identity=meta,
            unique=len(set(projections.values())),
            receipt=inp.sha(proof),
        )
        data["cells"].append(info)
        endpoints = {}
        for key in plan:
            rec, actual = audit.read_cell(pair, rp.STUDY, key, meta, receipts)
            ref_key = key.removeprefix("repeat-")
            forced = checked(rp.ev.directory(pair) / f"{ref_key}.json", primary)
            replay = inp.read(root / "predictions" / f"{key}.json")
            if (
                rec["spec"] != forced["spec"]
                or rec["factors"] != forced["factors"]
                or rec["version"] != main["vllm"]
                or set(actual) != set(pair.tasks)
                or set(replay) != set(pair.tasks)
            ):
                raise ValueError("Replay and audited model state differ.")
            if key not in REPEATS:
                source = "score_grid" if "@" in key else "generation"
                directory = rp.ev.directory(pair, source)
                original = checked(directory / f"{key}.json", grid if "@" in key else primary)
                if original["spec"] != rec["spec"] or original["factors"] != rec["factors"]:
                    raise ValueError("Original and repeated conditions differ.")
                earlier = inp.read(
                    inp.require_digest(directory / "predictions" / f"{key}.json", original["predictions"])
                )
                with np.load(
                    inp.require_digest(directory / f"{key}.npz", original["rows"]), allow_pickle=False
                ) as saved:
                    before = dict(saved)
            for side, task in zip(SIDES, pair.tasks, strict=True):
                values, point = rp.gen.score(task, rows[task], replay[task])
                if not np.array_equal(values, actual[task]) or point != rec["tasks"][task]:
                    raise ValueError("Replay scores disagree with text.")
                arrays[f"{i}/{key}/{side}"] = values
                data["completions"] += len(values)
                current = (task, replay[task], values)
                if key in REPEATS:
                    compare("repeat", ref_key, side, endpoints[ref_key, side], current)
                else:
                    origin = (task, earlier[task], before[task])
                    compare(source, key, side, origin, current)
                    if key in ("raw", "zero"):
                        endpoints[key, side] = current
                        # The independently repeated grid anchors were not used to fit the original curves.
                        extra = rp.ev.directory(pair, "score_grid")
                        ref = checked(extra / f"{key}.json", grid)
                        if ref["spec"] != original["spec"] or ref["factors"] != original["factors"]:
                            raise ValueError("Original grid endpoints use another model.")
                        extra_text = inp.read(
                            inp.require_digest(extra / "predictions" / f"{key}.json", ref["predictions"])
                        )
                        with np.load(
                            inp.require_digest(extra / f"{key}.npz", ref["rows"]), allow_pickle=False
                        ) as z:
                            compare("grid_repeat", key, side, origin, (task, extra_text[task], z[task]))
            data["seconds"] += rec["seconds"]
        if previous is not None:
            prompt, digest, engine = previous
            compare(
                "adjacent",
                "zero",
                "old",
                prompt,
                endpoints["zero", "old"],
                same_engine=engine == session,
                same_weights=digest == projections["zero"],
            )
        previous = endpoints["raw", "new"], projections["raw"], session
        print(name, i, info["unique"], data["completions"], flush=True)
    if len(receipts) != n * 168 or data["completions"] != main["completions"] // 44 * 167:
        raise ValueError("Missing replay records.")
    data["manifest"] = inp.digest(receipts)
    inp.run.write_json(folder / "replication.json", receipts)
    output = EXPORT / name / "replication.npz"
    digest = facts.pack(output, data, arrays)
    output.with_suffix(".sha256").write_text(digest + "\n")


def attach(name, study, grid, cells, root):
    path = root / name / "replication.npz"
    digest = path.with_suffix(".sha256").read_text().strip()
    data, arrays = facts.unpack(path, digest)
    audit = study["audit"]
    n = len(cells)
    if (
        data["group"] != name
        or data["source"] != audit["manifest"]
        or data["grid"] != grid["manifest"]
        or len(data["cells"]) != n
        or len(arrays) != n * 167 * 2
        or len(data["changes"]) != n * (167 * 2 + 4) + n - 1
        or data["completions"] != audit["completions"] // 44 * 167
    ):
        raise ValueError("Replay inventory mismatch.")
    repeated = []
    fingerprints = []
    checks = {(v["i"], v["kind"], v["label"], v["side"]): v for v in data["changes"]}
    previous = None

    def check(kind, key, side, baseline, values):
        info = checks[i, kind, key, side]
        diff = values - baseline
        r.require_equal(100 * diff.mean(), info["shift"])
        r.require_equal(np.abs(diff).mean(), info["avg"])
        r.require_equal(np.abs(diff).max(), info["max"])
        if (
            info["count"] != len(diff)
            or info["changed"] != np.count_nonzero(diff)
            or info["task"] != cell.tasks[SIDES.index(side)]
            or not 0 <= info["changed"] <= info["text"] <= len(diff)
        ):
            raise ValueError("Different repeated scores.")

    for cell, marker in zip(cells, data["cells"], strict=True):
        i = cell.i
        doc = marker["proof"]
        h = doc["projections"]
        if (
            marker["i"] != i
            or marker["tasks"] != list(cell.tasks)
            or doc["engine"] != marker["identity"]["session"]
            or marker["unique"] != len(set(h.values()))
            or set(h) != KEYS
            or set(doc["order"]) != KEYS
            or any(h[k] != h[k.removeprefix("repeat-")] for k in REPEATS)
        ):
            raise ValueError("Different engine or checkpoint order.")
        replay = copy(cell)
        for role, side in zip(ROLES, SIDES, strict=True):
            original = getattr(cell, role)
            values = {key: arrays[f"{i}/{key}/{side}"] for key in sorted(KEYS)}
            if set(original) != KEYS or any(
                x.shape != original["zero"].shape or not np.all((x >= 0) & (x <= 1)) for x in values.values()
            ):
                raise ValueError("Invalid or incomplete replay score arrays.")
            setattr(replay, role, values)
            for key, value in values.items():
                if key in REPEATS:
                    base = key.removeprefix("repeat-")
                    check("repeat", base, side, values[base], value)
                else:
                    check("score_grid" if "@" in key else "generation", key, side, original[key], value)
            for key in ("zero", "raw"):
                grid_row = next(
                    v for v in grid["repeats"] if (v["i"], v["name"], v["side"]) == (i, key, side)
                )
                if any(
                    grid_row[k] != checks[i, "grid_repeat", key, side][k]
                    for k in ("task", "changed", "count", "text", "finish", "max", "avg")
                ):
                    raise ValueError("Different original endpoint comparison.")
        if previous is not None:
            check("adjacent", "zero", "old", repeated[-1].after["raw"], replay.before["zero"])
            entry = checks[i, "adjacent", "zero", "old"]
            if entry["same_weights"] != (previous["projections"]["raw"] == h["zero"]) or entry[
                "same_engine"
            ] != (previous["engine"] == doc["engine"]):
                raise ValueError("Unverified adjacent digest.")
        previous = doc
        repeated.append(replay)
        fingerprints.append(
            dict(
                i=i,
                engine=doc["engine"],
                gpu=doc["physical_gpu"],
                weights=marker["unique"],
                proof=marker["receipt"],
                raw=h["raw"],
                zero=h["zero"],
                device=doc["device"],
            )
        )
    proof = {k: v for k, v in data.items() if k not in ("cells", "changes")}
    proof.update(
        conditions=167 * n,
        packet=digest,
        switches=fingerprints,
        version=data["cells"][0]["proof"]["version"],
        configuration=data["cells"][0]["proof"]["configuration"],
    )
    return repeated, proof, data["changes"]


def summary(name, root=EXPORT, out=r.OUT):
    study, full = facts.load_group(name, root)
    grid = score_packet.attach(name, study, full, root)
    cells = [full[i, i + 1, BASE] for i in range(1, len(study["audit"]["order"]))]
    replays, proof, changes = attach(name, study, grid, cells, root)
    datasets = sm.collect(replays) | sensitivity(cells, replays) | dict(changes=changes)
    destination = out / "replication" / name
    destination.mkdir(exist_ok=True, parents=True)
    for key, values in datasets.items():
        tables.save_csv(destination / f"{key}.csv", values)
    proof["tables"] = {k: len(v) for k, v in datasets.items()}
    proof["sha256"] = {k: sha256((destination / f"{k}.csv").read_bytes()).hexdigest() for k in datasets}
    (destination / "verification.json").write_text(json.dumps(proof, sort_keys=True, indent=2) + "\n")
    print(name, proof["conditions"], proof["completions"], proof["tables"])


def load_tables(folder, doc):
    import csv

    result = {}
    for key, count in doc["tables"].items():
        file = folder / f"{key}.csv"
        if sha256(file.read_bytes()).hexdigest() != doc["sha256"][key]:
            raise ValueError(f"Changed replay table {key}.")
        with file.open(newline="", encoding="utf8") as f:
            rows = list(csv.DictReader(f))
        if len(rows) != count:
            raise ValueError(f"Incomplete replay table {key}.")
        result[key] = rows
    return result


def check_support(row, n):
    stages = list(map(int, row["switches"].split()))
    k, count, complete = map(int, (row["n"], row["folds"], row["complete"]))
    limit = {"whole": 1, "heldout": sm.FOLDS}[row["mode"]]
    if (
        stages != sorted(set(stages))
        or len(stages) != k
        or not set(stages) <= set(range(1, n + 1))
        or not 0 <= complete <= k
        or not k + (limit - 1) * complete <= count <= (limit - 1) * k + complete
        or (row.get("tv") and not 0 <= float(row["tv"]) <= 1 + sm.TOL)
        or any(
            k.endswith(("_new", "_old", "_loss")) and x and not abs(float(x)) <= 100 + sm.TOL
            for k, x in row.items()
        )
    ):
        raise ValueError("Invalid support or score range in a replay contrast.")


def proof(panel):
    folder = panel.path.parent / "replication" / panel.name
    doc = json.loads((folder / "verification.json").read_bytes())
    n = panel.n
    if (
        doc["conditions"] != 167 * n
        or doc["completions"] != panel.audit["completions"] // 44 * 167
        or doc["source"] != panel.audit["manifest"]
        or doc["grid"] != panel.score["manifest"]
        or [v["i"] for v in doc["switches"]] != list(range(1, n + 1))
        or doc["tables"]
        != panel.score["tables"] | dict(sensitivity=208, weights=170 * n, changes=339 * n - 1)
    ):
        raise ValueError("Unpaired replay inventory.")
    tables = load_tables(folder, doc)
    for key, labels in (
        ("weights", ("i", "goal", "fold", "label")),
        ("sensitivity", ("left", "right", "goal", "mode", "support")),
        ("changes", ("i", "side", "kind", "label")),
        ("score_points", ("i", "label", "alpha")),
    ):
        if len({tuple(row[k] for k in labels) for row in tables[key]}) != len(tables[key]):
            raise ValueError(f"Duplicate replay results in {key}.")
    if any(not 0 <= tv <= 1 + sm.TOL for tv in r.defined(tables["weights"], "tv")):
        raise ValueError("Invalid change of mixture weights.")
    for row in tables["sensitivity"]:
        check_support(row, n)
        if row["support"] == "common" and int(row["n"]) and row["mode"] == "whole":
            if abs(float(row["refit_abs_new"])) > 4 * sm.TOL:
                raise ValueError("Unmatched repeated score targets.")
        if not int(row["n"]):
            continue
        r.require_equal(row["original_L"], row["fixed_L"])
        if row["support"] == "original":
            pair = {k: row[k] for k in ("left", "right", "goal")}
            if row["mode"] == "whole":
                for metric in MEASURES:
                    old = panel.get("score_matched", metric=metric, support="pair", **pair)
                    if old["switches"] != row["switches"]:
                        raise ValueError("Mismatched original fitted support.")
                    if metric == "new":
                        if (
                            any(
                                abs(float(row[field])) > 4 * sm.TOL
                                for field in ("original_new", "original_abs_new")
                            )
                            or float(old["mean"]) != 0.0
                        ):
                            raise ValueError("Different greedy score targets.")
                    else:
                        r.require_equal(row["original_" + metric], old["mean"])
            else:
                old = panel.get("score_crossfit", **pair)
                if any(old[k] != row[k] for k in ("n", "folds", "complete")):
                    raise ValueError("Mismatched original held-out support.")
                for metric in MEASURES:
                    r.require_equal(row["original_" + metric], old[metric])
                r.require_equal(row["original_abs_new"], old["gap_between"])
    return doc, tables


def cross_session(switches, sessions, changes, checks):
    """Compare independently checked deployments when the transfer anchors reproduce the first run."""
    labels = {"zero": "zero", "raw": BASE + ".natural"}
    endpoints = []
    identical = True
    for i, (x, y) in enumerate(zip(switches, sessions, strict=True), 1):
        if x["i"] != i or x["engine"] == y["engine"]:
            raise ValueError("Expected separate replay and transfer sessions at a common switch.")
        for key, tag in labels.items():
            if x[key] != y["projections"][tag]:
                raise ValueError("Different deployed Q/V weights on the common endpoints.")
            for side in SIDES:
                a = r.one(changes, i=i, label=key, side=side, kind="generation")
                b = r.one(checks, i=i, label=tag, side=side, mode="between")
                if (a["count"], a["task"]) != (b["count"], b["task"]):
                    raise ValueError("Different panels at a common endpoint.")
                identical &= all(int(b[k]) == 0 for k in ("text", "finish", "changed"))
                endpoints.append(a)
    if not identical:
        return None
    return 2*len(switches), *(sum(int(z[k]) for z in endpoints) for k in ("count", "text", "changed"))


def present(panels, out=r.OUT):
    from . import transfer_scores
    page = [
        "# 五档幅度在同一引擎内生成的复核",
        "[总览](overview.md) · [原始匹配结果](score-matching.md) · [复核协议](../README.md)",
        "原实验在首轮生成零幅度和全幅度结果，随后另起进程补三档中间幅度。补测也在每个切换重复零幅度和原更新两个端点。以下统计两次的同题差异。单行最大变化取一个切换、一个端点、一侧任务的平均分差绝对值，单位为百分点。",
    ]

    def diff(title, rows):
        return [
            title,
            *(sum(int(d[k]) for d in rows) for k in ("count", "text", "finish", "changed")),
            fmt(max(abs(float(d["shift"])) for d in rows), 3),
        ]

    rows = []
    for p in panels:
        repeats = p.score["repeats"]
        rows.append([p.title, *(sum(v[k] for v in repeats) for k in ("count", "text", "finish", "changed"))])
    page.append(table(["设置", "输出", "文本有差异", "终止原因有差异", "得分有差异"], rows))
    page.append(
        "观察到 Ouro 的端点差异后，额外复测了 Ouro 的全部 16 次切换。每次切换在同一 vLLM 引擎内生成全部 165 个状态，再重做两个端点。部分切换共享引擎。每个状态都在旧题生成前和新题生成后核对实际 Q/V 权重。两次匹配均使用相同的教师强制结果，原表保留首次评测。下表区分跨轮次生成、同次引擎重复和相邻切换的端点核对。"
    )
    pairs = [
        ("joint", "raw", "联合 − 原更新"),
        ("activation", "raw", "激活 − 原更新"),
        ("tied", "local", "末轮完整 − 末轮局部"),
        ("joint", "joint.r", "联合 − 旋转"),
        ("joint", "activation", "联合 − 激活"),
        ("joint", "prediction", "联合 − 平均预测"),
        ("joint", "tied", "联合 − 末轮完整"),
        ("tied", "diag", "末轮完整 − 逐次平方和"),
    ]
    for p in panels:
        if p.name not in REPLAYS:
            continue
        doc, data = proof(p)
        page.append(f"## {p.title}")
        prefix = f"replication/{p.name}"
        page.append(
            " · ".join(
                [
                    f"[逐项差异]({prefix}/changes.csv)",
                    f"[权重]({prefix}/weights.csv)",
                    f"[完整比较]({prefix}/sensitivity.csv)",
                    f"[复测得分匹配]({prefix}/score_matched.csv)",
                    f"[四折留出]({prefix}/score_crossfit.csv)",
                    f"[权重指纹]({prefix}/verification.json)",
                ]
            )
        )
        changes = data["changes"]
        moved, scores = transfer_scores.proof(p)
        endpoints = cross_session(doc["switches"], moved["sessions"], changes, scores["checks"])
        if endpoints is not None:
            weights, count, text, changed = endpoints
            page.append(
                f"另把复测的零更新和原更新与[移植生成](transfer-scores/{p.name}/verification.json)逐次对照。"
                f"两次使用不同的引擎进程。{weights} 对同名端点的实际 Q/V 权重指纹逐对一致。"
                f"移植端点的输出与首轮逐条相同，因此可用复测相对首轮的差异计数。"
                f"共 {count:,} 条配对输出，{text:,} 条文本不同，{changed:,} 条得分不同。"
                "该检查只核实 Q/V 投影和输出，未隔离底层算子与执行环境。"
            )
        adjacent = r.select(changes, kind="adjacent")
        unique = sum(x["weights"] == 165 for x in doc["switches"])
        ties = sum(x["same_weights"] == "True" for x in adjacent)
        same = sum(x["same_engine"] == "True" for x in adjacent)
        page.append(
            f"共 {doc['completions']:,} 条复测输出。{unique}/{p.n} 次切换有 165 个不同的部署权重指纹。"
            f"跨切换的同一检查点在 {ties}/{p.n - 1} 对中具有相同的 Q/V 指纹，其中跨切换复用了同一引擎的有 {same} 对。"
        )
        groups = [
            ("grid_repeat", "首轮与补测的两个端点"),
            ("generation", "首轮与整组复测的 42 个状态"),
            ("score_grid", "三档补测与整组复测的 123 个状态"),
            ("repeat", "整组复测内两端点首尾重复"),
            ("adjacent", "相邻切换的同一任务和检查点"),
        ]
        page.append(
            table(
                ["核查对象", "输出", "文本差异", "终止差异", "得分差异", "单行最大变化"],
                [diff(label, r.select(changes, kind=k)) for k, label in groups],
            )
        )
        page.append(
            "下表只比较新题。原增益是原更新相对零幅度的生成得分变化。补测和整组复测各自重新测量了零幅度和原更新。均以百分点计。"
        )
        anchors = []
        for i in range(1, p.n + 1):
            prior = float(p.get("score_points", i=i, label="raw", alpha=1.0)["new"])
            estimates = []
            for kind in ("grid_repeat", "generation"):
                zero, raw = [
                    float(r.one(changes, i=i, kind=kind, side="new", label=x)["shift"])
                    for x in ("zero", "raw")
                ]
                estimates.append(prior + raw - zero)
            value = r.one(data["score_points"], i=i, label="raw", alpha=1.0)
            r.require_equal(estimates[-1], value["new"])
            anchors.append([p.order[i], fmt(prior, 3), *[fmt(x, 3) for x in estimates]])
        page.append(table(["新任务", "原增益", "补测增益", "整组复测增益"], anchors))
        page.append(
            "匹配目标为新题原增益的 50% 或 80%。旧题分差按左减右，单位为百分点。新题偏差是两臂平均增益差的绝对值，按切换或留出折计算。固定权重将首次选定的两档和概率用于复测，新题得分可以不再匹配。重拟合则在复测中重选目标和权重。权重变化为两臂五档概率分布在两次拟合之间的平均总变差距离，取值为 0 至 1。"
        )
        for mode in ("whole", "heldout"):
            items, fixed = [], []
            for x, y, title in pairs:
                for goal in sm.s.GOALS:
                    sel = dict(mode=mode, left=x, right=y, goal=goal)
                    initial, both = [
                        r.one(data["sensitivity"], support=k, **sel) for k in ("original", "common")
                    ]

                    def coverage(row):
                        if mode == "heldout":
                            return row["n"] + " / " + row["folds"]
                        return row["n"]

                    def triple(metric):
                        return " / ".join(
                            fmt(both.get(k + "_" + metric), 2) for k in ("original", "fixed", "refit")
                        )

                    fixed.append(
                        [
                            title,
                            f"{goal:.0%}",
                            coverage(initial),
                            *[
                                fmt(initial.get(k), 2)
                                for k in ("original_old", "fixed_old", "original_abs_new", "fixed_abs_new")
                            ],
                        ]
                    )
                    items.append(
                        [
                            title,
                            f"{goal:.0%}",
                            coverage(both),
                            triple("old"),
                            triple("abs_new"),
                            *[fmt(both.get(k), 5) for k in ("original_L", "refit_L")],
                            fmt(both.get("tv"), 3),
                        ]
                    )
            if mode == "heldout":
                page.append("### 四折留出")
                page.append(
                    "每次切换内，分差按相应任务留出题数加权，权重变化按有解折和两臂等权。最后对切换等权。共同覆盖要求每个纳入的折在两次拟合时对两臂都有解。"
                )
            else:
                page.append("### 全样本拟合")
                page.append("按构造初次与重拟合各自的新题平均增益差为零。")
            unit = "切换数" if mode == "whole" else "切换数 / 折数"
            page.append("首次两臂都有解的全部观测，固定首次概率复测。")
            page.append(
                table(
                    ["配对", "目标", unit, "初次旧题分差", "复测旧题分差", "初次新题偏差", "复测新题偏差"],
                    fixed,
                )
            )
            page.append(
                "两次均能匹配的共同观测。每组三个数字依次为初次、固定权重复测、重新拟合。KL 差的单位为 nat。"
            )
            page.append(
                table(
                    [
                        "配对",
                        "目标",
                        unit,
                        "旧题分差",
                        "新题偏差",
                        "初次 KL 差",
                        "重拟合 KL 差",
                        "权重变化",
                    ],
                    items,
                )
            )
    (Path(out) / "same-process.md").write_text("\n\n".join(page) + "\n", encoding="utf8")


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("export", "summary", "present"))
    parser.add_argument("group", choices=REPLAYS, nargs="?")
    parser.add_argument("--root", type=Path, default=EXPORT)
    parser.add_argument("--out", type=Path, default=r.OUT)
    args = parser.parse_args()
    if args.action == "present":
        if args.group:
            parser.error("Present requires the complete reports.")
        present(r.load(args.out), args.out)
    elif not args.group:
        parser.error("Supply a model and benchmark.")
    elif args.action == "export":
        export(args.group)
    else:
        summary(args.group, root=args.root, out=args.out)
