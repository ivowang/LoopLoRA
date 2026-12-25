"""CPU-only high-budget breakdown from an immutably pinned Motivation tree."""

import csv
import io
import json
import subprocess
import unicodedata
from functools import lru_cache
from itertools import combinations
from math import isclose
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from .tables import table
from .analysis import BINARY, DRAWS, SEED, clustered, extract, load_table
from .catalog import TAGS, digest, read_csv, require, sha
from .measure import grade, unpack, write_csv

REVISION = "52575ccb4d9ad397fe16dc1914c8abca2402f30a"
REPO = Path(__file__).resolve().parents[2]
REPORT = Path(__file__).resolve().parent / "report"
OUTPUT = REPORT / "inflora-budgets"
STUDY = "experiments/inflora_scaling"
BUDGETS = (64000, 128000, 256000)
KEYS = ("A", "P", "F", "loss", "gain")


def blob(path):
    return subprocess.check_output(["git", "-C", str(REPO), "cat-file", "blob", f"{REVISION}:{path}"])


def records(path):
    return list(csv.DictReader(io.StringIO(blob(path).decode())))


@lru_cache(None)
def groups(bench):
    from experiments.shared_loop.protocol import recipe

    root = Path(recipe("ouro", bench, "lag").manifest).parent
    manifest = json.loads(
        blob(
            "experiments/"
            + (
                "trace-order1-seed11/trace-manifest.json"
                if bench == "trace"
                else "crg-algorithmic-seed11/data-manifest.json"
            )
        )
    )

    def read(t, name):
        path = root / t / f"{name}.jsonl"
        require(sha(path) == manifest["tasks"][t]["splits"][name]["sha256"], f"Changed {t} {name}")
        return [json.loads(line) for line in path.read_text().splitlines()]

    def normalized(x):
        return " ".join(unicodedata.normalize("NFKC", x["prompt"]).split())

    dev = {}
    for r in records("docs/studies/peft-scaling-replication/splits.csv"):
        if r["benchmark"] != bench:
            continue
        task = r["task"]
        test = {normalized(v) for v in read(task, "test")}
        dev[task] = [v for v in read(task, "dev") if normalized(v) not in test][:256]
        require(
            digest([v["id"] for v in dev[task]]) == r["dev_ids_sha256"]
            and len({normalized(v) for v in dev[task]}) == int(r["unique_normalized_dev_prompts"]),
            "Development set or clusters changed",
        )
    return dev


def coverage(stages, n):
    require(
        n > 1 and len(stages) == len(set(stages)) and set(stages) <= set(range(1, n + 1)),
        "Invalid or repeated stage",
    )
    return len(stages) == n


def components(a, p):
    require(
        a.ndim == 1
        and a.shape == p.shape
        and len(a)
        and np.all((a >= 0) & (a <= 100) & (p >= 0) & (p <= 100)),
        "Invalid prompt scores",
    )
    diff = a - p
    return np.column_stack((a, p, diff, np.maximum(0, diff), np.maximum(0, -diff)))


def diagnose(a, p, m, pre, *, binary):
    """All scores refer to the same questions. No first-stage initialization is imputed."""
    row = dict(zip(KEYS, components(a, p).mean(0), strict=True))
    for x in (m, pre):
        require(x is None or (x.shape == a.shape and np.all((0 <= x) & (x <= 100))), "Unpaired scores")
    require(m is not None, "Missing mixed reference")
    if binary:
        require(
            all(set(np.unique(x)) <= {0, 100} for x in (a, p, m, pre) if x is not None),
            "Continuous score in binary task",
        )
    return row | dict(
        M=m.mean(),
        M_A=(m - a).mean(),
        M_P=(m - p).mean(),
        pre=None if pre is None else pre.mean(),
        learn=None if pre is None else (a - pre).mean(),
        lost=int((a > p).sum()) if binary else None,
        gained=int((a < p).sum()) if binary else None,
    )


def contributions(rows, fields):
    n = len(rows)
    require(n > 1 and n == len({r["task"] for r in rows}), "Incomplete or repeated tasks")
    for field in fields:
        total = sum(r[field] for r in rows)
        for r in rows:
            r["share_" + field] = r[field] / n
            r["without_" + field] = (total - r[field]) / (n - 1)


def shift(low, high, ids, natural, draws=DRAWS):
    """Before and after the last switch. The subset is the same at both budgets."""
    require(
        low.shape == high.shape == (len(ids), 4)
        and all(set(np.unique(x[:, 2:])) <= {0, 1} for x in (low, high)),
        "Unpaired termination flags",
    )
    include = (
        ~np.any(np.column_stack([low[:, 2:], high[:, 2:]]), axis=1) if natural else np.ones(len(ids), bool)
    )
    if not include.any():
        return dict(n=0, low_shift=None, high_shift=None, change=None, lower=None, upper=None)
    a, b = [x[include, 1] - x[include, 0] for x in (low, high)]
    boot = clustered(b - a, np.asarray(ids)[include], n=draws, seed=SEED)
    lo, hi = np.quantile(boot, [0.025, 0.975])
    return dict(
        n=int(include.sum()),
        low_shift=a.mean(),
        high_shift=b.mean(),
        change=(b - a).mean(),
        lower=lo,
        upper=hi,
    )


def estimate(cells, clusters, draws=DRAWS):
    require(len(cells) == len(clusters) > 1, "Task or cluster count")
    values, samples = [], []
    for i, (block, ids) in enumerate(zip(cells, clusters, strict=True)):
        require(block.shape == (len(ids), len(KEYS)), "Unaligned paired questions")
        values.append(block.mean(0))
        samples.append(clustered(block, ids, n=draws, seed=SEED * 100 + 10 * len(cells) + i))
    return np.mean(values, axis=0), np.mean(samples, axis=0)


def cell(z, folder, task, dev, proof, item, *, method="inflora"):
    pair = []
    for kind in ("primary", "replay"):
        f = f"{folder}/{kind}/{task}"
        meta = json.loads(z.read(f + ".json"))
        src = meta["source"]
        require(
            digest(meta) == item[kind]
            and meta["projection_sha256"] == proof["merged"]
            and src["training_record"] == proof["record"]
            and src["method"] == proof["method"] == method
            and src["kind"] == kind
            and src["task"] == task
            and item["responses"] == meta["rows_sha256"]
            and all(src[k] == proof[k] for k in ("k", "tag", "budget", "step", "examples", "model", "tokens"))
            and src["ids"] == item["ids"] == digest([v["id"] for v in dev])
            and isclose(meta["score"] * 100, item["score"], abs_tol=1e-8),
            "Wrong prediction receipt",
        )
        pair.append(unpack(meta, z.read(f + ".jsonl.gz")))
    require(pair[0] == pair[1], "Primary and replay disagree")
    return grade(task, dev, pair[0], item["score"] / 100)


def verify(tag, budget, stages, dev):
    """Keep original endpoints. Intermediate 4k, 16k and 64k stages use supplemental reads."""
    results, order, clusters, extra_scores = {}, list(dev), {}, {}
    for extra in (False, True):
        selected = [r for r in stages if (budget in (4000, 16000, 64000) and int(r["k"]) < len(dev)) == extra]
        if not selected:
            continue
        base, name = (f"{STUDY}/extra", "recovered") if extra else (STUDY, "inflora")
        archive = blob(f"{base}/records/{tag}/{name}-{budget}.zip")
        with ZipFile(io.BytesIO(archive)) as z:
            require(len(z.namelist()) == len(set(z.namelist())), "Ambiguous archive")
            for r in selected:
                j = int(r["k"])
                proof = json.loads(blob(f"{base}/evidence/{tag}/inflora-{budget}-{j:02d}.json"))
                require(
                    (tag, budget, j, int(r["steps"]), r["model"], int(r["examples"]), int(r["target_tokens"]))
                    == tuple(proof[k] for k in ("tag", "budget", "k", "step", "model", "examples", "tokens"))
                    and r["last_task"] == order[j - 1]
                    and [x["task"] for x in proof["scores"]] == order,
                    "Stage or matrix differs",
                )
                folder = f"{name}/{tag}/{budget}/eval/{proof['step']:06d}"
                results[j] = {}
                for item in proof["scores"]:
                    t = item["task"]
                    require(isclose(item["score"], float(r[t]), abs_tol=1.0e-8), "Changed task score")
                    entries = cell(z, folder, t, dev[t], proof, item)
                    ids = [x["cluster"] for x in entries]
                    require(clusters.setdefault(t, ids) == ids, "Different prompt alignment")
                    results[j][t] = np.array([x["value"] for x in entries])
                    extra_scores[j, t] = {
                        k: np.array([x[k] for x in entries]) for k in ("trim", "length", "tokens", "valid")
                    }
    return results, clusters, extra_scores


def best_after(values, task, position, last):
    """Retrospective maximum on each question, excluding all pre-acquisition evaluations."""
    require(1 <= position <= last and all(j in values for j in range(position, last + 1)), "Missing stage")
    return np.maximum.reduce([values[j][task] for j in range(position, last + 1)])


def summary(tag, reference):
    dev = groups(tag.split("-")[1])
    tasks, n = list(dev), len(dev)
    path = f"{STUDY}/report/{tag}/"
    matrix = records(path + "serial.csv")
    controls = {(int(v["budget"]), v["task"]): v for v in records(f"{STUDY}/controls/{tag}.csv")}
    receipts = {
        (int(r["budget"]), r["task"]): r
        for r in read_csv(REPORT / "receipts.csv")
        if r["method"] == "fisher" and r["tag"] == tag and r["stage"] == r["position"]
    }
    curves = {int(v["budget"]): v for v in records(path + "averages.csv") if int(v["k"]) == n}
    levels, contrasts, per_task, stages, task_contrasts, shifts, replies = [], [], [], [], [], [], []
    previous, panel, last = {}, None, {}
    for budget in BUDGETS:
        picked = [x for x in matrix if int(x["budget"]) == budget]
        key = dict(tag=tag, budget=budget)
        complete = coverage([int(x["k"]) for x in picked], n)
        row = key | dict(
            stages=len(picked),
            tasks=n,
            questions=sum(map(len, dev.values())),
            mixed=None,
            **dict.fromkeys(KEYS + ("M_A", "M_P")),
        )
        levels.append(row)
        m_by_task = {}
        for t in tasks:
            control, receipt = controls[budget, t], receipts[budget, t]
            prior, ids, _ = extract(reference, t, [budget // 1000])
            m = prior[:, 0, 3]
            require(
                control["ids"] == receipt["ids"] == digest([v["id"] for v in dev[t]])
                and int(control["rows"]) == len(m)
                and isclose(float(control["score"]), m.mean(), abs_tol=1.0e-8),
                "Changed mixed control",
            )
            m_by_task[t] = (m, ids)
        row["mixed"] = np.mean([m.mean() for m, _ in m_by_task.values()])
        if budget not in curves:
            require(not picked, "Cannot grade unpublished single-arm checkpoints")
            continue
        require(
            isclose(row["mixed"], float(curves[budget]["all_mixed"]), abs_tol=1.0e-8),
            "Paired reference differs",
        )
        values, clusters, aux = verify(tag, budget, picked, dev)
        require(
            n in values and (panel is None or clusters == panel), "Incomplete endpoint or misaligned prompts"
        )
        panel = clusters
        row["P"] = np.mean([values[n][t].mean() for t in tasks])
        row["M_P"] = row["mixed"] - row["P"]
        require(isclose(row["P"], float(curves[budget]["all_inflora"]), abs_tol=1.0e-8), "Endpoint differs")
        positions = {int(r["k"]): r for r in picked}
        for k in sorted(positions):
            for i, t in enumerate(tasks, 1):
                stages.append(
                    key
                    | dict(
                        position=i,
                        task=t,
                        stage=k,
                        learned=tasks[k - 1],
                        seen=int(positions[k]["examples"]),
                        mean=values[k][t].mean(),
                    )
                )
        if not complete:
            continue
        blocks, detail = [], []
        seen = 0
        for i, t in enumerate(tasks, 1):
            receipt = receipts[budget, t]
            m, ids = m_by_task[t]
            step = positions[i]
            require(
                np.array_equal(ids, panel[t])
                and int(step["examples"]) == int(receipt["seen"]) == seen + int(receipt["current_examples"]),
                "Mixed questions, exposures or scores differ",
            )
            seen = int(step["examples"])
            a, p = values[i][t], values[n][t]
            post = best_after(values, t, i, n)
            pre = values[i - 1][t] if i > 1 else None
            block = components(a, p)
            blocks.append(block)
            record = key | dict(
                position=i,
                task=t,
                n=len(a),
                exposures=int(receipt["current_examples"]),
                before=seen - int(receipt["current_examples"]),
                after=budget - seen,
            )
            record.update(diagnose(a, p, m, pre, binary=t in BINARY))
            record["last_change"] = (p - values[n - 1][t]).mean() if i < n else None
            if i < n:
                last[budget, t] = np.column_stack(
                    (values[n - 1][t], p, aux[n - 1, t]["length"], aux[n, t]["length"])
                )
            for k, s in ((i, "A"), (n, "P")):
                record["trim_" + s] = aux[k, t]["trim"].mean()
                record["limit_" + s] = aux[k, t]["length"].sum()
                record["tokens_" + s] = aux[k, t]["tokens"].mean()
                record["invalid_" + s] = int((aux[k, t]["valid"] == 0).sum()) if tag.endswith("crg") else None
            detail.append(record)
            for j, c in enumerate(ids):
                replies.append(
                    key
                    | dict(
                        position=i,
                        task=t,
                        item=j,
                        cluster=c,
                        M=m[j],
                        pre=pre[j] if pre is not None else None,
                        A=a[j],
                        P=p[j],
                        before_last=values[n - 1][t][j] if i < n else None,
                        cap_before_last=aux[n - 1, t]["length"][j] if i < n else None,
                        cap_A=aux[i, t]["length"][j],
                        cap_P=aux[n, t]["length"][j],
                        trim_A=aux[i, t]["trim"][j],
                        trim_P=aux[n, t]["trim"][j],
                        best_after_A=post[j],
                    )
                )
        require(
            seen == budget and isclose(np.mean([e["M"] for e in detail]), row["mixed"], abs_tol=1.0e-8),
            "Different mixed control",
        )
        contributions(detail, ("M_A", "F", "M_P"))
        per_task.extend(detail)
        points = np.mean([b.mean(0) for b in blocks], 0)
        row.update(zip(KEYS, points, strict=True))
        row["M_A"] = row["mixed"] - row["A"]
        previous[budget] = blocks
    for low, high in combinations(previous, 2):
        delta = [right - left for left, right in zip(previous[low], previous[high], strict=True)]
        vals, boot = estimate(delta, [panel[t] for t in tasks])
        record = dict(tag=tag, low=low, high=high)
        for i, k in enumerate(KEYS):
            record[k] = vals[i]
            record[k + "_lo"], record[k + "_hi"] = np.quantile(boot[:, i], [0.025, 0.975])
        require(
            isclose(record["P"], record["A"] - record["F"], abs_tol=1.0e-8)
            and isclose(record["F"], record["loss"] - record["gain"], abs_tol=1.0e-8),
            "Inconsistent changes",
        )
        contrasts.append(record)
        by_task = {(r["budget"], r["task"]): r for r in per_task}
        gap = []
        for t in tasks:
            lo, hi = by_task[low, t], by_task[high, t]
            change = dict(tag=tag, low=low, high=high, task=t, n=lo["n"])
            for k in KEYS + ("M", "M_A", "M_P", "pre", "learn", "last_change"):
                change[k] = hi[k] - lo[k] if lo[k] is not None else None
            gap.append(change)
            if t != tasks[-1]:
                for natural in (False, True):
                    stat = shift(last[low, t], last[high, t], panel[t], natural)
                    if not natural:
                        require(
                            isclose(stat["change"], change["last_change"], abs_tol=1e-8),
                            "Wrong effect of the last stage",
                        )
                    shifts.append(
                        dict(
                            tag=tag,
                            low=low,
                            high=high,
                            task=t,
                            last=tasks[-1],
                            subset="four_stops" if natural else "all",
                            **stat,
                        )
                    )
        contributions(gap, ("A", "F", "P", "M_P"))
        task_contrasts.extend(gap)
    return levels, contrasts, per_task, stages, task_contrasts, shifts, replies


def render(levels, contrasts, per_task):
    def fmt(v):
        return "—" if v is None else f"{v:.3f}"

    def ci(r, k):
        return f"{r[k]:+.3f} [{r[k + '_lo']:+.3f}, {r[k + '_hi']:+.3f}]"

    url = "https://github.com/ivowang/LoopLoRA/tree/" + REVISION + "/experiments/inflora_scaling"
    parts = [
        "# 静态 InfLoRA 的高预算阶段分解",
        f"[原机归档 {REVISION[:7]}]({url}) · [复核程序](../../paired_history.py) · [各预算](levels.csv) · "
        "[配对分差](contrasts.csv) · [逐任务分差与逐项剔除](task-changes.csv) · [逐任务结果](tasks.csv) · "
        "[逐阶段全矩阵](stages.csv) · [末次切换前后](last-transition.csv) · [即时与终点逐题分数](items.csv.gz)",
        "原生末轮，种子 101，开发集。1k 为 1,000 次监督样本暴露，重复计数。"
        "每档串行模型均重新开始训练。每档只用该档自己的检查点计算后续学习造成的变化。"
        "沿用原机的主评和重放结果，本次只在 CPU 复核。混合列来自同一提交的全任务对照。"
        "Inkling TRACE 的 128k 和 256k 只有混合结果。"
        "完整轨迹的混合分数还与原有逐题档案核对了题号摘要、提示分组及各项得分。"
        "未配齐的阶段不插补，横线表示缺测。Ouro CRG 的 64k 使用补充评测的前九段和原档末段。",
        "A 为各任务刚学完时的平均分，P 为末阶段宏均分。对同题从即时到末阶段，"
        "只保留下降部分的绝对值后取平均得到丢分，只保留上升部分后取平均得到得分。"
        "先对题平均，再对任务等权。F = A − P = 丢分 − 得分。末任务的变化为零，分母含末任务。"
        "与只对旧项平均的净遗忘 L 的关系为 F = (T−1)L/T。",
        table(
            ["设置", "预算", "阶段", "混合", "即时 A", "终点 P", "净遗忘 F", "丢分", "得分"],
            [
                [
                    r["tag"],
                    f"{r['budget'] // 1000}k",
                    f"{r['stages']} / {r['tasks']}",
                    *[fmt(r[k]) for k in ("mixed", *KEYS)],
                ]
                for r in levels
            ],
            left=1,
        ),
        "## 预算配对变化",
        "高预算减低预算，单位为百分点。每项任务内按规范化提示簇重抽 20,000 次，一簇内所有行共同抽取。"
        "各档即时与最终使用同一组权重。方括号为固定训练轨迹下的 95% 分位区间，不含种子、顺序或多重比较校正。",
        table(
            ["设置", "预算", "ΔP", "ΔA", "ΔF", "Δ丢分", "Δ得分"],
            [
                [
                    r["tag"],
                    f"{r['low'] // 1000}k → {r['high'] // 1000}k",
                    *[ci(r, k) for k in ("P", "A", "F", "loss", "gain")],
                ]
                for r in contrasts
            ],
            left=1,
        ),
        "本表复用原机完整轨迹。Ouro CRG 的 128k 和 256k 也出现在[首批核对](../inflora-ouro-crg/README.md)，"
        "统计总训练数时只计一次。全程增加每个任务的暴露量，同时改变了当前任务之前和之后的训练。"
        "ΔA 不能单独区分当前训练量、前序训练影响与评测噪声。",
        "## 同预算的任务分解",
        "M 为混合终点。前为学习该任务之前的得分，段内为 A 减前。首项没有初始读出。"
        "按任务有 M − P = (M − A) + (A − P)。差值保持原符号，例如 A − P 为负表示后续训练后净增分。"
        "末段变化为最后一次切换后减切换前的分数，只列旧任务。丢题与得题仅列二值任务从 A 到 P 的题数。"
        "横线表示不适用或未测量。暴露为本项的实际主监督样本次数。",
        "[末次切换](last-transition.csv)按各档的末阶段减倒数第二阶段计算，再用高档减低档。"
        "all 为全部题，four_stops 仅取两个预算的四次评测都自然结束的题。"
        "各任务分别重抽提示簇 20,000 次，报告逐项 95% 区间。该子集取决于实际输出，不能代表完整题集。",
    ]

    def signed(v):
        return "—" if v is None else f"{v:+.2f}"

    for s in levels:
        batch = [r for r in per_task if (r["tag"], r["budget"]) == (s["tag"], s["budget"])]
        if not batch:
            continue
        parts += [
            f"### {s['tag']} {s['budget'] // 1000}k",
            table(
                [
                    "任务",
                    "题数",
                    "暴露",
                    "前",
                    "段内",
                    "M",
                    "A",
                    "P",
                    "M − A",
                    "A − P",
                    "M − P",
                    "末段变化",
                    "丢题 / 得题",
                ],
                [
                    [
                        r["task"],
                        r["n"],
                        r["exposures"],
                        fmt(r["pre"]),
                        signed(r["learn"]),
                        *[fmt(r[k]) for k in ("M", "A", "P")],
                        *[signed(r[k]) for k in ("M_A", "F", "M_P", "last_change")],
                        "—" if r["lost"] is None else f"{r['lost']} / {r['gained']}",
                    ]
                    for r in batch
                ],
                left=1,
            ),
        ]
    return "\n\n".join(parts) + "\n"


def main():
    buckets = ([], [], [], [], [], [], [])
    references = load_table(REPORT / "observations.csv.gz")
    for tag in TAGS:
        print(tag, flush=True)
        for dest, rows in zip(buckets, summary(tag, references["fisher", tag]), strict=True):
            dest.extend(rows)
    for name, rows in zip(
        ("levels", "contrasts", "tasks", "stages", "task-changes", "last-transition"),
        buckets[:-1],
        strict=True,
    ):
        write_csv(OUTPUT / (name + ".csv"), rows)
    write_csv(OUTPUT / "items.csv.gz", buckets[-1])
    (OUTPUT / "README.md").write_text(render(*buckets[:3]))


if __name__ == "__main__":
    main()
