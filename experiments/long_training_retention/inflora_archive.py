"""Separate, archive-only 128k to 256k comparison for the original Ouro CRG InfLoRA study."""

from argparse import ArgumentParser
import hashlib
import json
import subprocess
from pathlib import Path
from statistics import fmean
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import numpy as np

from .analysis import CRG, DRAWS, SEED, clustered, qbounds
from .catalog import Run, digest, require, sha, tasks
from .combine import REPORT
from .measure import archive_rows, evidence, grade, unpack, write_csv
from .trajectory import matrix, stage_contrasts

TAG = "ouro-crg"
BUDGETS = (128000, 256000)
CONTROL = "bcfc63a029d1437ba89c3d098034365983acb817"
MIXED = "experiments/ouro_peft_scaling/report/records.zip"
KEYS = ("A", "P", "M", "F", "loss", "gain", "advantage")


def check_blob(root, path, revision):
    key = revision + ":" + path.relative_to(root).as_posix()
    blob = subprocess.check_output(["git", "-C", str(REPORT.parents[2]), "cat-file", "blob", key])
    require(hashlib.sha256(blob).hexdigest() == sha(path), f"Archive differs from {key}")


def check_record(event, proof, key):
    require(
        event["stage"] == proof["k"]
        and event["closed"] is not None
        and event["signature"] == proof["training"]
        and key == proof["record"]
        and all(event[k] == proof[k] for k in ("tokens", "step", "model", "examples")),
        "Uncommitted or mismatched stage",
    )


def read_budget(snapshot, budget):
    """Run the originating CPU decoder checks against both stored reads at every boundary."""
    from experiments.inflora_scaling import audit, report
    from experiments.inflora_scaling.protocol import inputs

    run = Run("inflora", TAG, budget)
    source = report.REPO
    dev = inputs(TAG, "dev")
    plan = report.planned(TAG)
    require(budget in BUDGETS and tasks(snapshot, TAG) == tasks(source, TAG) == CRG, "Wrong experiment")
    events = run.boundaries(snapshot)
    stages = [json.loads(evidence(snapshot, run, i + 1).read_text()) for i in range(len(events))]
    report.check_trajectories(TAG, stages)
    cells, path = {}, []
    with ZipFile(run.archive(snapshot)) as z, TemporaryDirectory() as folder:
        root = Path(folder)
        require(len(z.namelist()) == len(set(z.namelist())), "Duplicate archive entry")
        manifest = z.read(f"{run.slug}/manifest.json")
        (root / "manifest.json").write_bytes(manifest)
        signature = parent = digest(json.loads(manifest))
        for file in sorted(name for name in z.namelist() if name.startswith(f"{run.slug}/records/")):
            raw = z.read(file)
            event = json.loads(raw)
            require(event["signature"] == signature and event["parent"] == parent, "Broken record chain")
            parent = hashlib.sha256(raw).hexdigest()
        require(
            parent == stages[-1]["record"]
            and json.loads(z.read(f"{run.slug}/latest.json"))
            == dict(record=parent, signature=signature, step=stages[-1]["step"]),
            "Incomplete archive",
        )
        for k, (record, proof) in enumerate(zip(events, stages, strict=True), 1):
            step = record["step"]
            key = hashlib.sha256(z.read(f"{run.slug}/records/{step:06d}.json")).hexdigest()
            check_record(record, proof, key)
            require(
                proof["k"] == k and (proof["examples"], step, proof["tokens"]) == plan[budget, k],
                "Wrong stage or exposure count",
            )
            report.check_scores(TAG, budget, proof["scores"], plan[budget, k])
            for kind in ("primary", "replay"):
                prefix = Path("eval") / f"{step:06d}" / kind
                (root / prefix).mkdir(parents=True)
                for name in CRG:
                    for suffix in (".json", ".jsonl.gz"):
                        filename = prefix / (name + suffix)
                        (root / filename).write_bytes(z.read(f"{run.slug}/{filename}"))
            settings = dict(record, record=key, micro=proof["microbatches"])
            checked = audit.review(TAG, budget, k, root, settings, False, stages[-1]["calibration"], dev)
            require(checked == proof, "Primary and replay responses do not reproduce the release")
            for i, name in enumerate(CRG, 1):
                stem = root / "eval" / f"{step:06d}" / "primary" / name
                info = json.loads(stem.with_suffix(".json").read_bytes())
                items = unpack(info, stem.with_suffix(".jsonl.gz").read_bytes())
                rows = grade(name, dev[i - 1], items, info["score"])
                cells[k, i] = rows
                path.append(
                    dict(
                        budget=budget,
                        stage=k,
                        learned=CRG[k - 1],
                        seen=proof["examples"],
                        is_seen=int(i <= k),
                        position=i,
                        task=name,
                        score=fmean(r["value"] for r in rows),
                        responses=info["rows_sha256"],
                        model=proof["model"],
                        projection=proof["merged"],
                        ids=info["source"]["ids"],
                    )
                )
    data = {}
    mixed = archive_rows(source, run, {"steps": [events[-1]["step"]]}, dev, True)
    for i, (name, _, control) in enumerate(mixed, 1):
        columns = (cells[i, i], cells[len(CRG), i], control)
        ids = [[r["cluster"] for r in col] for col in columns]
        require(ids[0] == ids[1] == ids[2], "Different prompts")
        data[budget, name] = (np.array([[r["value"] for r in col] for col in columns]).T, ids[0])
    require(len(data) == len(CRG), "Missing mixed control")
    return path, data


def compare(data, order, n=DRAWS):
    keys = KEYS
    means = np.zeros((2, len(keys)))
    draws = np.zeros((n, len(keys)))
    t = len(order)
    for i, name in enumerate(order):
        (lo, g), (hi, h) = (data[b, name] for b in BUDGETS)
        require(len(g) and np.array_equal(g, h) and lo.shape == hi.shape == (len(g), 3), "Unpaired items")
        scores = np.stack([lo, hi], axis=1)
        require(np.isfinite(scores).all() and (scores >= 0).all() and (scores <= 100).all(), "Score range")
        loss = scores[:, :, 0] - scores[:, :, 1]
        require(i < t - 1 or not loss.any(), "Nonzero last-task gap")
        gap = scores[:, :, 1] - scores[:, :, 2]
        x = np.dstack([scores, loss, loss.clip(min=0), (-loss).clip(min=0), gap])
        means += x.mean(0) / t
        draws += clustered(x[:, 1] - x[:, 0], g, n=n, seed=SEED * 100 + 10 * t + i) / t
    budgets = [dict(budget=b, **dict(zip(keys, r, strict=True))) for b, r in zip(BUDGETS, means, strict=True)]
    labels = ["delta_" + k for k in keys]
    change = dict(zip(labels, means[1] - means[0], strict=True))
    change.update(qbounds(dict(zip(labels, draws.T, strict=True)), labels))
    return budgets, change


def overview(output, revision, paths, budgets, change):
    from .tables import interval, num, table

    link = f"https://github.com/ivowang/LoopLoRA/blob/{revision}/experiments/inflora_scaling/report/ouro-crg/README.md"
    blocks = [
        "# 静态 InfLoRA · Ouro × CRG 的 128k 与 256k",
        f"[原机发布记录]({link}) · [计算步骤](../../README.md#原机静态-inflora-补充对照) · [分析说明](../../../../docs/studies/long-training-retention/README.md)",
        "本组使用原机的两条完整串行归档，另配同预算的全任务"
        f"[混合 LoRA 终点](https://github.com/ivowang/LoopLoRA/blob/{CONTROL}/{MIXED})。"
        "两个预算均在原生第四轮评测即时与终点表现，每项 256 道开发题。"
        "A 是各项刚学完的均分，P 是学完所有任务后的均分，F = A − P。M 为混合 LoRA 的终点。"
        "配对区间按相同提示簇重采样 20,000 次。最后一档为实测最高点。",
        table(
            ["指标", "128k", "256k", "256k 减 128k 及 95% 区间"],
            [
                [label, *[num(b[key]) for b in budgets], interval(change, "delta_" + key)]
                for key, label in zip(
                    KEYS,
                    ("即时 A", "终点 P", "混合 M", "净遗忘 F", "逐题丢分", "逐题得分", "串行减混合"),
                    strict=True,
                )
            ],
        ),
        "## 完整阶段表",
        "行表示刚学完的任务，列表示被评测的任务。粗体为即时得分，斜体为尚未学习的任务，最后一行是完整模型得分。"
        "原始实验已生成全部单元。即时和净遗忘分解只用对角线和末行。",
    ]
    for b in BUDGETS:
        by_cell = {(r["stage"], r["position"]): num(r["score"]) for r in paths if r["budget"] == b}
        lines = []
        for k, name in enumerate(CRG, 1):
            cells = []
            for i in range(1, len(CRG) + 1):
                marker = "**" if i == k else "*" if i > k else ""
                cells.append(marker + by_cell[k, i] + marker)
            lines.append([name, *cells])
        blocks.extend([f"### {b // 1000}k", table(["刚学完", *CRG], lines)])
    blocks.append(
        "[原始版本和摘要](source.json) · [阶段分数](path.csv) · [逐题数值](observations.csv.gz) · [预算](budgets.csv) · [配对变化](contrast.csv) · [阶段损失](stages.csv)"
    )
    (output / "README.md").write_text("\n\n".join(blocks) + "\n", encoding="utf8")


def build(snapshot, revision, output):
    from experiments.inflora_scaling import report

    require(len(revision) == 40 and all(c in "0123456789abcdef" for c in revision), "Pin archive commit")
    require(output.resolve() != REPORT.resolve(), "Use a separate directory for archived InfLoRA")
    check_blob(report.REPO, report.REPO / MIXED, CONTROL)
    check_blob(snapshot, snapshot / "docs/studies/peft-scaling-replication/splits.csv", revision)
    paths, data, sources = [], {}, {}
    for b in BUDGETS:
        run = Run("inflora", TAG, b)
        check_blob(snapshot, run.archive(snapshot), revision)
        for k in range(1, len(CRG) + 1):
            check_blob(snapshot, evidence(snapshot, run, k), revision)
        rows, pairs = read_budget(snapshot, b)
        paths.extend(rows)
        data.update(pairs)
        sources[str(b)] = sha(Run("inflora", TAG, b).archive(snapshot))
    budgets, change = compare(data, CRG)
    mats = [matrix([r for r in paths if r["budget"] == b and r["is_seen"]], CRG) for b in BUDGETS]
    flows, _ = stage_contrasts(*mats, CRG)
    require(abs(sum(r["delta_F"] for r in flows) - change["delta_F"]) < 1e-8, "Inconsistent net loss")
    rows = []
    for (b, task), (values, ids) in data.items():
        for i, ((a, p, m), group) in enumerate(zip(values, ids, strict=True)):
            rows.append(dict(budget=b, task=task, item=i, cluster=group, A=a, P=p, M=m))
    write_csv(output / "path.csv", paths)
    write_csv(output / "observations.csv.gz", rows)
    write_csv(output / "budgets.csv", budgets)
    write_csv(output / "contrast.csv", [change])
    write_csv(output / "stages.csv", flows)
    mixed = dict(commit=CONTROL, path=MIXED, sha256=sha(report.REPO / MIXED))
    source = dict(commit=revision, archives=sources, mixed=mixed)
    (output / "source.json").write_text(json.dumps(source, indent=2) + "\n")
    overview(output, revision, paths, budgets, change)
    return budgets, change


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--snapshot", type=Path, required=True)
    cli.add_argument("--revision", required=True)
    cli.add_argument("--output", type=Path, required=True)
    opts = cli.parse_args()
    print(build(opts.snapshot, opts.revision, opts.output))
