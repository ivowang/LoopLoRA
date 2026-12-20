"""Cross-evaluate post-acquisition displacements against the same first-stage summaries."""

import argparse
from pathlib import Path
from statistics import mean

import torch

from .analysis import FOCUS, write_csv
from .protocol import ABLATIONS, BENCHMARKS, HERE, archive, checked, checkpoint

MEASURES = ("final-fisher", "fisher24", FOCUS)
NAMES = {"final-fisher": "Final Fisher（4）", "fisher24": "Fisher(2,4)", FOCUS: "Multi-depth Fisher（2,3,4）",
         "without-fisher": "无 Fisher"}


def energy(updates, summary):
    a = torch.cat([u["a"] for u in updates], dim=0).double()
    b = torch.cat([u["b"] for u in updates], dim=1).double()
    c = summary.double()
    # ||BA||² = tr((BᵀB)(AAᵀ)), retaining every pair of post-anchor updates.
    size = ((b.T @ b) * (a @ a.T)).sum()
    projection = (b @ (a @ c)).square().sum()
    iso = size * c.square().sum() / a.size(1)
    return {"U": size.item(), "H": projection.item(), "H_iso": iso.item()}


def load(record, k):
    path, expected = checkpoint(record, k)
    bank = torch.load(checked(path, expected), map_location="cpu", weights_only=True, mmap=True)
    if bank["done"] != k or len(bank["bank"]) != 48:
        raise ValueError("Unexpected Ouro stage.")
    return {key: value["all"] for key, value in bank["bank"].items()}


def validate(record, first, last, *, enabled, length):
    for k in range(1, length + 1):
        current = load(record, k)
        for name in first:
            branches = current[name]["branches"]
            history = current[name]["history"]
            if len(branches) != k or len(history) != (k if enabled else 0):
                raise ValueError("Incompatible historical state.")
            for j, branch in enumerate(branches):
                for f in ("a", "b"):
                    if (not torch.equal(branch[f], last[name]["branches"][j][f])
                            or (j == 0 and not torch.equal(branch[f], first[name]["branches"][0][f]))):
                        raise ValueError(f"{name} does not share its first-stage anchor or frozen history.")
            if enabled and not torch.equal(history[0], last[name]["history"][0]):
                raise ValueError("Changed first-task Fisher summary.")


def aggregate(pieces):
    sums = {key: sum(value[key] for value in pieces) for key in ("U", "H", "H_iso")}
    if min(sums.values()) <= 0 or min(x["H_iso"] for x in pieces) <= 0:
        raise ValueError("Degenerate direction diagnostic.")
    return dict(**sums, alignment=sums["H"] / sums["H_iso"],
                mean_alignment=mean(x["H"] / x["H_iso"] for x in pieces))


@torch.inference_mode()
def evaluate(bench):
    runs = {}
    for arm in (FOCUS, *ABLATIONS):
        data, record = archive("ouro", bench, arm)
        order = data["order"]
        k = len(order)
        runs[arm] = load(record, k)
        validate(record, runs[FOCUS], runs[arm], enabled=arm != "without-fisher", length=k)
    rows = []
    for stage in range(2, k + 1):
        for arm, last in runs.items():
            for ref in MEASURES:
                pieces = [energy(last[name]["branches"][1:stage], runs[ref][name]["history"][0])
                          for name in sorted(last)]
                rows.append({"bench": bench, "task": order[0], "stage": stage, "arm": arm, "reference": ref,
                             **aggregate(pieces)})
    return rows


def render(rows):
    lines = ["# 同一首阶段权重上的位移与 Fisher 方向", "",
             "[定义与旋转参照](../README.md#位移大小与方向的补充检查) · [全部阶段的数值](directions.csv)", "",
             "对每一列，四条轨迹都使用列标题所示的同一份首任务摘要。"
             "下表列出学完全部任务后的位移平方范数 $U$、未归一化的 $H$ 和除以旋转参照后的 $a$。"
             "四条轨迹的首阶段因子逐张量相同。按各阶段检查点核对过已冻结的历史分支和首任务摘要。", "",
             "| 基准与首任务 | 训练时的标定 | $U$ | $H_4$ | $H_{24}$ | $H_{234}$ | $a_4$ | $a_{24}$ | $a_{234}$ |",
             "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for bench in BENCHMARKS:
        final = max(r["stage"] for r in rows if r["bench"] == bench)
        for arm in ("without-fisher", *MEASURES):
            end = {r["reference"]: r for r in rows if (r["bench"], r["stage"], r["arm"]) == (bench, final, arm)}
            vals = [f"{mean(x['U'] for x in end.values()):.3f}"]
            vals += [f"{end[ref][metric]:.5g}" for metric in ("H", "alignment") for ref in MEASURES]
            lines.append(f"| {bench.upper()} {end[FOCUS]['task']} | {NAMES[arm]} | " + " | ".join(vals) + " |")
    lines.extend(["", "$H$ 基于相同首任务的不同标定结果。$H$ 的尺度随标定方式而变。"
                  "$a=1$ 对应随机旋转后的期望值，$a<1$ 表示位移在摘要方向上的投影小于该参照。"
                  "这项权重空间测量与全词表后验 KL 分开报告。", "",
                  "## 对各投影的比值等权平均", "",
                  "上表按各投影的旋转参照加权。下表先在每个投影内求比值，再对 48 个比值等权平均，"
                  "各轨迹使用相同的投影权重。", "",
                  "| 基准 | 训练时的标定 | Final Fisher（4） | Fisher(2,4) | Multi-depth Fisher（2,3,4） |",
                  "| --- | --- | ---: | ---: | ---: |"])
    for bench in BENCHMARKS:
        final = max(r["stage"] for r in rows if r["bench"] == bench)
        for arm in ("without-fisher", *MEASURES):
            end = {r["reference"]: r for r in rows if (r["bench"], r["stage"], r["arm"]) == (bench, final, arm)}
            vals = [f"{end[ref]['mean_alignment']:.5f}" for ref in MEASURES]
            lines.append(f"| {bench.upper()} | {NAMES[arm]} | " + " | ".join(vals) + " |")
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=HERE / "report")
    output = parser.parse_args().output
    output.mkdir(exist_ok=True, parents=True)
    measured = [r for b in BENCHMARKS for r in evaluate(b)]
    write_csv(output / "directions.csv", measured)
    (output / "directions.md").write_text(render(measured), encoding="utf8")
