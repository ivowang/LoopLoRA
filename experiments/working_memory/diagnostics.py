"""Read-only checks of the controller and the cumulative budget on the training prompts."""
import math
from pathlib import Path
from statistics import mean

import torch

from looplora import run
from looplora.memory.controller import History
from . import features
from .protocol import ARMS, BENCHES, LABEL, MODELS, RADIUS, device_load, read, recipe
from .report import NAMES, OUTPUT, csv_file, table, validate_cached


def coefficients(matrix, keys):
    """Characterize coefficient sizes. These are not the magnitudes of realized hidden-state changes."""
    b, a, logits = (keys.double() @ matrix.double().T).chunk(3, dim=1)
    rho = logits.sigmoid()
    current = a * (1 - rho)
    numerator = sum((x - x.mean(0)).square().sum() for x in (b, a))
    power = b.square().sum() + a.square().sum()
    if not torch.isfinite(power) or power <= 0:
        raise ValueError("No measurable control output.")
    parts = {"b_rms": b, "a_rms": a, "logits_rms": logits, "rho_offset_rms": rho - .5,
             "current": current, "previous": current * rho}
    return {k: float(x.square().mean().sqrt()) for k, x in parts.items()} | {
        "within_task_share": float(numerator / power)}


def minimum_risk(history):
    """Independently solve the unconstrained least squares problem using the pseudoinverse."""
    optimum = history.S @ torch.linalg.pinv(history.C, hermitian=True, rtol=1e-13)
    risk = float(history.risk(optimum))
    if not math.isfinite(risk) or risk < -1e-11:
        raise ValueError("Invalid minimum historical risk.")
    return max(0., risk)


def energy_partition(matrix, keysets):
    """Evaluate all prompts at one controller with equal task weights, excluding the gate logits."""
    if not keysets:
        raise ValueError("A prompt panel is required.")
    weight = matrix.double()[:2 * (matrix.shape[0] // 3)]
    centers, powers, residuals = [], [], []
    for keys in keysets:
        outputs = keys.double() @ weight.T
        center = outputs.mean(0)
        centers.append(center)
        powers.append(float(outputs.square().mean()))
        residuals.append(float((outputs - center).square().mean()))
    centers = torch.stack(centers)
    average = centers.mean(0)
    total = mean(powers)
    common = float(average.square().mean())
    between = float((centers - average).square().mean())
    within = mean(residuals)
    if total <= 0 or not math.isclose(common + between + within, total, rel_tol=1e-10):
        raise ValueError("The three components do not reconstruct control energy.")
    return {"common": common / total, "between": between / total, "within": within / total}


def panel(model, bench, arm, record):
    cfg = recipe(model, bench, arm)
    info = features.receipt(cfg, bench)
    directory = Path(cfg.run_dir)
    rows, keysets, last_history = [], [], None
    for i, task in enumerate(record["order"], start=1):
        stage = record["stages"][str(i)]
        stats = stage["training"]
        path = directory / f"stage-{i}.pt"
        keyfile = features.folder(cfg) / f"{task}-train.pt"
        if (run.dataset_hash(path) != stage["weight_sha256"]
                or run.dataset_hash(keyfile) != info["files"][keyfile.name]["sha256"]):
            raise ValueError("Stale controller or training keys.")
        state = device_load(path)
        matrix = state["controller"].double()
        keys = device_load(keyfile)["keys"]
        keysets.append(keys)
        observed = coefficients(matrix, keys)
        for item, rms in zip(("b_rms", "a_rms", "logits_rms"), stats["control_rms"], strict=True):
            if not math.isclose(observed[item], rms, rel_tol=2e-5, abs_tol=1e-8):
                raise ValueError("Controller summary differs from training receipt.")
        if last_history is None:
            last_history = History.zeros(matrix)
        floor = minimum_risk(last_history)
        achieved = max(0., float(last_history.risk(matrix)))
        if (floor > achieved + 1e-11 or achieved > RADIUS**2 + 1e-12
                or abs(math.sqrt(achieved)-stats["end_history_rms"]) > 1e-7):
            raise ValueError("Projection or least-squares bound failed.")
        rows.append({"model": model, "benchmark": bench, "arm": arm, "stage": i, "task": task,
                     "projected": stats["projected"], "updates": stats["updates"],
                     "min_risk_fraction": floor/RADIUS**2, "actual_risk_fraction": achieved/RADIUS**2,
                     "cumulative_rms": math.sqrt(achieved), **observed})
        last_history = History(**state["history"])
        del state
    # Only the terminal controller is applied to the whole stream, after all updates are complete.
    rows[-1].update(energy_partition(matrix, keysets))
    return rows


def main():
    results, summary, partitions = [], [], []
    for m in MODELS:
        for b in BENCHES:
            for arm in ARMS:
                doc = read(OUTPUT / f"{m}-{b}/{arm}.json")
                validate_cached(m, b, arm, doc)
                items = panel(m, b, arm, doc)
                parts = ("common", "between", "within")
                fractions = [items[-1].pop(k) for k in parts]
                partitions.append({"model": m, "benchmark": b, "arm": arm, **dict(zip(parts, fractions))})
                results.extend(items)
                proportion = sum(i["projected"] for i in items[1:]) / sum(i["updates"] for i in items[1:])
                summary.append([f"{NAMES[m]} {b.upper()}", f"[{LABEL[arm]}]({m}-{b}/{arm}.md)",
                                f"{100*proportion:.1f}%", f"{100*items[-1]['min_risk_fraction']:.1f}%",
                                f"{100*mean(i['within_task_share'] for i in items):.1f}%",
                                *(f"{mean(i[k] for i in items):.4f}"
                                  for k in ("b_rms", "current", "previous", "rho_offset_rms"))])
    if len(results) != 108:
        raise ValueError("Missing controller diagnostics.")
    csv_file(OUTPUT / "controller.csv", results)
    csv_file(OUTPUT / "condition.csv", partitions)
    shares = [[f"{NAMES[r['model']]} {r['benchmark'].upper()}", LABEL[r["arm"]],
               *(f"{100 * r[k]:.3f}%" for k in ("common", "between", "within"))] for r in partitions]
    doc = "\n\n".join([
        "# 控制器与历史约束",
        "[主结果](overview.md) · [108 阶段明细](controller.csv) · [控制量和约束定义](../../../docs/studies/working-memory/method.md)",
        "以下只读取训练键、控制器和历史统计，不调用底座或使用测试分数。",
        "## 同一控制器对不同任务与提示的响应",
        "固定每条轨迹最终的控制器，对每个任务的全部训练提示计算 $v=[b;a]$。每项任务权重相同，"
        r"任务内均匀采样。令 $\mu_i=\mathbb E[v\mid i]$、$\mu=\mathbb E[v]$。"
        "下表依次为三个分量占总均方的比例。该分解不包含临时记忆状态或保留率。"
        " [未舍入占比](condition.csv)",
        r"$$\mathbb E\|v\|^2=\|\mu\|^2+\mathbb E_i\|\mu_i-\mu\|^2+\mathbb E_i\mathbb E[\|v-\mu_i\|^2\mid i].$$",
        table(["模型和基准", "方法", "公共分量", "任务间差异", "任务内差异"], shares, 2),
        "## 各阶段的系数与历史投影",
        "各阶段在刚学完的任务上计算控制量。"
        "除投影比例和末任务下界外，每列先按阶段计算，再对阶段等权平均。",
        table(["模型和基准", "方法", "投影步占比", "末任务下界", "任务内差异占比",
               "加性项", "当前轮系数", "前一轮系数", "保留率偏移"], summary, 2),
        "投影步占比以第二项任务开始的全部优化步为分母。末任务下界为开始最后一项任务时"
        r"$\min_M R_T(M)/\epsilon^2$。从历史二阶矩用伪逆求得 $M_*=SC^\dagger$，"
        "代回风险重算。该下界度量历史各阶段控制量无法同时复原所占的平方预算。",
        r"对同一任务的 $v=[b;a]$，任务内差异占比为 $\mathbb E\|v-\bar v\|^2/\mathbb E\|v\|^2$。"
        "期望按该任务训练样本平均。该比值刻画同一任务内控制量随提示变化的幅度。",
        r"最后四列依次为 $b$、$a(1-\rho)$、$a(1-\rho)\rho$、$\rho-0.5$ 在各通道、各样本上的均方根。"
        "前一轮系数取展开记忆递推时上一轮归一化状态的显式系数。系数大小本身不度量实际隐藏状态或任务分数的变化。"
    ])
    (OUTPUT / "controller.md").write_text(doc + "\n", encoding="utf8")


if __name__ == "__main__":
    main()
