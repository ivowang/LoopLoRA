"""Numerators, denominators and measured cost, rebuilt from aggregate tables."""

from .formatting import pick, pct, one, table
from .records import ARMS, DEV


def budget(row):
    warm = row["arm"] == "warm"
    rl = row["arm"].endswith("-rl")
    n, prompt_tokens, targets = (1152, 211789, 442585) if warm else (2304, 424738, 883929)
    g = 8 if rl else 1
    if (
        int(row["completed"]) * 12 != n
        or int(row["inputs"]) != prompt_tokens * g + int(row["tokens"]) - n * g
        or (not rl and int(row["tokens"]) != targets)
    ):
        raise ValueError("Training exposure or token accounting differs from frozen design")
    return n, n * g, prompt_tokens * g


def verify_groups(rows, training):
    totals = pick(rows, window="all", arm=training["arm"])
    if len(totals) != 3 or {r["domain"] for r in totals} != {"math", "code", "if"}:
        raise ValueError("Missing domain")
    for x in totals:
        if (
            int(x["prompts"]) != 768
            or int(x["replies"]) != 6144
            or int(x["variable_if_reject_cap"])
            != int(x["variable"]) - int(x["lost_variable"]) + int(x["became_variable"])
            or sum(int(x[k]) for k in ("variable", "all_one", "all_zero")) != 768
            or int(x["capped_pass"]) > min(int(x["truncated"]), int(x["correct"]))
        ):
            raise ValueError("Inconsistent reward groups")
    if sum(int(x["tokens"]) for x in totals) != int(training["tokens"]):
        raise ValueError("Inconsistent answer tokens")
    for metric, key, denominator in (
        ("mixed", "variable", 2304),
        ("all_right", "all_one", 2304),
        ("all_wrong", "all_zero", 2304),
        ("reward", "correct", 18432),
        ("truncation", "truncated", 18432),
        ("empty", "empty", 18432),
        ("malformed", "malformed", 18432),
    ):
        if abs(sum(int(x[key]) for x in totals) / denominator - float(training[metric])) > 1e-7:
            raise ValueError(f"Inconsistent {metric} in reward log")


def eval_summary(rows):
    result = {}
    for mode in sorted({x["mode"] for x in rows}):
        cells = pick(rows, mode=mode)
        result[mode] = dict(
            panels=len(cells),
            **{k: sum(int(r[k]) for r in cells) for k in ("n", "tokens", "prompt_tokens")},
            **{k: sum(float(r[k]) for r in cells) for k in ("generate_s", "judge_s")},
        )
    return result


def page(training, groups, scores, tracking, checks):
    names = {
        "warm": "共同热身",
        "seq-sft": "串行 SFT",
        "mixed-sft": "混合 SFT",
        "seq-rl": "串行 GRPO",
        "mixed-rl": "混合 GRPO",
    }
    domains = {"math": "数学", "code": "代码", "if": "指令"}
    if len(training) != 5 or len(tracking) != 5 or len(scores) != 275 or len(checks) != 275:
        raise ValueError("Expected five training runs and 275 verified panels")

    def seconds(row, key):
        return f"{float(row.get(key) or 0):,.1f}" if row.get(key) else "—"

    def display(x):
        return f"{int(x):,}"

    lines = [
        "# 训练预算、在线奖励和核验",
        "",
        "[方案](../ouro-pilot.md) · [原始数据筛选](data.md) · [计分协议](reproduction.md) · [步骤日志](tables/steps.csv) · [在线奖励](tables/rl-groups.csv) · [按题匹配](tables/rl-matched.csv)",
        "",
        "## 训练量",
        "",
        "共同热身只做一次。各正式组独立训练，每步 12 个问题。SFT 对每题使用一条示范，GRPO 对每题采样八次。展开后的提示 token 包含同题八份输入。每条回答最后一个 token 只作预测目标，不作输入。表中因果位置数是训练前向的输入位置数，不含参考前向、反向重算和 vLLM 生成。",
        "",
        "| 训练 | 更新 | 提示数 | 回答数 | 展开后的提示 token | 回答 token | 因果位置数 |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for a in ("warm", *ARMS):
        x = one(training, arm=a)
        prompts, replies, tokens = budget(x)
        lines.append(
            f"| {names[a]} | {x['completed']} | {prompts:,} | {replies:,} | {tokens:,} | {display(x['tokens'])} | {display(x['inputs'])} |"
        )
    lines.extend(
        [
            "",
            "## 训练时间",
            "",
            "每条轨迹只用一张 A800。单位为秒。采样、判题、单步与墙钟均使用主机计时，分项前向和反向使用 CUDA 事件。反向含梯度检查点引入的重算。单步合计还包含同步、批构建、记录采样结果等开销。墙钟从首次更新开始计至最后一步记录，含中断和恢复间隔，不含首次引擎加载和离线复判。",
            "",
            "| 训练 | 采样 | 判题 | 参考前向 | 训练前向 | 反向 | 优化器 | 单步合计 | 墙钟 |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for a in ("warm", *ARMS):
        x = one(training, arm=a)
        fields = (
            "generate_s",
            "judge_s",
            "reference_s",
            "forward_s",
            "backward_s",
            "optimizer_s",
            "active_s",
            "seconds",
        )
        lines.append(f"| {names[a]} | " + " | ".join(seconds(x, k) for k in fields) + " |")

    lines.extend(
        [
            "",
            "## GRPO 的题内奖励",
            "",
            "每行对应 768 道训练题，每题 8 条在线回答。全错、有对有错和全对按题计数。只有中间一类能产生非零组内优势。列出的奖励和截断敏感性按回答计，分母为 6,144。截断指因长度上限停止生成（`end=length`）。最后一列将截断回答改记为失败，只复算已保存的回答。",
            "",
            "| 调度 | 领域 | 全错 | 有对有错 | 全对 | 通过回答 | 通过率 % | 截断 | 截断仍通过 | 重算通过率 % |",
            "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for a, title in (("seq-rl", "串行"), ("mixed-rl", "混合")):
        verify_groups(groups, one(training, arm=a))
        for k in DEV[:3]:
            r = one(groups, arm=a, domain=k, window="all")
            v = pct(100 * int(r["correct"]) / 6144)
            adjusted = pct(100 * (int(r["correct"]) - int(r["capped_pass"])) / 6144)
            lines.append(
                f"| {title} | {domains[k]} | {r['all_zero']} | {r['variable']} | {r['all_one']} | {display(r['correct'])} | {v} | {display(r['truncated'])} | {r['capped_pass']} | {adjusted} |"
            )
    lines.extend(
        [
            "",
            "![按领域内的提示数量对齐的在线奖励和题内信号](figures/training-rewards.png)",
            "",
            "图中每柱为同领域顺序相同的 48 道题，曲线为该组回答的通过率。两种调度下 2,288 道题的出现步数不同。第 1、96、97 和 192 步各有 4 道题重合。训练题的在线奖励不能替代留出题的评测结果。",
            "",
            "## 在线策略的数值核对",
            "",
            "生成与训练使用相同的合并权重。下表各列均先在单步的回答 token 上取均值，然后按更新步等权平均。绝对差是 vLLM 与可微前向在生成 token 上的对数概率差的绝对值。越界率指概率比落在 [0.8, 1.2] 外的比例。KL 使用本实验的逐 token 估计量。",
            "",
            "| 训练 | 对数概率绝对差 | 越界率 % | KL | 采样负对数概率 |",
            "| --- | ---: | ---: | ---: | ---: |",
        ]
    )
    for a in ("seq-rl", "mixed-rl"):
        x = one(training, arm=a)
        lines.append(
            f"| {names[a]} | {float(x['behavior_mae']):.5f} | {100 * float(x['clipped']):.3f} | {float(x['kl']):.6f} | {float(x['sampled_entropy']):.4f} |"
        )
    lines.extend(
        [
            "",
            "## 评测和复判",
            "",
            "按面板相加，多个进程可并行。生成时间不含引擎加载，判分时间包含对应标签和测试用例的处理，不含第二次复判。每道选择题计一个生成 token。",
            "",
            "| 面板类型 | 面板数 | 回答数 | 提示 token | 生成 token | 生成秒数 | 判分秒数 |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    summary = eval_summary(scores)
    for mode, label, expected, n in (
        ("sample", "起点八次采样", 12, 9216),
        ("dev", "开发集", 208, 30420),
        ("external", "外部评测", 55, 83240),
    ):
        r = summary[mode]
        if (r["panels"], r["n"]) != (expected, n):
            raise ValueError("Wrong evaluation budget")
        lines.append(
            f"| {label} | {expected} | {n:,} | {display(r['prompt_tokens'])} | {display(r['tokens'])} | {seconds(r, 'generate_s')} | {seconds(r, 'judge_s')} |"
        )
    if any(int(x["changed_any"]) or int(x["changed_score"]) for x in checks):
        raise ValueError("Regrade differences")
    if sum(int(x["n"]) for x in checks) != 122876:
        raise ValueError("Partial regrade")
    scalars = sum(int(x["scalars"]) for x in tracking)
    lines.extend(
        [
            "",
            f"逐题复判覆盖 122,876 条评测回答。五次训练的 SwanLab 私有日志共 {scalars:,} 个标量。在线奖励的复判由训练核验单独完成。",
            "",
            "[训练时间明细](tables/training.csv) · [逐面板生成和核验](tables/evaluations.csv) · [复判记录](tables/regrade.csv) · [逐组回执](tables/swanlab.csv)",
        ]
    )
    return "\n".join(lines) + "\n"


def by_window(rows, total):
    arm = total["arm"]
    series = pick(rows, arm=arm)
    if [int(r["step"]) for r in series] != list(range(1, 193)):
        raise ValueError("Missing or reordered updates")
    out = []
    for j in range(3):
        block = series[j * 64 : (j + 1) * 64]
        seq = tuple(12 if k == j else 0 for k in range(3))
        expected = seq if arm.startswith("seq-") else (4, 4, 4)
        if any(tuple(int(r[k]) for k in DEV[:3]) != expected for r in block):
            raise ValueError("Batch allocation differs from schedule")
        prompts = tuple(sum(int(r[k]) for r in block) for k in DEV[:3])
        tokens, inputs = (sum(int(r[k]) for r in block) for k in ("tokens", "inputs"))
        out.append((64 * (j + 1), prompts, tokens, inputs, sum(float(r["step_s"]) for r in block)))
    for j, k in enumerate(("tokens", "inputs", "active_s"), start=2):
        if abs(sum(x[j] for x in out) - float(total[k])) > 1e-5:
            raise ValueError(f"Window totals do not match {k}")
    return out


def windows(steps, training):
    lines = [
        "## 各阶段的题量、token 和耗时",
        "",
        "每行仅统计本窗口的 64 次更新。前两列与开发集阶段表对齐。题量按数学、代码、指令排列，耗时为该窗口各步实际用时之和。两条轨迹的训练题集合在第 192 步才完全相同。",
        "",
        "| 训练 | 窗口结束步 | 数学 / 代码 / 指令 | 回答 token | 因果位置数 | 秒 |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for arm, name in zip(ARMS, ("串行 SFT", "混合 SFT", "串行 GRPO", "混合 GRPO"), strict=True):
        for end, counts, tokens, inputs, elapsed in by_window(steps, one(training, arm=arm)):
            q = " / ".join(str(n) for n in counts)
            lines.append(f"| {name} | {end} | {q} | {tokens:,} | {inputs:,} | {elapsed:,.1f} |")
    return "\n".join(lines) + "\n"


def repeated(rows):
    labels = {
        "start": "共同起点",
        "seq-sft": "串行 SFT",
        "mixed-sft": "混合 SFT",
        "seq-rl": "串行 GRPO",
        "mixed-rl": "混合 GRPO",
    }
    panels = {(r["point"], int(r["depth"]), r["mode"], r["suite"]) for r in rows}
    points = ["start", *[f"{a}-{i:03d}" for a in ARMS for i in (64, 128, 192)]]
    if len(rows) != 52 or panels != {(p, 4, "dev", k) for p in points for k in DEV}:
        raise ValueError("Missing or duplicate native repeat")
    counters = ("tokens_changed", "stops_changed", "statuses_changed", "scores_changed")
    for r in rows:
        n = int(r["n"])
        if (
            n != (297 if r["suite"] == DEV[-1] else 96)
            or int(r["scores_changed"]) != int(r["gained"]) + int(r["lost"])
            or int(r["scores_changed"]) > int(r["statuses_changed"])
            or any(not 0 <= int(r[k]) <= n for k in (*counters, "gained", "lost"))
        ):
            raise ValueError("Repeat counts inconsistent")
    tokens = sum(int(r["tokens"]) for r in rows)
    gen, judge = (sum(float(r[k]) for r in rows) for k in ("generate_s", "judge_s"))
    text = [
        "## 原生四轮的重复生成",
        "",
        f"在另一张 A800 和独立 vLLM 进程中重复 52 个开发面板，共 7,605 条回答、{tokens:,} 个生成 token。面板生成合计 {gen:,.1f} 秒，判分 {judge:,.1f} 秒，均在上表之外。每种差异单独统计受影响的回答条数，几列可能重合。判分状态包括通过、答案无效、执行失败等。通过与否只比较二值分数。",
        "",
        "| 轨迹 | 回答数 | token 序列不同 | 停止方式不同 | 判分状态不同 | 通过与否不同 |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for prefix, name in labels.items():
        cells = [r for r in rows if r["point"] == prefix or r["point"].startswith(prefix + "-")]
        text.append(
            f"| {name} | "
            + " | ".join(f"{sum(int(r[k]) for r in cells):,}" for k in ("n", *counters))
            + " |"
        )
    text.extend(
        [
            "",
            "初次计分、复判和重复生成采用同一判分规则。主指标来自首次生成与计分。复判和重复生成各有独立的核验目的。[重复生成明细](tables/native-redecode.csv) · [复判差异记录](observations.md#复判和运行记录)",
        ]
    )
    return "\n".join(text) + "\n"


def cost_page():
    summary = page(*(table(n) for n in ("training", "rl-groups", "evaluations", "swanlab", "regrade")))
    stages = windows(table("steps"), table("training"))
    return summary + "\n" + repeated(table("native-redecode")) + "\n" + stages
