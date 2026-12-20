"""Publish the detailed Chinese result tables from verified, full-precision CSVs."""

from argparse import ArgumentParser
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from . import reading as r
from .schema import ARMS, BASE, HEAD, DIRECTIONS


def fmt(v, n=4):
    if v is None or v == "":
        return "—"
    x = float(v)
    if not np.isfinite(x):
        raise ValueError("Expected finite scalar.")
    rounded = f"{x:.{n}f}"
    return rounded.lstrip("-") if float(rounded) == 0 else rounded.replace("-", "−")


def interval(row, n=4, prefix=""):
    if int(row.get("n", 1)) == 0:
        return "—"
    point = fmt(row["mean" if not prefix else prefix], n)
    stem = prefix + "_" if prefix else ""
    return f"{point} [{fmt(row[stem + 'lo'], n)}, {fmt(row[stem + 'hi'], n)}]"


def table(cols, rows):
    def line(values):
        if len(values) != len(cols):
            raise ValueError("Wrong number of columns.")
        return "| " + " | ".join(map(str, values)) + " |"

    return "\n".join([line(cols), line(["---"] + ["---:"] * (len(cols) - 1)), *(line(a) for a in rows)])


def flips(rows):
    """Pool exact-match questions only. The denominator depends on the pre-edit answer."""
    wrong = correct = right = failed = 0
    for row in rows:
        if row["metric"] != "accuracy":
            continue
        size = int(row["n"])
        initial = size * float(row["original_pp"]) / 100.0
        r.require_equal(initial, round(initial))
        start = round(initial)
        down, up = int(row["wrong"]), int(row["right"])
        if not 0 <= down <= start or not 0 <= up <= size - start:
            raise ValueError("Impossible number of flips.")
        correct += start
        wrong += down
        failed += size - start
        right += up
    return (f"{wrong}/{correct}" if correct else "—", f"{right}/{failed}" if failed else "—")


def links(p, *names):
    return " · ".join(f"[{k}]({p.name}/{name}.csv)" for k, name in names)


def intro(title):
    return [
        f"# {title}",
        "[总览](overview.md) · [指标定义和复算](../README.md) · [逐切换](switches.md) · [数值敏感性](precision.md) · [核验](checks.md)",
    ]


def details(panels):
    page = intro("屏蔽同一新增分支的不同输入方向")
    page.extend(
        [
            "每个投影都屏蔽 8 个方向，并恢复原位移的 Frobenius 范数。旧题 KL 采用旧检查点到编辑后模型的全词表前向 KL。新题增益 G 等于旧检查点的参考 NLL 减编辑后 NLL。两者均以 nat 计，先在题内平均，再按题和切换依次等权平均。",
            "旋转列对四次实际旋转取均值。配对差为屏蔽给定方向减去屏蔽匹配旋转方向的结果。方括号给出固定训练、标定、切换及旋转后，按任务内题目做 2,000 次配对重采样的 95% 区间。区间未校正多重比较。逐项剔除范围按切换计算。",
            "![屏蔽不同方向后的旧任务 KL 及其匹配旋转](figures/directions.png)",
            "比较同一新题增益时，每次切换分别取原更新正增益的 50% 和 80%。在五个更新幅度中沿首次向上达到目标的线段插值。下表按每一对的共同支持计算，覆盖列给出纳入的切换数，区间固定支持集和插值点。下图额外限制为全部 17 条曲线同时达到目标的切换。图中左右两处计数依次对应 50% 和 80% 的选取。",
            "![所有方向共同达到的新题增益下，旧题 KL 除以对应旋转对照的 KL](figures/matched.png)",
        ]
    )
    comparisons = [
        ("joint", "activation"),
        ("joint", "own"),
        ("joint", "prediction"),
        ("joint", "tied"),
        ("joint", "multi-local"),
        ("tied", "diag"),
        ("tied", "local"),
        ("diag", "local"),
        ("activation", "own"),
    ]
    for p in panels:
        raw = p.macro("raw")
        page.extend(
            [
                f"## {p.title}",
                f"原更新的旧题 KL 为 {fmt(raw['L'])}，新题增益为 {fmt(raw['G'])}。共 {p.n} 个相邻切换。",
                links(
                    p,
                    ("各条件均值", "macro"),
                    ("逐次结果", "effects"),
                    ("配对区间与逐一剔除", "contrasts"),
                    ("旋转离散度", "rotation"),
                ),
            ]
        )
        data = []
        for label in DIRECTIONS:
            actual = p.macro(label)
            control = p.macro(label + ".r")
            loss = p.comparison(label, label + ".r", "L")
            gain = p.comparison(label, label + ".r", "G")
            data.append(
                [
                    r.CUTS[label],
                    fmt(actual["L"]),
                    fmt(control["L"]),
                    interval(loss),
                    f"{loss['negative']}/{p.n}",
                    fmt(actual["G"]),
                    fmt(control["G"]),
                    interval(gain),
                ]
            )
        page.append(
            table(["方向", "旧 KL", "旋转 KL", "ΔKL [95%]", "KL 更低", "新 G", "旋转 G", "ΔG [95%]"], data)
        )
        page.append("### 直接比较两种方向")
        page.append(
            "相减顺序为左侧减右侧。得分为贪心生成变化的百分点。两组方向的屏蔽能量可能不同，逐方向匹配只适用于各自的旋转对照。"
        )
        data = []
        for x, y in comparisons:
            row = p.comparison(x, y, "L")
            data.append(
                [
                    r.CUTS[x] + " − " + r.CUTS[y],
                    interval(row, 5),
                    f"{fmt(row['min'], 5)} 至 {fmt(row['max'], 5)}",
                    interval(p.comparison(x, y, "G")),
                    interval(p.comparison(x, y, "old_score"), 2),
                    interval(p.comparison(x, y, "new_score"), 2),
                ]
            )
        page.append(
            table(["配对", "ΔKL [95%]", "剔除后 ΔKL", "ΔG [95%]", "旧分差 [95%]", "新分差 [95%]"], data)
        )
        page.append("### 达到相同新题增益时的旧题 KL 差")
        page.append(
            links(
                p,
                ("五点曲线", "curves"),
                ("各切换首次达到与非单调次数", "hits"),
                ("配对支持", "matched"),
                ("统一支持", "matched_common"),
            )
        )
        data = []
        for x, y in [*((d, d + ".r") for d in DIRECTIONS), *comparisons]:
            out = [r.CUTS[x] + " − " + ("匹配旋转" if y.endswith(".r") else r.CUTS[y])]
            for goal in (0.5, 0.8):
                row = p.get("matched", goal=goal, left=x, right=y)
                out.extend([f"{row['n']}/{p.n}", interval(row, 5)])
            data.append(out)
        page.append(table(["配对", "50% 覆盖", "50% ΔKL [95%]", "80% 覆盖", "80% ΔKL [95%]"], data))
    return page


def generation(panels):
    page = intro("旧题保持与新题贪心生成")
    page.extend(
        [
            "每个检查点对的两侧使用同一模型。旧题下降和回升分别取每道题相对更新前分数变化的负部大小和正部，包含二值与连续评分。旧题得分等于锚点得分减下降加回升。新旧分差均以未编辑的真实下一检查点为参照，单位为百分点。方括号为固定轨迹和切换后的配对题目重采样 95% 区间。各任务在每一侧等权。",
            "对转错与错转对只在二值任务汇总旧题。分母分别是锚点答对和答错的总题数。此处按题计数。连续任务为 MeetingBank、Py150、20Minuten，分别使用 ROUGE-L、编辑相似度、SARI。相邻切换独立编辑，不能拼成一条连续训练轨迹。",
            "![相对原更新的旧题和新题贪心生成分差](figures/generation.png)",
        ]
    )
    for p in panels:
        base = p.macro("zero")
        page.extend(
            [
                f"## {p.title}",
                f"更新前旧题均分为 {fmt(base['old_score'], 2)}，新题均分为 {fmt(base['new_score'], 2)}。",
                links(
                    p,
                    ("逐次得分与翻转", "generation"),
                    ("含旋转对照的均值", "macro"),
                    ("配对区间", "contrasts"),
                ),
            ]
        )
        rows = []
        for label in HEAD:
            cur = p.macro(label)
            change = [
                interval(p.comparison(label, "raw", metric), 2) if label != "raw" else "0.00"
                for metric in ("old_score", "new_score")
            ]
            wrong, right = flips(p.rows("generation", role="old", label=label))
            rows.append(
                [
                    r.CUTS[label],
                    fmt(cur["old_score"], 2),
                    fmt(cur["loss"], 2),
                    fmt(cur["recovery"], 2),
                    wrong,
                    right,
                    change[0],
                    fmt(cur["new_score"], 2),
                    change[1],
                ]
            )
        page.append(
            table(
                ["条件", "旧分", "下降", "回升", "对转错", "错转对", "旧分差 [95%]", "新分", "新分差 [95%]"],
                rows,
            )
        )
        data = []
        for d in DIRECTIONS:
            data.append(
                [
                    r.CUTS[d],
                    *[
                        interval(p.comparison(d, d + ".r", metric), 2)
                        for metric in ("old_score", "loss", "recovery", "new_score")
                    ],
                ]
            )
        page.extend(
            [
                "### 与各自匹配旋转对照的差",
                "每列均为指定方向减去四个旋转得分的均值。下降量差为负表示旧题丢分较少，回升量差为负表示旧题新增得分也较少。",
                table(["方向", "旧分差 [95%]", "下降量差 [95%]", "回升量差 [95%]", "新分差 [95%]"], data),
            ]
        )
        page.extend(
            [
                "### 新题似然变化与生成变化",
                "以下是观察到 Ouro 的均值与生成分数变化方向不同时增加的探索性汇总。对多读出联合方向相对于未编辑模型的变化，ΔG 为未编辑模型的 NLL 减编辑后 NLL。正值表示参考答案更可能。首词元列只看答案开头。失分题与得分题在连续任务上也按题计，不能据此相减复原连续分数。CRG 的格式失分列只计原来答对且编辑后格式无效的题。",
                links(p, ("所有方向逐任务结果", "new_task")),
            ]
        )
        rows = sorted(p.rows("new_task", label="joint"), key=lambda z: int(z["i"]))
        data = []
        for z in rows:
            data.append(
                [
                    z["new"],
                    fmt(z["G_raw"]),
                    fmt(z["G_delta"]),
                    fmt(z["median_delta"]),
                    fmt(z["first_delta"]),
                    f"{z['n_improved']}/{z['n']}",
                    fmt(z["delta_pp"], 2),
                    z["down"],
                    z["up"],
                    z["format_loss"] or "—",
                ]
            )
        page.append(
            table(
                [
                    "新任务",
                    "原 G",
                    "ΔG",
                    "ΔG 中位数",
                    "首词元 ΔG",
                    "似然提高",
                    "生成分差",
                    "失分题",
                    "得分题",
                    "格式失分",
                ],
                data,
            )
        )
        positive = [z for z in rows if float(z["G_raw"]) > 0]
        if positive:
            page.append(
                f"在原更新 G 为正的 {len(positive)}/{p.n} 个切换上，ΔG 平均为 {fmt(np.mean(r.defined(positive, 'G_delta')))}，生成分差平均为 {fmt(np.mean(r.defined(positive, 'delta_pp')), 2)} 个百分点。全部切换对应 {fmt(np.mean(r.defined(rows, 'G_delta')))} 和 {fmt(np.mean(r.defined(rows, 'delta_pp')), 2)}。"
            )
        if p.audit["bench"] == "crg":
            page.append(
                f"按题汇总由对转错 {sum(int(z['down']) for z in rows)} 道，其中编辑后格式无效 {sum(int(z['format_loss']) for z in rows)} 道。由错转对 {sum(int(z['up']) for z in rows)} 道。"
            )
    return page


def switches(panels):
    page = intro("每次相邻切换的概率变化和生成分数")
    page[1] = page[1].replace(" · [逐切换](switches.md)", "")
    page.extend(
        [
            "每行固定同一个无 Fisher 旧检查点和下一次真实更新。KL 和 G 以 nat 计，旋转为多读出联合方向的四个条件旋转平均。旧题三列得分依次为更新前、原更新后和屏蔽联合 Fisher 方向后。新题两列为原更新后和屏蔽后。得分按百分制显示。",
            "[全部方向与匹配增益](directions.md) · [生成翻转](generation.md) · [跨轮交叉项](cross-calls.md) · [六种轨迹](methods.md)",
        ]
    )
    for p in panels:
        page.extend(
            [
                f"## {p.title}",
                links(
                    p,
                    ("全方向与各次旋转", "effects"),
                    ("各任务贪心分数", "generation"),
                    ("六条轨迹的原始响应", "call_effects"),
                ),
            ]
        )
        data = []
        for i in range(1, p.n + 1):
            anchor, raw, joint, ctrl = [
                p.get("effects", scheme="adjacent", label=lab, i=i)
                for lab in ("zero", "raw", "joint", "joint.r")
            ]
            data.append(
                [
                    f"{i}　{raw['old']} → {raw['new']}",
                    *[fmt(x["L"]) for x in (raw, joint, ctrl)],
                    fmt(raw["G"]),
                    fmt(joint["G"]),
                    *[fmt(x["old_score"], 2) for x in (anchor, raw, joint)],
                    *[fmt(x["new_score"], 2) for x in (raw, joint)],
                ]
            )
        page.append(
            table(
                [
                    "旧任务 → 新任务",
                    "原 KL",
                    "联合 KL",
                    "旋转 KL",
                    "原 G",
                    "联合 G",
                    "旧初",
                    "旧原",
                    "旧联合",
                    "新原",
                    "新联合",
                ],
                data,
            )
        )
        page.append("### 同一更新在局部与完整步长上的叠加")
        page.append(
            "ρ 为局部二次项的全轮与逐次平方和之比。全轮 KL 减去各单轮 KL 之和得到有限步长差，可能包含高阶效应。以下均取原更新。"
        )
        rows = []
        for i in range(1, p.n + 1):
            cols = [p.get("call_effects", i=i, label="raw", arm=arm) for arm in ARMS]
            rows.append(
                [
                    f"{i}　{p.order[i - 1]}",
                    *[fmt(x["rho"], 2) for x in cols],
                    fmt(cols[0]["excess"]),
                    fmt(cols[0]["excess_signs"]),
                ]
            )
        page.append(
            table(
                [
                    "旧任务",
                    *[f"{r.METHODS[a]} ρ" for a in ARMS],
                    "无 Fisher 减单轮和",
                    "无 Fisher 减符号均值",
                ],
                rows,
            )
        )
    return page


def cross(panels):
    page = intro("同一权重更新在各轮如何叠加")
    page.extend(
        [
            "在固定旧检查点上，把一次学习产生的全部 Q/V 位移只注入第 t 次调用，求末轮 logits 的方向导数。对末轮预测 Fisher 度量下的各次导数求 Gram 矩阵 K。S 为对角和，J 为全矩阵元素之和，X 为 J 减 S。微小全轮扰动的局部 KL 二阶项为 J 乘步长平方再除以 2。",
            "先对题和切换平均 K 再取 ρ = J/S。逐次中位数单独计算。ρ 大于 1 表示各次调用的局部效应相长。X 为正的切换数反映符号一致性。方括号是固定轨迹和任务后的配对题目重采样 95% 区间。",
            "![六条历史轨迹逐切换的跨轮作用比](figures/cross-calls.png)",
            "有限步长部分直接测量部署模型的旧题 KL。单轮和把每次仅在一轮生效的 KL 相加。符号均值枚举所有轮上的正负更新。全轮减单轮和与全轮减符号均值还包含非线性、精度误差及可能的专家切换。",
        ]
    )
    for p in panels:
        page.extend(
            [
                f"## {p.title}",
                links(
                    p,
                    ("均值与区间", "cross"),
                    ("逐次 K 和 KL", "call_effects"),
                    ("全部符号", "signs"),
                    ("原生方法差值", "arm_differences"),
                ),
            ]
        )
        data, finite, signs = [], [], []
        for arm in ARMS:
            x = p.get("cross", arm=arm, label="raw")
            data.append(
                [
                    r.METHODS[arm],
                    fmt(x["S"]),
                    interval(x, 4, "X"),
                    fmt(x["J"]),
                    fmt(x["rho"], 3),
                    fmt(x["median_rho"], 3),
                    f"{x['amplifying']}/{p.n}",
                    f"{fmt(x['X_delete_min'])} 至 {fmt(x['X_delete_max'])}",
                ]
            )
            signs.append(
                [
                    r.METHODS[arm],
                    fmt(0.5 * float(x["X"])),
                    fmt(x["opposite"]),
                    interval(x, 4, "symmetric_excess"),
                    interval(x, 4, "asymmetry"),
                    fmt(x["excess_signs"]),
                ]
            )
            finite.append(
                [
                    r.METHODS[arm],
                    fmt(x["L"]),
                    fmt(x["separate"]),
                    interval(x, 4, "excess"),
                    f"{x['excess_positive']}/{p.n}",
                    fmt(x["signed"]),
                    interval(x, 4, "excess_signs"),
                    f"{x['excess_signs_positive']}/{p.n}",
                ]
            )
        page.extend(
            [
                "### 原生轨迹的局部二次项",
                table(["方法", "S", "X [95%]", "J", "ρ", "ρ 中位数", "X 正", "剔除后 X"], data),
                f"### 完整步长与 {2**p.depth} 种符号组合",
                table(
                    [
                        "方法",
                        "全轮 KL",
                        "单轮和",
                        "减单轮和 [95%]",
                        "差为正",
                        "符号均值",
                        "减符号均值 [95%]",
                        "差为正",
                    ],
                    finite,
                ),
                "### 正反对称与方向差",
                "把完整步长正向与反向 KL 的平均减去全部符号均值，得到对称项。再加上正向减反向 KL 的一半，恰好等于正向减全部符号均值。局部二次近似下，对称项对应 X/2，方向差为零。完整步长的两项均按实测 KL 计算。",
                table(["方法", "局部 X/2", "反向 KL", "对称项 [95%]", "方向差 [95%]", "合计"], signs),
                "### 固定无 Fisher 轨迹，改写输入方向后重测",
            ]
        )
        data = []
        for label in HEAD:
            x = p.get("cross", arm=BASE, label=label)
            data.append(
                [
                    r.CUTS[label],
                    fmt(x["S"]),
                    interval(x, 4, "X"),
                    fmt(x["J"]),
                    fmt(x["rho"], 3),
                    f"{x['amplifying']}/{p.n}",
                    fmt(x["L"]),
                    fmt(x["separate"]),
                    interval(x, 4, "excess"),
                ]
            )
        page.append(
            table(["方向", "S", "X [95%]", "J", "ρ", "X 正", "全轮 KL", "单轮和", "减单轮和 [95%]"], data)
        )
    return page


def methods(panels):
    page = intro("六种原生轨迹的位移与共同锚点实验")
    page.extend(
        [
            "所有方法均为秩 8。无 Fisher 指每个任务新增一条共享分支并冻结旧分支。LoRA 持续更新原有的一组因子。各方法都用真实的前后检查点之差。此处 Multi-depth Fisher 使用训练时的多读出联合 Fisher 正则。方向屏蔽实验在无 Fisher 轨迹上离线进行。",
            "原生轨迹部分用各方法自己的旧检查点。原测试集的旧题即时分差为下一阶段对上一任务的分数减去刚学完时的分数。新题分差为下一任务训练之后减去训练之前的分数。末阶段旧题分差为最后训练阶段得分减去该任务学完当时的分数，汇总后为 BWT。分差以百分点计。KL 和新题 NLL 增益 G 使用此次开发题。",
            "令 U 为位移合并前的平方范数之和，S 为逐轮局部响应之和，J 为全轮响应，L 为完整步长下的旧题 KL。下图给出各方法相对于无 Fisher 的逐切换比值的几何平均。四项相乘等于 L 的比值。末项 2L/J 包含局部近似误差、路由切换和数值舍入。分解为代数恒等式，不能把因子独立视作因果效应。",
            "![按真实更新能量、单位能量响应、叠加和剩余项分解旧题 KL](figures/decomposition.png)",
            "共同坐标固定为无 Fisher 的旧检查点。旧 A 指这一轨迹刚学完旧任务时的输入因子。分别列出各方法位移在三种 8 维子空间内的能量比例，以及按二阶矩特征值加权的响应除以输入方向均匀随机时的期望。两者均先对投影求和，再计算比例，最后取切换中位数。",
            "共同锚点移植是补充诊断。原幅度将不同历史轨迹的位移注入相同的无 Fisher 旧检查点。总量对齐对每种方法统一缩小，逐投影对齐逐层分别缩小 Q 和 V。两次对齐后的总能量相同。没有重优化，方法所依赖的历史状态已发生变化。表内每格是平均旧题 KL / 新题 G。",
        ]
    )
    for p in panels:
        page.extend(
            [
                f"## {p.title}",
                links(
                    p,
                    ("逐切换测试分差", "adjacent_test"),
                    ("描述性秩相关", "ranks"),
                    ("逐次分解", "factors"),
                    ("几何平均比值", "factor_ratios"),
                ),
                "### 各自的原始检查点",
            ]
        )
        data = []
        for arm in ARMS:
            v = p.get("cross", arm=arm, label="raw")
            rows = p.rows("adjacent_test", arm=arm)
            data.append(
                [
                    r.METHODS[arm],
                    fmt(v["L"]),
                    fmt(v["old_nll_change"]),
                    fmt(v["G"]),
                    *[
                        fmt(np.mean(r.defined(rows, field)), 2)
                        for field in ("acquisition", "old_delta", "new_delta", "final_delta")
                    ],
                ]
            )
        page.append(
            table(
                ["方法", "旧 KL", "旧 NLL 变化", "新 G", "刚学完的旧分", "旧题即时分差", "新题分差", "BWT"],
                data,
            )
        )
        data = []
        for u, v in [
            ("U", "L"),
            ("S", "L"),
            ("J", "L"),
            ("rho", "L"),
            ("joint_exposure", "L"),
            ("activation_exposure", "L"),
            ("L", "old_delta"),
            ("old_nll_change", "old_delta"),
            ("G", "new_delta"),
        ]:
            rows = p.rows("ranks", left=u, right=v)
            vals = r.defined(rows, "rank_correlation")
            pair = {
                "U": "更新能量",
                "rho": "ρ",
                "L": "旧 KL",
                "joint_exposure": "联合方向加权响应",
                "activation_exposure": "激活方向加权响应",
                "old_delta": "测试旧分差",
                "old_nll_change": "旧 NLL 变化",
                "G": "新 G",
                "new_delta": "测试新分差",
            }
            data.append(
                [
                    pair.get(u, u) + " 与 " + pair.get(v, v),
                    len(vals),
                    fmt(np.median(vals), 3) if vals else "—",
                    sum(x > 0 for x in vals),
                    sum(x < 0 for x in vals),
                ]
            )
        page.extend(
            [
                "每次切换内对六个方法算 Spearman 秩相关，剔除有常数列的切换。仅描述这六个方法的排序关系。",
                table(["变量对", "有效切换", "中位相关", "正", "负"], data),
                "### 同一组输入方向上的投影",
                links(p, ("每层类别的统计", "exposures"), ("位移", "updates"), ("汇总", "exposure_summary")),
            ]
        )
        data = []
        for arm in ARMS:
            row = [r.METHODS[arm]]
            for label in ("own", "activation", "joint"):
                ratio = p.get("exposure_summary", arm=arm, label=label, metric="fraction")
                value = p.get("exposure_summary", arm=arm, label=label, metric="enrichment")
                row.extend([fmt(100 * float(ratio["median"]), 3) + "%", fmt(value["median"], 2)])
            data.append(row)
        page.append(
            table(["方法", "旧 A 占比", "相对均匀", "激活占比", "相对均匀", "联合占比", "相对均匀"], data)
        )
        page.extend(
            [
                "### 移植到同一个旧检查点",
                links(
                    p,
                    ("各次响应和缩放", "transfer_switches"),
                    ("移植均值", "transfer_macro"),
                    ("各方法间差与区间", "transfer_paired"),
                ),
            ]
        )
        data = []
        for arm in ARMS:
            row = [r.METHODS[arm]]
            for mode in ("natural", "global", "layer"):
                z = p.get("transfer_macro", arm=arm, mode=mode)
                row.append(fmt(z["L"]) + " / " + fmt(z["G"]))
            if arm != BASE:
                x = p.get("transfer_paired", mode="layer", left=arm, right=BASE, metric="L")
                row.append(interval(x))
            else:
                row.append("参照")
            data.append(row)
        page.append(
            table(
                [
                    "方法",
                    "原幅度 L / G",
                    "总量对齐 L / G",
                    "逐投影对齐 L / G",
                    "逐投影对齐相对无 Fisher 的 ΔL [95%]",
                ],
                data,
            )
        )
    return page


def checks(panels):
    page = intro("样本、输入子空间和数值复核")
    page.extend(
        [
            "## 归档范围",
            "下表首先统计主面板与位移移植。教师强制和移植的计数单位为一次检查点对及条件的组合。导数项为一次切换下的一个完整方向。vLLM 项为一次切换下的一个模型状态，每项生成新旧两侧全部开发题。生成题次含重复端点。移植题次独立计数。",
            table(
                ["设置", "标定", "教师强制", "导数", "vLLM", "生成题次", "移植", "移植题次"],
                [
                    [
                        f"[{p.title}]({p.name}/verification.json)",
                        *[p.audit["counts"][k] for k in ("directions", "forced", "tangent", "generation")],
                        f"{p.audit['completions']:,}",
                        f"[{p.transfer['checked']}]({p.name}/transfer_verification.json)",
                        f"{p.transferred:,}",
                    ]
                    for p in panels
                ],
            ),
            "随后补齐三档更新幅度的[实际生成得分](score-matching.md)。下表把前两次生成一起统计，含补充面板中重新计算的两个端点。Ouro 随后的[同一引擎复测](same-process.md)和[移植后的生成核查](transfer-scores.md)另计。另有[完整步长的 CPU 数值复核](precision.md)，同一批题的多个输出按题次计数。",
            table(
                [
                    "设置",
                    "补充条件",
                    "补充题次",
                    "前两次合计条件",
                    "前两次合计题次",
                    "两次执行间端点分数不同题次",
                ],
                [
                    [
                        f"[{p.title}]({p.name}/score_verification.json)",
                        p.score["conditions"],
                        f"{p.score['completions']:,}",
                        p.audit["counts"]["generation"] + p.score["conditions"],
                        f"{p.score['completions'] + p.audit['completions']:,}",
                        sum(x["changed"] for x in p.score["repeats"]),
                    ]
                    for p in panels
                ],
            ),
            "## 输入子空间",
            "每对方向的重合度为正交基矩阵乘积的 Frobenius 范数平方除以 8，即 8 个主角余弦平方的平均。先对 Q 和 V 的每个投影等权，再按切换平均。均匀方向的期望重合度为 8 除以输入维数。完整与逐次平方和的迹之比使用全部特征值。这个迹比度量随机输出探针，而逐次更新的 ρ 使用真实权重位移及开发题。",
            "![输入方向两两重合度](figures/subspaces.png)",
        ]
    )
    data = []
    for p in panels:
        row = [p.title]
        for a, b in [
            ("own", "joint"),
            ("activation", "joint"),
            ("diag", "tied"),
            ("tied", "joint"),
            ("joint", "prediction"),
        ]:
            rows = p.rows("angles", subset="all", left=a, right=b)
            row.append(fmt(100 * np.mean(r.defined(rows, "overlap")), 2) + "%")
        row.extend(
            [
                fmt(100 * float(rows[0]["random"]), 2) + "%",
                fmt(np.mean(r.defined(p.data["calibration"], "isotropic_ratio")), 3),
            ]
        )
        data.append(row)
    page.append(
        table(
            [
                "设置",
                "旧 A / 联合",
                "激活 / 联合",
                "逐次 / 完整",
                "完整 / 联合",
                "联合 / 平均预测",
                "均匀期望",
                "完整 / 逐次迹比",
            ],
            data,
        )
    )
    page.extend(
        [
            "## 按特征值加权的子空间重合度",
            "观察到末轮逐次平方和与末轮完整的方向接近后，另按特征值给方向加权。用行方向的前八个特征向量及其特征值构成截断矩阵，计算其迹有多少落在列方向的子空间内。一个切换内先对各投影求和再取比，最后对切换等权。图中同名行列的交点均为 100%。旧 A 只提供列方向。激活行使用未中心化的输入二阶矩，其余行使用各自的 Fisher 估计量。",
            "![以行方向前八维的特征值为权重，计算落在列方向内的比例](figures/weighted-subspaces.png)",
            "下表第一列百分数为联合 Fisher 的前八维占该矩阵总迹的比例。其余列的分母都是对应行方向的前八维特征值之和。最后一列固定末轮完整 Fisher，用末轮逐次平方和提供列方向。每个百分比都先在切换内计算。不含第九维及以后的交叠贡献。",
        ]
    )
    from . import alignment

    data = []
    for p in panels:
        _, a = alignment.proof(p)
        values = [np.mean(r.defined(p.data["calibration"], "joint"))]
        values.extend(
            a[alignment.SOURCES.index("joint"), DIRECTIONS.index(y)]
            for y in ("own", "activation", "local", "multi-local", "tied", "prediction")
        )
        values.append(a[alignment.SOURCES.index("tied"), DIRECTIONS.index("diag")])
        data.append(
            [f"[{p.title}](alignment/{p.name}/switches.csv)"] + [fmt(100 * x, 2) + "%" for x in values]
        )
    page.extend(
        [
            table(
                [
                    "设置",
                    "联合前八维 / 总迹",
                    "联合 → 旧 A",
                    "联合 → 激活",
                    "联合 → 末轮局部",
                    "联合 → 多读出局部",
                    "联合 → 末轮完整",
                    "联合 → 平均预测",
                    "末轮完整 → 逐次平方和",
                ],
                data,
            ),
            "这里的方向来自无 Fisher 轨迹的同一检查点。各估计器复用了同一批旧任务标定样本。末轮的三种估计器还复用了得分梯度与输出探针。比例刻画经验矩阵的方向重合，不能换算为保留的任务得分。训练时的摘要按秩 24 在线压缩。 [计算方式](../README.md#按特征值加权的方向重合度)",
            "## 局部导数与直接差分",
            "FP32 复核在每个底座的 CRG 首切换各取两道不同答案长度的开发题，验证全部符号组合及全部轮共同注入。差分误差分别取所列步长中的最小相对误差。Inkling 在这个局部差分复核中固定旧检查点选中的专家索引。主面板的完整前向和贪心生成按实际权重路由。BF16 加和误差为全轮导数与逐轮导数之和的差在 Fisher 度量下的半范数，除以逐轮导数之和的半范数。逐次记录，这里取最大值。",
        ]
    )
    data = []
    for p in panels:
        fp = p.audit["fp32"]
        data.append(
            [
                p.title,
                fp["direct_signs"]["count"],
                f"{fp['direct_signs']['worst_error']:.2e}",
                f"{fp['additivity']:.2e}",
                f"{fp['best_relative_error']:.2e}",
                f"{fp['best_kl_error']:.2e}",
                fmt(max(r.defined(p.data["additivity"], "metric")) * 100, 2) + "%",
            ]
        )
    page.append(
        table(["设置", "符号数", "符号最大误差", "FP32 加和", "中心差分", "KL 曲率", "BF16 加和最大值"], data)
    )
    page.extend(
        [
            "## 端点重复及跨切换复测",
            "同一切换重复生成旧检查点和真实终点，统计文本、停止原因与分数变化的题数。跨切换检查上一对的新题终点与下一对的旧题起点，此时任务、检查点和提示相同。NLL 跨切换使用六条原生轨迹。",
        ]
    )
    data = []
    for p in panels:
        row = [p.title]
        for field in ("audit_repeats", "generation_continuity"):
            checks = p.data[field]
            row.extend([sum(int(x[k]) for x in checks) for k in ("count", "text", "finish", "changed")])
        row.extend(
            [
                sum(int(x["changed"]) for x in p.data["continuity"]),
                f"{max(r.defined(p.data['continuity'], 'max')):.2e}",
            ]
        )
        data.append(row)
    page.append(
        table(
            [
                "设置",
                "重复题数",
                "文本变",
                "停止变",
                "分数变",
                "跨切换题数",
                "文本变",
                "停止变",
                "分数变",
                "NLL 变",
                "最大 NLL 差",
            ],
            data,
        )
    )
    page.extend(
        [
            "## 合并前后与累计更新",
            "匹配误差为合并到权重前检查保留和删除部分左 Gram 的最大相对误差。合并后以 BF16 权重相对旧端点和真实新端点的平方距离为基准，计算旋转对照相对指定方向的最大绝对相对差。独立复核在旧 BF16 检查点上以 FP32 因子计算激活端加法。",
        ]
    )
    data = []
    for p in panels:
        rs = p.data["rounding"]
        data.append(
            [
                p.title,
                len(rs),
                f"{max(r.defined(rs, 'gram')):.2e}",
                f"{max(r.defined(rs, 'fp32')):.2e}",
                *[
                    fmt(100 * max(abs(v) for v in r.defined(rs, key)), 4) + "%"
                    for key in ("retained_error", "change_error")
                ],
                f"{max(r.defined(p.data['transfer_switches'], 'fp32')):.2e}",
            ]
        )
    page.append(
        table(
            ["设置", "配对数", "左 Gram", "FP32 能量", "相对旧端点", "相对真实新端点", "移植 FP32 能量"], data
        )
    )
    page.append(
        "下表为每个方向与各自四个旋转平均的旧题 KL 差。负值表示指定方向的 KL 更小。共享旋转只在同层 Q 和 V 共用输入的 Ouro 上运行。累计位移指学完任务 i 之后到末阶段的总更新。最后一次相邻切换与累计更新相同，复用一次。"
    )
    for p in panels:
        page.extend(
            [
                f"### {p.title}",
                links(
                    p,
                    ("配对误差", "rounding"),
                    ("重复生成", "audit_repeats"),
                    ("跨切换生成", "generation_continuity"),
                    ("NLL", "continuity"),
                    ("加和", "additivity"),
                    ("各对方向", "angles"),
                    ("特征值", "modes"),
                    ("各方向覆盖的迹比例", "calibration"),
                ),
            ]
        )
        data = []
        for d in DIRECTIONS:
            row = [r.CUTS[d]]
            for scheme, control in [
                ("adjacent", "r"),
                ("unfolded", "r"),
                ("coupled", "c"),
                ("terminal", "r"),
            ]:
                if control == "c" and p.depth == 3:
                    row.append("—")
                else:
                    row.append(interval(p.comparison(d, d + "." + control, "L", scheme)))
            sd = p.get("rotation", scheme="adjacent", label=d, metric="L")
            row.append(fmt(sd["sd"], 5))
            data.append(row)
        page.append(
            table(
                ["方向", "合并 [95%]", "加法 [95%]", "共享旋转 [95%]", "累计 [95%]", "相邻旋转 KL 标准差"],
                data,
            )
        )
    return page


def score_matching(panels):
    page = intro("达到相同新题生成增益时的旧题表现")
    page.extend(
        [
            "这是在观察到新任务参考似然和贪心得分不同向后增加的探索性诊断。沿用同一批冻结权重，补齐 25%、50%、75% 幅度上的 vLLM 贪心生成，保留全部 8 个方向和每个方向的 4 个旋转。原更新是无 Fisher 轨迹的新增分支。此页保留首次生成的端点。[Ouro 同一引擎内复测](same-process.md)另列两次生成之间的分差与重新拟合后的结果。",
            "下图每个点是所有切换在同一更新幅度下相对于各自旧检查点的平均得分变化。线段按幅度连接，曲线可以折返。下面的匹配先在每个切换内部进行。",
            "![五档更新幅度下的新旧任务平均生成变化](figures/score-curves.png)",
            "目标为原更新新题得分增益的 50% 或 80%，原增益须为正。取第一次向上达到目标的相邻两档，按与题目无关的固定概率选择一档模型。新旧题沿用相同概率，表中为实测模型得分和 KL 的加权期望。未达到的目标保持缺失。覆盖按切换计，匹配差为左侧减右侧，得分以百分点计，KL 以 nat 计。方括号为固定所选切换和权重后的配对题目重采样 95% 区间。",
            "四折核查在其余三折拟合目标、支持和权重，留出一折测试。留出折的平均新分差可以为正或负，两臂的匹配偏差为各留出折平均新分差的绝对值按该折新题数加权，再按切换等权。只要拟合有解，就保留留出折，即使留出折的原更新没有正增益。此次核查限于同一开发集。",
        ]
    )
    page.extend(
        [
            "## 旧题的丢分、得分与净变化",
            "以更新前的旧检查点为参照，分别计算每道题丢掉和新增的分数，按拟合概率对两档模型加权，再在切换内按题等权，最后各切换等权。旧题净变化等于新增分数减去丢分。下面仅比较联合方向和原更新。每行用两者都能匹配的切换，成对数值从原更新指向联合方向。末列为旧题净变化之差。",
            "![达到相同新题增益时，旧题的丢分、得分和净变化](figures/matched-scores.png)",
        ]
    )
    balance = []
    for p in panels:
        for goal in (0.5, 0.8):
            b = r.score_balance(p.data["score_matched"], goal)
            prefix = [p.title, f"{goal:.0%}"]
            if b is None:
                balance.append([*prefix, f"0/{p.n}", *(["—"] * 5)])
                continue

            def change(key, digits=2):
                return " → ".join(fmt(x, digits) for x in b[key])

            point, lo, hi = b["effect"]
            balance.append(
                [
                    *prefix,
                    f"{b['n']}/{p.n}",
                    fmt(b["target"], 2),
                    change("kl", 5),
                    change("loss"),
                    change("recovery"),
                    f"{fmt(point, 2)} [{fmt(lo, 2)}, {fmt(hi, 2)}]",
                ]
            )
    page.append(
        table(
            ["设置", "目标", "覆盖", "新题增益", "旧 KL", "旧题丢分", "旧题新增", "旧题净分差 [95%]"], balance
        )
    )
    compare = [
        ("activation", "raw"),
        ("joint", "raw"),
        ("joint", "joint.r"),
        ("joint", "activation"),
        ("joint", "prediction"),
        ("joint", "tied"),
        ("tied", "diag"),
        ("tied", "local"),
    ]

    def caption(x, y):
        return r.CUTS[x] + " − " + ("匹配旋转" if y.endswith(".r") else r.CUTS[y])

    for p in panels:
        rep = p.score["repeats"]
        page.extend(
            [
                f"## {p.title}",
                links(
                    p,
                    ("五档生成", "score_points"),
                    ("各折权重与支持", "score_hits"),
                    ("差值与区间", "score_matched"),
                    ("分折评测", "score_heldout"),
                    ("留出结果汇总", "score_crossfit"),
                ),
                f"额外重计分 {p.score['completions']:,} 条。另一次运行与原面板在 {sum(x['count'] for x in rep):,} 条端点生成中有 {sum(x['text'] for x in rep)} 条文本差异，{sum(x['changed'] for x in rep)} 条分数差异。[核验摘要]({p.name}/score_verification.json)",
            ]
        )
        for goal in (0.5, 0.8):
            page.append(f"### 匹配原更新 {goal:.0%} 的新题增益")
            data = []
            for x, y in compare:

                def pair(metric, mode="pair"):
                    return p.get("score_matched", left=x, right=y, goal=goal, metric=metric, support=mode)

                old = pair("old")
                common = pair("old", "common")
                data.append(
                    [
                        caption(x, y),
                        f"{old['n']}/{p.n}",
                        interval(old, 2),
                        interval(pair("L")),
                        interval(pair("loss"), 2),
                        f"{common['n']}/{p.n}",
                        fmt(common.get("mean"), 2),
                    ]
                )
            page.append(
                table(
                    [
                        "配对",
                        "覆盖",
                        "旧分差 [95%]",
                        "旧 KL 差 [95%]",
                        "旧丢分量差 [95%]",
                        "17 条曲线覆盖",
                        "统一支持旧分差",
                    ],
                    data,
                )
            )
            page.append(
                "留出折的旧分差、新分差和匹配偏差按所有有效折汇总。最右列只保留每一折都能在其余三折完成匹配的切换。"
            )
            data = []
            for x, y in compare:
                cv = p.get("score_crossfit", left=x, right=y, goal=goal)
                data.append(
                    [
                        caption(x, y),
                        f"{cv['n']}/{p.n}",
                        f"{cv['folds']}/{4 * p.n}",
                        fmt(cv.get("old"), 2),
                        fmt(cv.get("new"), 2),
                        fmt(cv.get("gap_between"), 2),
                        f"{cv['complete']}/{p.n}",
                        fmt(cv.get("complete_old"), 2),
                    ]
                )
            page.append(
                table(
                    [
                        "配对",
                        "有解切换",
                        "有解折",
                        "留出旧分差",
                        "留出新分差",
                        "匹配偏差",
                        "四折齐全",
                        "齐全旧分差",
                    ],
                    data,
                )
            )
        page.append("### 相同切换上两种匹配方式的差异")
        page.append(
            "只保留两臂对两种目标都有解的切换。匹配 NLL 时的新题分差由五档模型的实测贪心分数加权得到。"
        )
        data = []
        for x, y in compare:
            for goal in (0.5, 0.8):

                def item(metric, support):
                    return p.get("score_matched", left=x, right=y, goal=goal, support=support, metric=metric)

                paired = item("old", "both")
                data.append(
                    [
                        caption(x, y),
                        f"{goal:.0%}",
                        f"{paired['n']}/{p.n}",
                        fmt(item("new", "same_nll").get("mean"), 2),
                        fmt(item("old", "same_nll").get("mean"), 2),
                        fmt(paired.get("mean"), 2),
                        fmt(item("L", "same_nll").get("mean")),
                        fmt(item("L", "both").get("mean")),
                    ]
                )
        page.append(
            table(
                [
                    "配对",
                    "目标",
                    "覆盖",
                    "按 NLL 匹配后的新分差",
                    "按 NLL 匹配后的旧分差",
                    "按得分匹配后的旧分差",
                    "按 NLL 匹配后的旧 KL 差",
                    "按得分匹配后的旧 KL 差",
                ],
                data,
            )
        )
    return page


PAGES = {
    "score-matching": score_matching,
    "directions": details,
    "generation": generation,
    "cross-calls": cross,
    "methods": methods,
    "switches": switches,
    "checks": checks,
}


def write(panels, root):
    for name, build in PAGES.items():
        text = "\n\n".join(build(panels))
        (root / (name + ".md")).write_text(text + "\n", encoding="utf8")


def write_supplement(name, panels, root):
    """Keep the original analysis programs identical to their recorded digests."""
    from . import history, ordering

    source = {"history": history, "ordering": ordering}[name]
    with TemporaryDirectory() as tmp:
        source.present(panels, Path(tmp))
        page = Path(tmp) / f"{name}.md"
        text = page.read_text(encoding="utf8").replace("LoopLoRA", r.METHODS["ours-rank8"])
    (root / page.name).write_text(text, encoding="utf8")


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=r.OUT)
    parser.add_argument("--supplement", choices=("ordering", "history"))
    options = parser.parse_args()
    panels = r.load(options.root)
    if options.supplement:
        write_supplement(options.supplement, panels, options.root)
    else:
        write(panels, options.root)
