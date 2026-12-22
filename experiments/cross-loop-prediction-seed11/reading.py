"""Regenerate the Chinese overview and switch tables from the audited CPU summaries."""

from pathlib import Path
import json

import numpy as np
import pandas as pd

REPORT = Path(__file__).resolve().parent / "report"
NAMES = {
    "ouro-trace": "Ouro TRACE",
    "ouro-crg": "Ouro CRG",
    "inkling-trace": "Inkling TRACE",
    "inkling-crg": "Inkling CRG",
}
RULE = {
    "paired": "真实配对",
    "state": "首轮只观察",
    "shuffle": "打乱配对",
    "diff": "固定差分",
    "current": "只读当前轮",
    "all": "全轮写入",
    "exact": "未压缩配对",
}
PRIMARY = tuple(RULE)[:6]
FOILS = PRIMARY[1:]
EPS = 1e-10


def val(x, n=2, scale=1, signed=False):
    if x is None or pd.isna(x):
        return "—"
    if not np.isfinite(x):
        raise ValueError("Unexpected non-finite value.")
    x = x * scale
    if abs(x) < 0.5 * 10 ** (-n):
        x = 0
    return ("+" if signed and x > 0 else "") + f"{x:.{n}f}".replace("-", "−")


def delta(x, scale=1, n=2):
    return val(x, n, scale, True)


def interval(r, scale=1, n=2):
    if not r["n"]:
        return "—"
    a, b, c = [delta(r[k], scale, n) for k in ("mean", "lo", "hi")]
    return f"{a} [{b}, {c}]"


def select(df, **keys):
    for k, v in keys.items():
        df = df[df[k] == v]
    return df


def single(df, **keys):
    x = select(df, **keys)
    if len(x) != 1:
        raise ValueError(f"Expected one row for {keys}, got {len(x)}.")
    return x.iloc[0]


def table(header, body):
    cols = header.split("|")
    rows = [cols, ["---"] + ["---:"] * (len(cols) - 1), *body]
    if any(len(row) != len(cols) for row in rows):
        raise ValueError("Incorrect width in table " + header)
    return "\n".join("| " + " | ".join(map(str, row)) + " |" for row in rows)


def pairs(df, foil):
    treated, control = [select(df, arm=a, complete=1).set_index("i") for a in ("paired", foil)]
    both = treated.join(control, lsuffix="_p", rsuffix="_c", how="inner").sort_index()
    both["delta"] = both.new_change_pp_p - both.new_change_pp_c
    both["kl_delta"] = both.old_kl_p - both.old_kl_c
    return both


def counts(arr):
    x = np.asarray(arr)
    if not len(x):
        return "—"
    if not np.isfinite(x).all():
        raise ValueError("Missing outcome among counted switches.")
    return f"{(x > EPS).sum()} / {(abs(x) <= EPS).sum()} / {(x < -EPS).sum()}"


def reversals(a, b):
    x, y = map(np.asarray, (a, b))
    return int((((x > EPS) & (y < -EPS)) | ((x < -EPS) & (y > EPS))).sum())


def load(root):
    names = "energy energy_summary switches arms grid contrasts paired anchors folds pair_costs secondary response_contrasts format".split()
    tables = {k: pd.read_csv(root / f"{k}.csv", dtype={"switches": str}) for k in names}
    audit = json.loads((root / "audit.json").read_text())
    return {g: {k: select(x, group=g) for k, x in tables.items()} | {"audit": audit[g]} for g in NAMES}


def comparison(t, metric="new_change_pp", foil="state", scope="pair", target=0.01):
    return single(t["contrasts"], metric=metric, foil=foil, scope=scope, target=target)


def link(g):
    return f"[{NAMES[g]}]({g}.md)"


def selection_counts(folds, audit):
    present = folds.alpha.notna()
    npos = int((folds.alpha > 0).sum())
    zero = int((folds.alpha == 0).sum())
    nmiss = int((~present).sum())
    band = int(((folds.calibrated - 0.01).abs() <= 0.00025).sum())
    if (
        not present.equals(folds.calibrated.notna())
        or zero != audit["endpoint_zero"]
        or len(folds) != audit["folds"]
        or npos + zero != audit["valid_folds"]
        or npos + zero + nmiss != len(folds)
    ):
        raise ValueError("Unexpected zero endpoint or calibration count.")
    return npos, zero, nmiss, band


def positive_row(g, contrasts):
    z = select(contrasts, regime="primary", condition="positive", foil="state")
    if any(z[col].nunique(dropna=False) != 1 for col in ("n", "total", "switches") if col in z):
        raise ValueError("A comparison must use the same eligible switches throughout.")
    score = single(z, metric="new_change_pp")
    kl = single(z, metric="old_kl")
    return [
        link(g),
        f"{score.n}/{score.total}",
        val(kl.treatment, 2, 1000),
        val(kl.control, 2, 1000),
        delta(score.treatment),
        delta(score.control),
        interval(score),
        delta(single(z, metric="new_nll_gain")["mean"], 1, 3),
        delta(single(z, metric="old_change_pp")["mean"]),
        delta(single(z, metric="new_half_change_pp")["mean"]),
    ]


def format_rows(data, arms=("zero", "all", "state", "current", "paired")):
    rows = []
    for _, panel in data.groupby(["group", "i", "new"]):
        base = single(panel, arm="zero")
        for rule in arms:
            r = single(panel, arm=rule)
            if not (
                0 <= r.same_text <= r.same_stripped <= r.questions == base.questions
                and r.same_stripped - r.same_text == r.boundary_changes
                and 0 <= r.leading_or_trailing <= r.questions
                and np.isclose(
                    r.score - base.score, r.same_stripped_gain_pp + r.other_gain_pp, atol=1e-10, rtol=0
                )
            ):
                raise ValueError("Inconsistent TRACE formatting statistics.")
            rows.append(
                [
                    NAMES[r.group],
                    "未干预" if rule == "zero" else RULE[rule],
                    r.questions,
                    r.leading_or_trailing,
                    r.boundary_changes,
                    r.same_stripped,
                    val(r.score),
                    val(r.stripped_score),
                    delta(r.same_stripped_gain_pp),
                    delta(r.other_gain_pp),
                ]
            )
    return rows


def cache_comparisons(df, regime="primary"):
    rows = []
    for condition, name in (
        ("original", "四折可达" if regime == "expanded" else "原规则"),
        ("positive", "仅正幅度"),
    ):
        panel = select(df, foil="current", condition=condition, regime=regime)
        for g in NAMES:
            block = select(panel, group=g)
            if block.empty:
                continue
            x = single(block, metric="new_change_pp")
            rows.append(
                [
                    NAMES[g],
                    name,
                    f"{x.n}/{x.total}",
                    delta(x.treatment),
                    delta(x.control),
                    interval(x),
                    delta(single(block, metric="new_half_change_pp")["mean"]),
                    delta(single(block, metric="new_nll_gain")["mean"], 1, 3),
                    delta(single(block, metric="old_change_pp")["mean"]),
                    delta(single(block, metric="old_kl")["mean"], 1e3),
                ]
            )
    return rows


CACHE_COLUMNS = "底座与基准|口径|切换|真实配对新题变化|只读当前轮新题变化|新题分差 [95%]|拆批新题分差|新 NLL 降幅差|旧净分差|旧 KL 差 ×10³"


def overall(groups):
    e, main, retention, checks, half, sensitivity, resources = [], [], [], [], [], [], []
    selection, positive, timing, changes = [], [], [], []
    for g, t in groups.items():
        energy = select(t["energy_summary"], region="answer")

        def eta(arm, metric):
            return single(energy, arm=arm, metric=metric)

        def value(arm, metric):
            return val(eta(arm, metric)["mean"], 2, 100)

        e.append(
            [
                link(g),
                value("paired", "old"),
                value("paired", "new"),
                interval(eta("paired", "gap"), 100),
                value("shuffle", "old"),
                value("shuffle", "new"),
                interval(eta("paired-shuffle", "gap"), 100),
            ]
        )
        a = comparison(t)
        cp = comparison(t, "old_kl")
        costs = single(t["pair_costs"], foil="state", scope="pair")
        main.append(
            [
                link(g),
                f"{a.n}/{a.total}",
                val(cp.treatment, 2, 1e3),
                val(cp.control, 2, 1e3),
                val(costs.absolute, 2, 1e3),
                interval(comparison(t, "new_nll_gain"), 1, 3),
                interval(a),
                f"{a.larger} / {a.ties} / {a.smaller}",
            ]
        )
        retention.append(
            [
                link(g),
                interval(comparison(t, "old_change_pp")),
                interval(comparison(t, "old_loss_pp")),
                delta(comparison(t, "old_gain_pp")["mean"]),
                delta(comparison(t, "recent_change_pp")["mean"]),
                delta(a.leave_min) + " 至 " + delta(a.leave_max) if a.n > 1 else "—",
            ]
        )
        for foil in FOILS:
            c = comparison(t, foil=foil)
            core = comparison(t, foil=foil, scope="core")
            checks.append(
                [
                    NAMES[g],
                    RULE[foil],
                    f"{c.n}/{c.total}",
                    interval(c),
                    delta(comparison(t, "new_nll_gain", foil)["mean"], 1, 3),
                    delta(comparison(t, "old_kl", foil)["mean"], 1e3),
                    delta(comparison(t, "old_change_pp", foil)["mean"]),
                    f"{core.n}/{c.total}",
                    delta(core["mean"]),
                ]
            )
        q = pairs(t["switches"], "state")
        smaller = q.new_half_change_pp_p - q.new_half_change_pp_c
        half.append(
            [
                link(g),
                a.n,
                delta(a["mean"]),
                interval(comparison(t, "new_half_change_pp")),
                val((smaller - q.delta).abs().max()),
                reversals(smaller, q.delta),
                delta(comparison(t, "new_stripped_change_pp")["mean"]) if g.endswith("trace") else "—",
            ]
        )
        for target in [0.005, 0.01, 0.02]:
            c = comparison(t, "new_nll_gain", target=target)
            k = comparison(t, "old_kl", target=target)
            sensitivity.append(
                [
                    NAMES[g],
                    f"{target:.3f}",
                    f"{c.n}/{c.total}",
                    val(k.treatment, 2, 1e3),
                    val(k.control, 2, 1e3),
                    interval(c, 1, 3),
                ]
            )
        r = t["audit"]
        npos, zero, miss, band = selection_counts(t["folds"], r)
        selection.append(
            [
                link(g),
                r["folds"],
                npos,
                zero,
                miss,
                band,
                val(r["median_calibration_error"], 2, 1e3),
                val(r["median_held_error"], 2, 1e3),
            ]
        )
        positive.append(positive_row(g, t["response_contrasts"]))
        timing.append(
            [
                link(g),
                *[
                    val(r[key + "_seconds"], 2, 1 / 3600)
                    for key in ("history", "probe", "curve", "generation", "half")
                ],
            ]
        )
        changes.append(
            [
                link(g),
                f"{a.n}/{a.total}",
                *[
                    func(val_)
                    for metric, func in [
                        ("new_change_pp", delta),
                        ("old_change_pp", delta),
                        ("new_nll_gain", lambda x: delta(x, 1, 3)),
                    ]
                    for val_ in [comparison(t, metric).treatment, comparison(t, metric).control]
                ],
            ]
        )
        resources.append(
            [
                link(g),
                f"{r['complete_curves']}/{r['curves']}",
                f"{r['valid_folds']}/{r['folds']}",
                r["nonmonotone_folds"],
                r["main_anchor"],
                r["main_interventions"],
                r["half_anchor"] + r["half_interventions"],
                r["length_stops"],
            ]
        )

    def total(key):
        return sum(t["audit"][key] for t in groups.values())

    cache = cache_comparisons(pd.concat([t["response_contrasts"] for t in groups.values()]))
    all_format = pd.concat([t["format"] for t in groups.values()])
    if len(all_format) != 98 or set(all_format.group) != {"ouro-trace", "inkling-trace"}:
        raise ValueError("Missing TRACE responses.")
    format_rows(all_format, ("zero", *PRIMARY))
    form = format_rows(select(all_format, new="FOMC"))
    docs = [
        "# 跨轮预测能否分开新旧任务",
        "[18 页图册](figures/mechanism.pdf) · [六页补充图](resolution/supplement.pdf) · [机制与对照](../../../docs/studies/cross-loop-prediction/README.md) · [复现和预检](../README.md) · [指标定义](../../../docs/studies/cross-loop-prediction/protocol.md)",
        "逐次切换详表　" + " · ".join(link(g) for g in groups),
        f"种子 11，在 32 个无 Fisher 旧检查点上独立施加干预。全程没有优化器更新。固定开发面板包含 18,340 个旧题题次和 3,922 个新题题次。"
        f"各条件合计得到 {total('main_anchor') + total('main_interventions'):,} 条主生成和 {total('half_anchor') + total('half_interventions'):,} 条新题分批复测生成。同一题会随切换和条件重复出现。",
        "![残差、生成与旧题变化](figures/01-overview.png)",
        "## 1　上一轮能预测什么",
        "新分支用相同的秩 8 初始化。真实配对在历史标定题上拟合同一 token 的跨轮线性预测，打乱配对只更改拟合时的配对。"
        "表中为答案预测位置的残差能量与当前状态能量之比 η，单位为 %。值越小，剩余能量越少。差值单位是百分点。",
        table("底座与基准|真旧|真新|真实配对新减旧 [95%]|乱序旧|乱序新|两组新旧差之差 [95%]", e),
        "末列为 (真新 − 真旧) − (乱序新 − 乱序旧)。若大于零，真实配对相对乱序对旧题的能量削减更多。该测量固定所有激活，覆盖全部切换。",
        "[逐切换残差](figures/02-residuals.png) · [提示与答案的对照](figures/12-selectivity.png) · [按层、轮次与 Q/V 分解](figures/03-layers.png) · [初始化和归档因子](figures/09-comparison.png)",
        "补充分析直接投影当前训练题的梯度，检查跨轮输入与当前轮线性变换的差异。[数学定义和实测](gradient.md) · [方向与一阶下降预测](figures/11-gradient.png)",
        "## 2　相同旧题 KL 目标下，新题表现如何",
        "真实配对和首轮只观察在第 1 轮都不写入。后者从第 2 轮起直接使用当前状态。各自用相同的 128 道当前任务训练题求一次末轮梯度，改变临时分支幅度，再执行整个循环。"
        "旧题三折标定目标为 0.01 nat，旧题留一折复测。仅比较双方四折都可选幅度的切换。新题的 NLL 降幅为锚点减干预，得分变化为干预减锚点。",
        "下表比较真实配对减首轮只观察。KL 三列依次是双方留出实测值和逐切换绝对差均值，单位为 10⁻³ nat。NLL 降幅差以 nat 计。得分差以百分点计。正值表示配对组新题表现更高。胜平负按新题得分差的符号计数。",
        table(
            "底座与基准|覆盖|真 KL|对照 KL|平均绝对差|新题 NLL 降幅差 [95%]|新题得分差 [95%]|胜 / 平 / 负",
            main,
        ),
        "两组各自相对零干预的变化如下。两列都是负数时，正的组间分差仅表示真实配对下降得较少。每行使用与上表相同的切换。",
        table(
            "底座与基准|覆盖|配对新分变化|对照新分变化|配对旧分变化|对照旧分变化|配对新 NLL 降幅|对照新 NLL 降幅",
            changes,
        ),
        "旧题净分等于逐题增分减丢分。旧题按任务等权，最近任务为刚学完的第 i 个任务。丢分差为正表示真实配对额外丢分。末列每次剔除一个切换，重算其余切换的新题得分差均值。",
        table(
            "底座与基准|旧题净分差 [95%]|旧题丢分差 [95%]|旧题增分差|最近任务净分差|新题逐项剔除范围",
            retention,
        ),
        "[旧题代价与新题 NLL 曲线](figures/04-curves.png) · [幅度标定误差](figures/07-costs.png) · [旧题锚点分数](figures/08-anchors.png)",
        "### 零幅度与可比切换",
        "目标为 0.01 nat。原规则只在首个上穿区间的两个端点和区间内复测点中选择最接近目标的候选。如果第一个区间就上穿，零也在候选中。区间覆盖只表示出现过上穿。选到零时该折对模型的增量为零，未达则没有该折干预结果。六个主条件都计入下表。带内指三折标定 KL 在目标的 ±2.5% 以内。两列误差为有选幅结果各折的绝对偏差中位数，单位 10⁻³ nat。",
        table("底座与基准|总折数|正幅度|选零|未达|带内|标定误差|留出误差", selection),
        "以下补充比较要求双方的四折都选中正幅度，仅依据标定结果筛选。覆盖和实测代价需同时读取。新分变化相对各自零干预，差值为真实配对减首轮只观察。旧 KL 以 10⁻³ nat 计。[近零干预](resolution/overview.md)记录了细化网格复测、固定专家索引和各旧任务的实测响应。[补充协议](../resolution.md)另列触发规则。",
        table(
            "底座与基准|切换|真 KL|对照 KL|真新分变化|对照新分变化|新题分差 [95%]|NLL 降幅差|旧净分差|拆批新分差",
            positive,
        ),
        "[逐切换正幅度与零幅度计数](response.csv) · [五个对照的严格正幅度区间](response_contrasts.csv)",
        "## 3　真实配对与五种写入规则的比较",
        "全轮写入还在第 1 轮更新。固定差分直接减去上一轮。只读当前轮用反向预测的上一轮状态，检查当前状态的线性变换能否近似真实缓存。"
        "成对列比较双方共同完整的切换。核心列另要求真实配对、首轮只观察、固定差分和打乱配对均完整。每一行都是配对组减对应对照。",
        table(
            "底座与基准|对照|成对|新题得分差 [95%]|NLL 降幅差|旧 KL 差 ×10³|旧净分差|核心|核心新题分差",
            checks,
        ),
        "![五组配对差](figures/05-forest.png)",
        "[逐任务得分差](figures/06-switches.png) · [逐项剔除数据](paired.csv) · [成对实测代价差](pair_costs.csv)",
        "### 上一轮实际状态和当前轮线性替代",
        "两组在首轮都只记录。真实配对的输入为 $z_d-Rz_{d-1}$。只读当前轮组用完整历史矩计算反向回归 $L$，得到 $(I-RL)z_d$。"
        "两者使用同一个 $R$，各自从该规则的梯度构造方向并独立标定。比较的是两条完整规则，包含梯度和幅度的差异。"
        "新题变化均相对零干预，差值为真实配对减只读当前轮。每行两组使用相同切换。",
        table(CACHE_COLUMNS, cache),
        "![真实配对与当前轮替代](figures/13-cache.png)",
        "## 4　换目标或推理批次时是否改变",
        "以下两表均比较真实配对与首轮只观察。0.005 与 0.02 nat 只用旧题三折确定网格区间，在该段插值留出旧题 KL 和新题 NLL 降幅。0.01 nat 使用独立实测值。各行的可达集合可能不同。没有插值得分。",
        table("底座与基准|KL 目标|覆盖|真 KL ×10³|对照 KL ×10³|新题 NLL 降幅差 [95%]", sensitivity),
        "vLLM 主生成按任务与折分批。补充检查将每个新题折再拆为两批，用相同幅度重做锚点与全部干预。翻转只计正负互换，零与非零之间的变化不计入。TRACE 的去空白复评分只移除生成首尾空白。",
        table("底座与基准|切换|主分差|拆批分差 [95%]|单次最大改变量|翻转次数|去空白分差", half),
        "[逐切换拆批结果](figures/10-batch.png) · [原始尾部压力检查与固定续写检查](../README.md#数值核验记录)。三组原始末 8 token 的跨后端最大误差超过上限。固定续写检查均通过。Inkling CRG 在单条与混批间仍有较大数值差异。",
        "### TRACE 的答案格式",
        "首个切换的新任务是 FOMC。以下补充分解在查看原始与去空白评分差异后加入。每个输出都与同一题的未干预文本配对。"
        "第 4 列统计本组带首尾空白的题数，第 5 列只统计两条文本不同但去掉首尾空白后相同的题数，第 6 列还包括两条文本原本就相同的题。",
        table(
            "底座与基准|规则|题数|有首尾空白|仅空白改变|去空白后相同|原分|去空白分|相同贡献|不同贡献", form
        ),
        "最后两列分别累加去空白后文本相同与不同的题在原评分下的变化，分母均为该任务全部题数，两列之和为该组相对原模型的原分变化。"
        "去空白分仅修改预测文本的首尾空白并调用同一评分器，不改主分数。单位为百分点。",
        "[全部 TRACE 切换的格式分解](figures/14-formatting.png) · [逐任务统计](format.csv)",
        "## 5　覆盖与复算",
        table(
            "底座与基准|完整曲线|可选幅度的折|非单调折|主锚点生成|主干预生成|新题拆批生成|主生成达长度上限",
            resources,
        ),
        "四折完整表示四次标定都能在网格中找到跨越目标的区间。表中分母包括六个主条件。找不到区间的折没有生成对应干预，不填零、不外推。部分可达的切换仍逐折保存，整次切换分差留空。",
        "下表按各步骤成功落盘的记录累加耗时，单位为小时。不同切换在多张 GPU 上并行。未计入进程启动、锚点构建、预检、核验、中断重做与近零补充实验。",
        table("底座与基准|历史统计|训练题梯度|曲线和额外干预|主生成|新题拆批", timing),
        "方括号为 2,000 次任务内配对题目重采样的 95% 百分位区间。生成与 NLL 的区间以已选幅度和切换集合为条件。"
        "所有结果来自单种子、单顺序和先前用过的开发面板。梯度基于给定输入因子，不能直接推断完整训练效果或测试集遗忘。",
        "[逐折](folds.csv) · [全部标定路径](selection.jsonl.gz) · [全部切换](switches.csv) · [按旧任务](tasks.csv) · [锚点](anchors.csv) · [固定幅度](grid.csv) · [配对区间](contrasts.csv) · [能量](energy.csv) · [分层数据](layer.csv.gz) · [生成凭据](receipts.csv) · [数量核对](audit.json) · [逐题复算](../portable.py)",
    ]
    return "\n\n".join(docs) + "\n"


def switch_sheet(g, t):
    sw = t["switches"]
    anchors = t["anchors"]
    ans = select(t["energy"], region="answer")
    tasks = sw[["i", "recent", "new"]].drop_duplicates().sort_values("i")
    task_name = {r.i: f"{r.i} → {r.i + 1}　{r.new}" for r in tasks.itertuples()}
    retained = []
    for i, title in task_name.items():
        row = select(ans, i=i)
        p = single(row, arm="paired")
        u = single(row, arm="shuffle")
        diff = single(row, arm="diff")
        exact = single(row, arm="exact")
        retained.append(
            [
                title,
                val(p.eta_old, 2, 100),
                val(p.eta_new, 2, 100),
                delta(p.gap, 100),
                val(u.eta_old, 2, 100),
                val(u.eta_new, 2, 100),
                delta(p.gap - u.gap, 100),
                val(diff.eta_old, 2, 100),
                val(exact.eta_old, 2, 100),
            ]
        )
    q = pairs(sw, "state")
    differences = []
    for i, r in q.iterrows():
        differences.append(
            [
                task_name[i],
                val(r.old_kl_p, 2, 1000),
                val(r.old_kl_c, 2, 1000),
                delta(r.new_nll_gain_p - r.new_nll_gain_c, 1, 3),
                delta(r.delta),
                delta(r.old_change_pp_p - r.old_change_pp_c),
                delta(r.old_loss_pp_p - r.old_loss_pp_c),
                delta(r.recent_change_pp_p - r.recent_change_pp_c),
                delta(r.new_half_change_pp_p - r.new_half_change_pp_c),
            ]
        )
    controls = []
    for i, title in task_name.items():
        row = select(sw, i=i)
        values = []
        for foil in FOILS:
            x = pairs(row, foil)
            values.append(delta(x.delta.iloc[0]) if len(x) else "—")
        controls.append([title, *values])
    by_rule = []
    for i, title in task_name.items():
        for arm in PRIMARY:
            r = single(sw, i=i, arm=arm)
            by_rule.append(
                [
                    title,
                    RULE[arm],
                    f"{r.matched_folds}/4",
                    int((select(t["folds"], i=i, arm=arm).alpha == 0).sum()),
                    val(r.mean_alpha, 4),
                    val(r.calibrated, 2, 1e3),
                    val(r.old_kl, 2, 1e3),
                    delta(r.new_nll_gain, 1, 3),
                    delta(r.new_change_pp),
                    delta(r.old_change_pp),
                    val(r.old_loss_pp),
                    val(r.old_gain_pp),
                    delta(r.recent_change_pp),
                    delta(r.new_half_change_pp),
                ]
            )
    summary = []
    for scope in ("available", "core"):
        for arm in PRIMARY:
            r = single(t["arms"], arm=arm, scope=scope)
            summary.append(
                [
                    "各自" if scope == "available" else "核心",
                    RULE[arm],
                    f"{r.n}/{r.total}",
                    val(r.old_kl, 2, 1e3),
                    val(r.old_anchor),
                    val(r.old_score),
                    delta(r.old_change_pp),
                    val(r.new_anchor),
                    val(r.new_score),
                    delta(r.new_change_pp),
                    delta(r.new_nll_gain, 1, 3),
                ]
            )
    diag = []
    for region in ("answer", "prompt"):
        for tag in (
            "paired",
            "diff",
            "shuffle",
            "shuffle2",
            "shuffle3",
            "shuffle4",
            "exact",
            "current",
            "arch_paired",
            "arch_diff",
            "arch_shuffle",
            "arch_exact",
            "arch_current",
        ):
            z = select(t["energy"], region=region, arm=tag)
            diag.append(
                [
                    "答案" if region == "answer" else "提示",
                    tag,
                    val(z.raw_old.mean(), 4),
                    val(z.res_old.mean(), 4),
                    val(z.eta_old.mean(), 2, 100),
                    val(z.eta_recent.mean(), 2, 100),
                    val(z.raw_new.mean(), 4),
                    val(z.res_new.mean(), 4),
                    val(z.eta_new.mean(), 2, 100),
                    delta(z.gap.mean(), 100),
                    counts(z.gap),
                ]
            )
    age = []
    order = list(tasks.recent) + [tasks.new.iloc[-1]]
    for i, title in task_name.items():
        row = select(anchors, i=i).set_index("task").score
        age.append([title, *[val(row.get(k), 1) for k in order]])
    fixed = []
    for arm, df in t["grid"].groupby("arm", sort=False):

        def aggregate(a):
            fr = select(df, alpha=a)
            if fr.empty:
                return ["—", "—", "—"]
            return [val(fr.old_kl.mean(), 4), delta(fr.new_nll_gain.mean(), 1, 3), counts(fr.new_nll_gain)]

        fixed.append([arm, *aggregate(1 / 32), *aggregate(1.0)])
    return (
        "\n\n".join(
            [
                f"# {NAMES[g]}　跨轮预测的逐切换结果",
                "[总览](overview.md) · [图册](figures/mechanism.pdf) · [逐折选幅](folds.csv) · [旧任务逐项得分](tasks.csv)",
                "## 1　冻结激活上的预测",
                "按切换展示答案预测位置的残差保留率，单位为 %。两组差为真实配对的新旧差减去乱序的新旧差，单位为百分点。未压缩使用完整历史矩。",
                table("切换与新任务|真旧|真新|真新减旧|乱序旧|乱序新|两组差|固定差分旧|未压缩旧", retained),
                "## 2　真实配对减首轮只观察",
                "仅列双方四折完整的切换。KL 为实测值，单位 10⁻³ nat。NLL 降幅差单位为 nat。生成分数以百分点计，丢分差为正表示配对组丢分更多。最近指刚完成的旧任务。拆批只改新题请求的分组。",
                table(
                    "切换与新任务|真 KL|对照 KL|NLL 降幅差|新题分差|旧题净分差|旧题丢分差|最近净分差|拆批新题分差",
                    differences,
                ),
                "## 3　真实配对减各个对照的新题得分",
                "列名为被减去的对照。任一方不完整记为 —。",
                table("切换与新任务|" + "|".join(RULE[a] for a in FOILS), controls),
                "## 4　六个主条件的覆盖和原始变化",
                "新旧分数变化和 NLL 降幅均相对零干预锚点。旧任务先按题、再按任务等权。各自指单组完整的切换，核心还要求前四种规则都完整。不同集合的行不能直接相减。",
                table(
                    "集合|条件|切换|旧 KL ×10³|旧锚点|干预后旧分|旧净变|新锚点|干预后新分|新净变|新 NLL 降幅",
                    summary,
                ),
                "每种规则、每折独立选择幅度。α 和标定 KL 是四折均值，旧 KL 为留出题的实测均值。标定、实测 KL 以 10⁻³ nat 计。标定有缺折时只列折数，部分结果保留在逐折文件里。",
                table(
                    "切换与新任务|条件|折数|选零折数|α|标定 KL|旧 KL|新 NLL 降幅|新分变化|旧净变|旧丢分|旧增分|最近净变|拆批新分变化",
                    by_rule,
                ),
                "## 5　未干预检查点的任务得分",
                "横轴依任务顺序。第 i 行包含所有 i 个旧任务及右侧一个新任务。空格以 — 表示。开发集得分按 0 到 100 计。",
                table("切换与新任务|" + "|".join(order), age),
                "## 6　压缩、配对、输入因子和位置",
                "前缀 arch_ 使用已归档全轮 LoRA 的输入因子。shuffle 到 shuffle4 只改变历史配对。η 为各投影、相邻轮次与切换的比值均值，不能用汇总后的能量直接相除。正平负按新减旧的符号统计。",
                table(
                    "预测位置|规则|旧原始能量|旧剩余能量|旧 η %|最近 η %|新原始能量|新剩余能量|新 η %|新减旧|正 / 平 / 负",
                    diag,
                ),
                "## 7　固定幅度的教师强制检查",
                "每个条件在所有切换上汇总。单位为 nat。α = 1 对齐归档分支的原始矩阵范数，未对齐旧 KL。正平负按新题 NLL 降幅的符号统计。归档因子没有针对各规则再训练。",
                table("规则|1/32 旧 KL|1/32 新降幅|正 / 平 / 负|1 旧 KL|1 新降幅|正 / 平 / 负", fixed),
            ]
        )
        + "\n"
    )


def run(root=REPORT):
    groups = load(root)
    (root / "overview.md").write_text(overall(groups))
    for name, t in groups.items():
        (root / (name + ".md")).write_text(switch_sheet(name, t))


if __name__ == "__main__":
    run()
