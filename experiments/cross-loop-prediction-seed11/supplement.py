"""Rebuild the small-amplitude tables in an ordinary checkout with NumPy and pandas."""

import numpy as np
import pandas as pd

from .reading import NAMES, REPORT, RULE, PRIMARY as RULES
from .reading import CACHE_COLUMNS, cache_comparisons, delta, interval, select, single, table, val

DOSES = (2.0**-20, 2.0**-10, 1 / 32)
GRID = (
    0.0,
    *[2.0**k for k in (-32, -28, -24, -20, -18, -16, -14, -12, -10, -8, -6, -5, -4, -3, -2, -1, 0, 1)],
)
SWITCH = ["group", "i"]
KEY = [*SWITCH, "arm", "fold"]
SCOPE = (
    ("primary", "original", "原规则"),
    ("primary", "positive", "原网格正幅度"),
    ("expanded", "original", "加密"),
    ("expanded", "positive", "加密正幅度"),
)


def matched_folds(primary, fine):
    """Validate the fold-specific trigger against the originally measured choices."""
    pts = primary.set_index(KEY).sort_index()
    aux = fine.set_index(KEY).sort_index()
    expected = set(map(tuple, primary.loc[primary.alpha == 0, SWITCH].to_numpy()))
    if (
        set(map(tuple, fine[SWITCH].to_numpy())) != expected
        or not pts.index.is_unique
        or not aux.index.is_unique
    ):
        raise ValueError("Wrong set of follow-up switches.")
    src = pts[pts.index.droplevel(["fold", "arm"]).isin(expected)]
    if (
        len(aux) != len(expected) * 24
        or not src.index.equals(aux.index)
        or not np.allclose(src.alpha, aux.original, rtol=1e-13, atol=1e-20, equal_nan=True)
    ):
        raise ValueError("Missing or mismatched original dose.")
    active = (src.alpha == 0).groupby(level=["group", "i", "fold"]).transform("any")
    if not (aux.trigger == active.astype(int)).all():
        raise ValueError("Triggers depend on other folds or labels.")
    fields = ["alpha", "calibrated", "old_kl"]
    if not np.allclose(
        src.loc[~active, fields], aux.loc[~active, fields], equal_nan=True, rtol=1e-12, atol=1e-15
    ):
        raise ValueError("An untriggered fold changed.")
    for panel in (src, aux):
        if (panel.alpha < 0).any() or not (panel[fields].notna().eq(panel.alpha.notna(), axis=0)).all().all():
            raise ValueError("Inconsistent missing values.")
    return src.reset_index(), aux.reset_index()


def small_grid(grid):
    ix = [*SWITCH, "arm", "alpha"]
    if (
        not len(grid)
        or grid.duplicated(ix).any()
        or not np.isfinite(grid[["old_kl", "new_nll_gain"]]).all().all()
    ):
        raise ValueError("Repeated or missing observations.")
    if (grid.old_kl < -1e-11).any() or grid.loc[grid.alpha == 0, ["old_kl", "new_nll_gain"]].ne(
        0
    ).any().any():
        raise ValueError("Incorrect KL or zero dose.")
    for _, data in grid.groupby(SWITCH):
        if set(data.arm) != set(RULES) or any(tuple(sorted(g.alpha)) != GRID for _, g in data.groupby("arm")):
            raise ValueError("Incomplete dose response.")
    return grid[(grid.alpha > 0) & (grid.alpha <= 1 / 32)].sort_values(ix)


def route_check(grid, routes):
    obs = select(routes, side="old").copy()
    ix = [*SWITCH, "arm", "alpha"]
    key = obs.set_index(ix)
    nums = [
        "kl",
        "fixed_kl",
        "gain",
        "fixed_gain",
        "fraction_expert_sets",
        "fraction_qv",
        "changed_sets",
        "eligible_sets",
        "changed_scalars",
        "eligible_scalars",
    ]
    if (
        not len(key)
        or not key.index.is_unique
        or not np.isfinite(obs[nums]).all().all()
        or (obs[["kl", "fixed_kl"]] < -1e-11).any().any()
    ):
        raise ValueError("Missing or invalid expert measurements.")
    for _, sub in obs.groupby(SWITCH):
        if (
            set(sub.arm) != {"paired", "state"}
            or set(sub.alpha) != set(DOSES)
            or len(sub) != 6
            or sub.eligible_sets.nunique() != 1
            or sub.triggered.nunique() != 1
        ):
            raise ValueError("Expected two rules at three doses on the same panel.")
    for suffix, fraction in [("sets", "fraction_expert_sets"), ("scalars", "fraction_qv")]:
        changed, total = obs["changed_" + suffix], obs["eligible_" + suffix]
        if (
            (total <= 0).any()
            or (changed < 0).any()
            or (changed > total).any()
            or not np.allclose(changed / total, obs[fraction], atol=1e-18, rtol=1e-12)
        ):
            raise ValueError("Invalid activation counts.")
    if (obs.eligible_sets % 48 != 0).any() or (obs.eligible_sets // 48 * 98304 != obs.eligible_scalars).any():
        raise ValueError("Each position must appear in both measurements.")
    reference = grid[grid.arm.isin(["paired", "state"]) & grid.alpha.isin(DOSES)].set_index(ix).sort_index()
    actual = key[key.triggered == 1].sort_index()
    if not actual.index.equals(reference.index) or not np.allclose(
        reference.old_kl, actual.kl, rtol=1e-12, atol=1e-15
    ):
        raise ValueError("The free-routing scores differ from the dense grid.")
    return obs.sort_values(ix)


def label(group, i):
    return group.split("-")[1].upper() + " " + str(i)


def diagnostic_rows(old, new):
    body = []
    for k, part in old.groupby(SWITCH):
        for df, mode in ((part, "原网格"), (select(new, group=k[0], i=k[1]), "加密")):
            c = (df.calibrated - 0.01).abs()
            h = (df.old_kl - 0.01).abs()
            body.append(
                [
                    label(*k),
                    mode,
                    int((df.alpha > 0).sum()),
                    int((df.alpha == 0).sum()),
                    int(df.alpha.isna().sum()),
                    int((c <= 0.00025).sum()),
                    val(c.mean(), 2, 1e3),
                    val(h.mean(), 2, 1e3),
                    val(h.max(), 2, 1e3),
                ]
            )
    return body


def contrasts(all_rows):
    body = []
    for g in ("inkling-trace", "inkling-crg"):
        for a, b, mode in SCOPE:
            data = select(all_rows, group=g, regime=a, condition=b, foil="state")
            if data.switches.nunique(dropna=False) != 1 or data.n.nunique() != 1:
                raise ValueError("Controls have different denominators.")
            s = single(data, metric="new_change_pp")
            kl = single(data, metric="old_kl")
            body.append(
                [
                    NAMES[g],
                    mode,
                    f"{s.n}/{s.total}",
                    val(kl.treatment, 2, 1e3),
                    val(kl.control, 2, 1e3),
                    interval(s),
                    interval(single(data, metric="new_nll_gain"), 1, 3),
                    delta(single(data, metric="old_change_pp")["mean"]),
                    delta(single(data, metric="new_half_change_pp")["mean"]),
                ]
            )
    return body


def switch_rows(response, keys):
    rows = []
    for group, i in sorted(keys):
        for regime, desc in (("primary", "原网格"), ("expanded", "加密")):
            r = select(response, group=group, i=i, regime=regime)
            a = single(r, arm="paired")
            b = single(r, arm="state")
            rows.append(
                [
                    label(group, i),
                    a.new,
                    desc,
                    f"{a.positive_folds} / {b.positive_folds}",
                    val(a.old_kl, 2, 1000),
                    val(b.old_kl, 2, 1000),
                    delta(a.new_change_pp),
                    delta(b.new_change_pp),
                    delta(a.new_change_pp - b.new_change_pp),
                    delta(a.old_change_pp - b.old_change_pp),
                ]
            )
    return rows


def route_rows(old):
    body = []
    for x in old.itertuples():
        body.append(
            [
                label(x.group, x.i),
                RULE[x.arm],
                f"2^{int(np.log2(x.alpha))}",
                val(x.fraction_qv, 6, 100),
                val(x.fraction_expert_sets, 4, 100),
                val(x.kl, 5, 1000),
                val(x.fixed_kl, 5, 1000),
                delta(x.kl - x.fixed_kl, 1000, 5),
            ]
        )
    return body


def read(root=REPORT):
    ext = root / "resolution"

    def frame(p, name):
        return pd.read_csv(p / (name + ".csv"), float_precision="round_trip", dtype={"switches": str})

    f = {
        k: frame(ext, k)
        for k in ("folds", "routes", "zero", "grid", "decodes", "measurements", "route_tasks", "route_runs")
    }
    for k in ("response", "response_contrasts"):
        f[k] = frame(root, k)
    f["old"], f["new"] = matched_folds(frame(root, "folds"), f["folds"])
    f["lines"] = small_grid(f["grid"])
    f["traffic"] = route_check(f["grid"], f["routes"])
    keys = set(map(tuple, f["new"][SWITCH].drop_duplicates().values))
    if keys != set(map(tuple, f["lines"][SWITCH].values)):
        raise ValueError("Missing dose grids.")
    controls = {("inkling-trace", 1), ("inkling-crg", 1)}
    if keys | controls != set(map(tuple, f["traffic"][SWITCH].values)):
        raise ValueError("Incomplete fixed-expert panel.")
    for name, count in (("zero", 2), ("measurements", 6), ("decodes", 7)):
        if (
            set(map(tuple, f[name][SWITCH].values)) != keys
            or not f[name].groupby(SWITCH).size().eq(count).all()
        ):
            raise ValueError("Missing repeated generations or amplitudes.")
    idx = [*SWITCH, "arm", "alpha", "side"]
    avg = f["route_tasks"].groupby(idx)[["kl", "fixed_kl", "gain", "fixed_gain"]].mean().sort_index()
    check = f["routes"].set_index(idx).sort_index()[avg.columns]
    if not check.index.equals(avg.index) or not np.allclose(check, avg, atol=1e-14, rtol=1e-11):
        raise ValueError("The aggregate and per-task costs differ.")
    for k in ("gen", "half"):
        if (f["zero"].batch == k).sum() != len(keys):
            raise ValueError("Missing repeated anchor.")
    return f


def overview(f):
    grid = f["lines"]
    keys = set(map(tuple, grid[SWITCH].values))
    runs = f["route_runs"]
    if (
        set(map(tuple, runs[SWITCH].values)) != set(map(tuple, f["traffic"][SWITCH].values))
        or not runs.original_equal.eq(True).all()
        or not runs.fixed_equal.eq(True).all()
    ):
        raise ValueError("The anchored routing controls did not pass.")
    dec = f["decodes"]
    duration = (
        f["measurements"].seconds.sum() + dec.seconds.sum() + dec.half_seconds.sum() + runs.seconds.sum()
    )
    old, new = f["old"], f["new"]
    recipes = contrasts(f["response_contrasts"])
    zero = []
    for z in f["zero"].itertuples():
        zero.append(
            [
                label(z.group, z.i),
                "主生成" if z.batch == "gen" else "拆批",
                z.count,
                z.text_changed,
                z.stop_changed,
                z.score_changed,
                val(z.max_score_change, 3, 100),
            ]
        )
    text = [
        "# Inkling 小幅度干预与专家选择",
        "[主报告](../overview.md) · [追加检查的触发规则](../../resolution.md) · [三页图册](supplement.pdf) · [验证与制表程序](../../supplement.py)",
        "## 1　加密规则和覆盖",
        f"原网格有 {len(keys)} 次切换至少一折选中零幅度。下表限于这 {len(keys)} 次切换。"
        "每次切换有六组条件和四折。每折只读另外三折旧题的原选择。若任何一个条件选零，该折六个条件都在 1/32 以下增加 11 个测量点，保留原正幅度点和首个向上穿越区间的选择规则。没有穿越区间的折不因缺值而加密。",
        f"这 {len(new)} 折中，原有 {int((old.alpha == 0).sum())} 折选零，加密后有 {int((new.alpha == 0).sum())} 折选零。"
        "带内为旧题三折标定 KL 距 0.01 nat 不超过 2.5%。后三列为与目标的绝对偏差，单位 10⁻³ nat。各折等权。",
        table("切换|网格|正幅度|选零|未达|带内|标定均值|留出均值|留出最大值", diagnostic_rows(old, new)),
        "![加密的固定幅度曲线](19-grid.png)",
        "曲线在固定幅度下对全部旧题计算，标定与评价使用的折另行隔离。[逐折点](folds.csv) · [六种规则的完整网格](grid.csv) · [重复前向凭据](measurements.csv)",
        "## 2　新旧任务的成对结果",
        "下表覆盖 Inkling 全部切换。主对比为真实配对减首轮只观察。前两行分别使用原切换集合与双方四折均为正幅度的子集，后两行在加密后按同一标准重算。"
        "未触发的切换复用原测量。旧 KL 按留出题实测，以 10⁻³ nat 计。新题 NLL 降幅差以 nat 计。得分差以百分点计。区间由任务内成对重采样 2,000 次得到，条件为已选幅度和切换集合。",
        table(
            "底座与任务流|口径|切换|真 KL|对照 KL|新题分差 [95%]|新题 NLL 降幅差 [95%]|旧净分差|拆批新题分差",
            recipes,
        ),
        "![原网格、严格正幅度和加密的比较](21-effects.png)",
        "以下只列触发加密的切换。正幅度折数按真实配对 / 首轮只观察列出。每一行的新题变化以本次运行内的零干预为参照。",
        table(
            "切换|新任务|网格|正幅度折数|真 KL|对照 KL|真新题变化|对照新题变化|新题分差|旧题净分差",
            switch_rows(f["response"], keys),
        ),
        "### 加密后与只读当前轮对比",
        "下表改用只读当前轮的线性变换作为对照。原规则列包含可达但选零的折，正幅度列要求双方四折都达到正幅度。两者都在加密后的网格上计算。",
        table(
            CACHE_COLUMNS,
            cache_comparisons(
                f["response_contrasts"][f["response_contrasts"].group.str.startswith("inkling-")], "expanded"
            ),
        ),
        "[各规则与五种对照](../response_contrasts.csv) · [逐切换](../response.csv)",
        "## 3　固定专家选择",
        "选取四个触发加密的切换，加上各基准首个切换。教师强制前向使用同一批旧题和同一参考前缀，分别自由选择专家，或固定零干预的专家索引并重算权重。两种运行均从同一旧模型出发。各次零干预的末轮答案隐藏状态逐元素相同。",
        "![专家集合、投影写入和输出 KL](20-routing.png)",
        "自由选择下，Q/V 改变率指本次写入使 BF16 存储值改变的坐标比例。专家集合改变率与未干预前向比较，忽略同一组专家的顺序。"
        "两列按有效位置池化，百分比的分母分别是每位置的 98,304 个投影坐标和 48 次门控调用。末轮 KL 先按题、再按旧任务等权，单位 10⁻³ nat。"
        "自由减固定包含专家索引变化后在后续层与轮次的全部影响，不能分配到单个专家。该对照仅在教师强制下进行。",
        table("切换|规则|α|Q/V 改变 %|专家集合改变 %|自由 KL|固定 KL|自由减固定", route_rows(f["traffic"])),
        "[原始计数与新旧题结果](routes.csv) · [按任务分解](route_tasks.csv) · [每次运行的记录](route_runs.csv)",
        "## 4　跨进程重复与成本",
        "每个加密切换从零干预开始在同一 vLLM 进程中完成所有条件，另对新题拆批。下表仅比较两次独立运行中零干预的相同题目。最大分差指单题得分变化绝对值的最大值，以百分点计。",
        table("切换|布局|题次|文本变动|停止原因变动|分数变动|最大分差", zero),
        f"共重新执行 {int(dec.generated.sum()):,} 条主生成和 {int(dec.rebatch.sum()):,} 条拆批生成。"
        f"加密扫描、路由对照和生成记录合计 {duration / 3600:.2f} 小时，按各卡成功记录的耗时相加。未计入模型加载与加密前的独立一致性检查。",
        "[生成记录](decodes.csv) · [重复锚点](zero.csv) · [从匿名逐题文件复算](../../response.py)",
    ]
    return "\n\n".join(text) + "\n"


if __name__ == "__main__":
    results = read()
    (REPORT / "resolution" / "overview.md").write_text(overview(results))
