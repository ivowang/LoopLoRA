"""Rebuild the small-amplitude tables in an ordinary checkout with NumPy and pandas."""

import numpy as np
import pandas as pd

from .estimates import effects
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
    ("primary", "original", "原网格"),
    ("primary", "positive", "原网格正幅度"),
    ("expanded", "original", "细网格"),
    ("expanded", "positive", "细网格正幅度"),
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
        for df, mode in ((part, "原网格"), (select(new, group=k[0], i=k[1]), "细化")):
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
                    int((h <= 0.00025).sum()),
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
        for regime, desc in (("primary", "原网格"), ("expanded", "细化")):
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


def by_task(group, i, names, panel):
    """Attribute the held response to individual tasks, preserving gross gains and losses."""
    arms, task, scores = (panel[k] for k in ("arms", "task", "gen"))
    kl, gain = (panel[k] for k in ("held_kl", "held_gain"))
    text = panel["text_difference"]
    if (
        len(names) != i + 1
        or len(set(names)) != len(names)
        or len(set(arms)) != len(arms)
        or not np.array_equal(np.unique(task), np.arange(i + 1))
        or scores.shape != (len(arms) + 1, len(task))
        or text.shape != kl.shape
        or text.dtype != np.bool_
        or kl.shape != gain.shape
        or kl.shape != (len(arms), len(task))
        or not np.isfinite(kl).all()
    ):
        raise ValueError("Expected complete held responses on each distinct task.")
    out = []
    for j, arm in enumerate(arms):
        obs = effects(scores[0], scores[j + 1], kl[j], gain[j])
        obs["responded"] = (kl[j] > 1e-12).astype(float)
        for t, name in enumerate(names):
            mask = task == t
            out.append(
                dict(
                    group=group,
                    i=i,
                    new=names[-1],
                    arm=arm,
                    side="new" if t == i else "old",
                    task=name,
                    questions=int(mask.sum()),
                    changed=int(np.count_nonzero(scores[j + 1, mask] != scores[0, mask])),
                    text_changed=int(text[j, mask].sum()),
                    text_only=int(np.count_nonzero(text[j, mask] & (scores[j + 1, mask] == scores[0, mask]))),
                    **{k: x[mask].mean() for k, x in obs.items()},
                )
            )
    return pd.DataFrame(out)


def task_panel(keys, root, contrasts):
    pieces = []
    for group, i in sorted(keys):
        with (
            np.load(root / "per-question" / (group + ".npz"), allow_pickle=False) as main,
            np.load(root / "resolution" / f"{group}-{i:02d}.npz", allow_pickle=False) as panel,
        ):
            if (
                set(panel["arms"]) != set(RULES)
                or not np.array_equal(main["arms"], panel["arms"])
                or any(not np.array_equal(main[f"i{i}_{k}"], panel[k]) for k in ("task", "rank", "fold"))
            ):
                raise ValueError("Different task order or held exposures.")
            pieces.append(by_task(group, i, main["order"].tolist()[: i + 1], panel))
    frame = pd.concat(pieces, ignore_index=True)
    for (g, i, arm, side), part in frame.groupby([*SWITCH, "arm", "side"]):
        check = single(contrasts, group=g, regime="expanded", i=i, arm=arm)
        fields = [
            "change_pp",
            "responded",
            *(["kl", "loss_pp", "gain_pp"] if side == "old" else ["nll_gain"]),
        ]
        if part.new.iloc[0] != check.new or not np.allclose(
            part[fields].mean(), [check[side + "_" + k] for k in fields], rtol=1e-11, atol=1e-12
        ):
            raise ValueError("Per-task responses disagree with matched scores.")
    return frame


def changes_by_rule(frame):
    body = []
    for (group, i), rows in select(frame, side="new").groupby(SWITCH):
        if rows[["task", "anchor", "questions"]].nunique().max() != 1 or set(rows.arm) != set(RULES):
            raise ValueError("New task or anchor changed within a switch.")
        first = rows.iloc[0]
        body.append(
            [
                label(group, i),
                first.task,
                first.questions,
                val(first.anchor),
                *[f"{v.text_changed} / {v.changed}" for v in (single(rows, arm=a) for a in RULES)],
            ]
        )
    return body


def concentration(frame):
    body = []
    for (group, i), rows in select(frame, side="old").groupby(SWITCH):
        for arm in ("paired", "state", "current"):
            x = select(rows, arm=arm)
            peak = x.loc[x.kl.idxmax()]
            body.append(
                [
                    label(group, i),
                    RULE[arm],
                    val(x.kl.mean(), 2, 1e3),
                    peak.task,
                    val(peak.kl, 2, 1e3),
                    val(peak.kl / x.kl.sum(), 1, 100) if x.kl.sum() > 0 else "—",
                    val(peak.loss_pp),
                    delta(peak.change_pp),
                    val(x.responded.mean(), 1, 100),
                ]
            )
    return body


def matched_rows(frame, tasks):
    ans = []
    for (g, i), sub in frame.groupby(SWITCH):
        for arm in ("paired", "state"):
            a = single(sub, side="old", arm=arm)
            b = single(sub, side="new", arm=arm)
            part = select(tasks, group=g, i=i, arm=arm)
            if (
                a.alpha_min <= 0
                or a.alpha_max < a.alpha_min
                or not np.allclose(
                    [a.kl, b.gain, a.alpha_min, a.alpha_max],
                    [
                        select(part, side="old").kl.mean(),
                        single(part, side="new").nll_gain,
                        b.alpha_min,
                        b.alpha_max,
                    ],
                    atol=1e-13,
                    rtol=1e-12,
                )
            ):
                raise ValueError("Inconsistent selected routing responses.")
            ans.append(
                [
                    label(g, i),
                    RULE[arm],
                    val(a.alpha_min, 2, 1e5) + " 至 " + val(a.alpha_max, 2, 1e5),
                    val(a.fraction_qv, 5, 100),
                    val(a.fraction_expert_sets, 3, 100),
                    val(b.fraction_expert_sets, 3, 100),
                    val(a.kl, 4, 1e3),
                    val(a.fixed_kl, 4, 1e3),
                    delta(b.gain, 1e3, 4),
                    delta(b.fixed_gain, 1e3, 4),
                ]
            )
    return ans


def link_switches(energy, response):
    """Join contrasts within a switch. Missing KL brackets have no generation contrast."""
    key = [*SWITCH, "new"]
    arms = ["paired", "shuffle"]

    def paired_rows(raw):
        a, b = (select(raw, arm=arm).set_index(key).sort_index() for arm in arms)
        if not len(a) or not a.index.is_unique or not a.index.equals(b.index):
            raise ValueError("Expected the same switches for both arms.")
        return a, b

    p, q = paired_rows(select(energy, region="answer"))
    table = pd.DataFrame({"selectivity_pp": 100 * (p.gap - q.gap)})
    if not np.isfinite(table.selectivity_pp).all():
        raise ValueError("Incomplete residual comparison.")
    for name in ("primary", "expanded"):
        a, b = paired_rows(select(response, regime=name))
        if not table.index.equals(a.index):
            raise ValueError("Different switches in energy and generation.")
        valid = (a.unreachable_folds == 0) & (b.unreachable_folds == 0)
        for metric, suffix in [("new_change_pp", ""), ("new_half_change_pp", "_half")]:
            diff = a[metric] - b[metric]
            if not np.isfinite(diff).equals(valid):
                raise ValueError("Score contrast without complete coverage.")
            table[name + suffix] = diff
    return table.reset_index()


def outcomes(frame):
    rows = []
    for tag, title in (("primary", "原网格"), ("expanded", "细化后")):
        for mask, desc in ((frame.selectivity_pp > 0, "正"), (frame.selectivity_pp <= 0, "非正")):
            part = frame[mask]
            row = [title, desc, len(part), int(part[tag].notna().sum())]
            for name in (tag, tag + "_half"):
                d = part[name].dropna()
                row.extend(
                    [
                        f"{(d > 1e-10).sum()} / {(d.abs() <= 1e-10).sum()} / {(d < -1e-10).sum()}",
                        delta(d.mean()),
                    ]
                )
            rows.append(row)
    return rows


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
    f["tasks"] = task_panel(keys, root, f["response"])
    f["joint"] = link_switches(frame(root, "energy"), f["response"])
    for name, n in (("matched", 4), ("matched_runs", 1), ("matched_folds", 16)):
        y = frame(ext, name)
        if set(map(tuple, y[SWITCH].values)) != keys or not y.groupby(SWITCH).size().eq(n).all():
            raise ValueError("Incomplete matched routing table.")
        f[name] = y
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
        f["measurements"].seconds.sum()
        + dec.seconds.sum()
        + dec.half_seconds.sum()
        + runs.seconds.sum()
        + f["matched_runs"].seconds.sum()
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
        "# 小幅度干预、专家选择与残差对照",
        "[主报告](../overview.md) · [追加检查的触发规则](../../resolution.md) · [六页图册](supplement.pdf) · [验证与制表程序](../../supplement.py)",
        "## 1　网格细化规则和覆盖",
        f"原网格有 {len(keys)} 次切换至少一折选中零幅度。下表限于这 {len(keys)} 次切换。"
        "每次切换有六组条件和四折。每折只读另外三折旧题的原选择。若任何一个条件选零，该折六个条件都在 1/32 以下增加 11 个测量点，保留原正幅度点和首个向上穿越区间的选择规则。没有穿越区间的折不因缺值而细化。",
        f"这 {len(new)} 折中，原有 {int((old.alpha == 0).sum())} 折选零，细化后有 {int((new.alpha == 0).sum())} 折选零。"
        "带内指实测 KL 距 0.01 nat 不超过 2.5%。标定带内按三折旧题计，留出带内按未参与该折选幅的旧题计。后三列为与目标的绝对偏差，单位 10⁻³ nat。各折等权。",
        f"细化后，三折标定有 {int(((new.calibrated - 0.01).abs() <= 0.00025).sum())} 折在带内，"
        f"留出旧题有 {int(((new.old_kl - 0.01).abs() <= 0.00025).sum())} 折在带内。"
        f"在 {int(new.nonmonotone.sum())} 折中，固定网格上的三折平均 KL 至少出现一次随幅度增加而减小。",
        table(
            "切换|网格|正幅度|选零|未达|标定带内|留出带内|标定平均偏差|留出平均偏差|留出最大偏差",
            diagnostic_rows(old, new),
        ),
        "![细化的固定幅度曲线](19-grid.png)",
        "曲线在固定幅度下对全部旧题计算，标定与评价使用的折另行隔离。[逐折点](folds.csv) · [六种规则的完整网格](grid.csv) · [重复前向凭据](measurements.csv)",
        "## 2　新旧任务的成对结果",
        "下表覆盖 Inkling 全部切换。主对比为真实配对减首轮只观察。每个基准的前两行分别使用原切换集合与双方四折均为正幅度的子集，后两行在细化后按同一标准重算。"
        "未触发的切换复用原测量。旧 KL 按留出题实测，以 10⁻³ nat 计。新题 NLL 降幅差以 nat 计。得分差以百分点计。区间由任务内成对重采样 2,000 次得到，条件为已选幅度和切换集合。",
        table(
            "底座与任务流|口径|切换|配对 KL|对照 KL|新题分差 [95%]|新题 NLL 降幅差 [95%]|旧净分差|拆批新题分差",
            recipes,
        ),
        "![原网格、严格正幅度和细化的比较](21-effects.png)",
        "以下只列触发细化的切换。正幅度折数按真实配对 / 首轮只观察列出。每一行的新题变化以本次运行内的零干预为参照。",
        table(
            "切换|新任务|网格|正幅度折数|配对 KL|对照 KL|配对新题变化|对照新题变化|新题分差|旧题净分差",
            switch_rows(f["response"], keys),
        ),
        "下表按“预测文本改变的题数 / 单题得分改变的题数”列出每种规则在新任务上的变化。两项均与同一进程、同一分批的零干预逐题比较。文本保留首尾空白，得分改变含升分与降分。锚点得分以百分制表示。统计基于主生成，未计入拆批复测。[逐任务计数](tasks.csv)中的 text_only 表示文本改变但分数相同的题数。",
        table("切换|新任务|题数|锚点得分|" + "|".join(RULE[a] for a in RULES), changes_by_rule(f["tasks"])),
        "### 细化网格后与只读当前轮对比",
        "下表改用只读当前轮的线性变换作为对照。两种口径均采用细化结果。四折可达允许选到零，仅正幅度额外要求双方四折都选中正幅度。",
        table(
            CACHE_COLUMNS,
            cache_comparisons(
                f["response_contrasts"][f["response_contrasts"].group.str.startswith("inkling-")], "expanded"
            ),
        ),
        "[各规则与五种对照](../response_contrasts.csv) · [逐切换](../response.csv)",
        "## 3　固定专家选择",
        "选取四个触发细化的切换，加上各基准首个切换。教师强制前向使用同一批旧题和同一参考前缀，分别自由选择专家，或固定零干预的专家索引并重算权重。两种运行均从同一旧模型出发。各次零干预的末轮答案隐藏状态逐元素相同。",
        "![专家集合、投影写入和输出 KL](20-routing.png)",
        "自由选择下，Q/V 改变率指本次写入使 BF16 存储值改变的坐标比例。专家集合改变率与未干预前向比较，忽略同一组专家的顺序。"
        "两列按有效位置池化，百分比的分母分别是每位置的 98,304 个投影坐标和 48 次门控调用。末轮 KL 先按题、再按旧任务等权，单位 10⁻³ nat。"
        "自由减固定包含专家索引变化后在后续层与轮次的全部影响，不能分配到单个专家。该对照仅在教师强制下进行。",
        table("切换|规则|α|Q/V 改变 %|专家集合改变 %|自由 KL|固定 KL|自由减固定", route_rows(f["traffic"])),
        "[原始计数与新旧题结果](routes.csv) · [按任务分解](route_tasks.csv) · [每次运行的记录](route_runs.csv)",
        "## 4　平均 KL 对应的逐任务代价",
        "这项分解在核对细化结果时加入。每个切换用全部旧任务等权平均的 KL 标定，逐任务的 KL 可以不同。"
        "下表在每个切换的各规则下分别取 KL 最大的旧任务，占比为该任务 KL 除以该行所有旧任务 KL 之和。"
        "KL 的单位为 10⁻³ nat。丢分和净变化均仅针对表中列出的任务，以百分点计。末列是单题 KL 大于 10⁻¹² nat 的比例，先按任务内的题平均，再对全部旧任务等权。该阈值只用于统计数值响应。",
        table(
            "切换|规则|平均 KL|最大 KL 所在任务|该任务 KL|占比 %|该任务丢分|该任务净变化|旧题响应率 %",
            concentration(f["tasks"]),
        ),
        "![按旧任务分解的 KL、非零响应、丢分和净变化](22-tasks.png)",
        "[六种写入规则逐任务结果](tasks.csv)包括旧任务和新任务。丢分取每题下降的正部，再对该任务所有题平均。净变化同时计入上升与下降。该表使用各规则各折选定的幅度与自由路由。上一节的固定专家测量使用另外三个固定幅度。",
        "## 5　使用每折已选定的幅度固定专家",
        "三个固定点均与实际选定的幅度不同，因而追加本项对照。这里使用四次切换、两种规则各自的四折选幅结果，不重新标定。"
        "固定索引与自由选择从同一旧模型和同一前缀开始。全部 32 个条件折均复现原自由前向的逐题 KL 和 NLL 降幅。"
        "固定索引的零干预逐元素复现了原答案位置的末轮隐藏状态。两种规则的原标定目标均为 0.01 nat，固定索引后不再匹配 KL。",
        "幅度范围为四折选值的最小值和最大值，以 10⁻⁵ 计。Q/V 列为旧题的写入改变率，专家集合改变率分旧题和新题列出。两类计数均取自由路由下的有效位置，分母与第 3 节定义相同。"
        "两组 KL 均测留出旧题。NLL 降幅用新题未干预损失减干预损失，正数为下降。KL 和 NLL 降幅的单位为 10⁻³ nat。"
        "这些测量仅涉及教师强制前向，生成结果仍由 vLLM 在自由路由下取得。",
        table(
            "切换|规则|幅度范围|旧题 Q/V %|旧题集合 %|新题集合 %|自由 KL|固定 KL|新题自由 NLL 降幅|新题固定 NLL 降幅",
            matched_rows(f["matched"], f["tasks"]),
        ),
        "![按实际干预幅度固定专家](23-matched.png)",
        "[每个切换的响应](matched.csv) · [逐折幅度与结果](matched_folds.csv) · [原始数据散列](matched_runs.csv) · [匿名逐题复算](../../matched_report.py)",
        "## 6　跨进程重复与成本",
        "每个触发细化的切换均从零干预开始在同一 vLLM 进程中完成所有条件，另对新题拆批。下表仅比较两次独立运行中零干预的相同题目。最大分差指单题得分变化绝对值的最大值，以百分点计。",
        table("切换|布局|题次|文本变动|停止原因变动|分数变动|最大分差", zero),
        f"共重新执行 {int(dec.generated.sum()):,} 条主生成和 {int(dec.rebatch.sum()):,} 条拆批生成。"
        f"细化扫描、路由对照和生成记录合计 {duration / 3600:.2f} 小时，按各卡成功记录的耗时相加。未计入模型加载与细化前的独立一致性检查。",
        "[生成记录](decodes.csv) · [重复锚点](zero.csv) · [从匿名逐题文件复算](../../response.py)",
        "## 7　两底座上残差变化与生成分差的对应关系",
        "这项分析在获取分数后补充。下图的每列对应同一底座与任务切换。先在答案预测位置算新题减旧题的残差保留率差，再用真实配对的差值减打乱配对的差值。"
        "该数为正表示相比打乱配对，真实配对使旧题残差保留率比新题多下降。生成列为同一次切换中真实配对减打乱配对的新题得分，单位为百分点。",
        table(
            "网格|保留率差之差|切换|可比|主生成胜 / 平 / 负|主分差|拆批胜 / 平 / 负|拆批分差",
            outcomes(f["joint"]),
        ),
        "两种网格均保留原分组。仅对有共同四折选幅的切换计分，每次切换等权。细化只涉及 Inkling 上的四次切换。"
        "原网格包含选中零的折。不同切换可重复使用相同开发题，两底座也有相同的新任务。此分组只描述同一切换内两个量的符号，不用于估计因果效应。",
        "![残差和得分的逐切换比较](24-joint.png)",
        "[按切换对齐的数值](joint.csv) · [残差保留率](../energy.csv) · [各规则的新旧题得分](../response.csv)",
    ]
    return "\n\n".join(text) + "\n"


if __name__ == "__main__":
    results = read()
    results["joint"].to_csv(REPORT / "resolution" / "joint.csv", index=False)
    results["tasks"].to_csv(REPORT / "resolution" / "tasks.csv", index=False)
    (REPORT / "resolution" / "overview.md").write_text(overview(results))
