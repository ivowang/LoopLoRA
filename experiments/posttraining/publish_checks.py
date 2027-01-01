"""Append sensitivity tables using public aggregate CSVs only."""

import argparse

from .formatting import one, pick, table, ROOT, pct, signed
from .agreement import decompose, persistence
from .publish import bounds, save
from .records import DEV, ARMS

METHODS = {
    "seq-sft": "SFT 串行",
    "mixed-sft": "SFT 混合",
    "seq-rl": "GRPO 串行",
    "mixed-rl": "GRPO 混合",
}
VERSIONS = {
    "primary": "首评",
    "native": "换卡复跑",
    "diag-pair-g0": "排查用同进程",
    "forward": "正序配对",
    "reverse": "逆序配对",
}


def repeat_line(row, scores):
    version, obj, t = (row[k] for k in ("version", "objective", "step"))
    seq, mixed = [
        [
            int(one(scores, version=version, point=f"{arm}-{obj}-{int(t):03d}", suite=k)["success"])
            for k in DEV
        ]
        for arm in ("seq", "mixed")
    ]
    a, b = (100 * sum(x[:3]) / 288 for x in (seq, mixed))
    gaps = [100 * (u - v) / n for u, v, n in zip(seq, mixed, (96, 96, 96, 297), strict=True)]
    fields = ["seq", "mixed", "gap", "math_gap", "code_gap", "if_gap", "arc_gap"]
    if any(
        abs(float(row[k]) - z) > 1e-7 for k, z in zip(fields, [a, b, a - b, *gaps], strict=True)
    ):
        raise ValueError("Score does not match correct answers")
    name = "SFT" if obj == "sft" else "GRPO"
    return (
        f"| {name} | {t} | {VERSIONS[version]} | {pct(a)} | {pct(b)} | {signed(100 * (sum(seq[:3]) - sum(mixed[:3])) / 288)} | "
        + " | ".join(signed(x) for x in gaps)
        + f" | {row['discordant_from_primary']} |"
    )


def repeats(complete):
    results = table("decode-repeats")
    effects = table("decode-gaps")
    history = table("decode-history")
    lines = [
        "### 原生四轮的串行减混合",
        "",
        "均分按三领域等权计算，后五个分数列为百分点差。最后一列为两组各 288 道三领域题合在一起、相对首评判分发生变化的总条数。换卡复跑的两组可能在不同进程生成。正序和逆序各在自己的进程内配对。排查用同进程先加载混合再加载串行。同一权重的不同解码不作为训练重复或置信区间的重采样单位。",
        "",
        "| 目标 | 步数 | 版本 | 串行 | 混合 | 均分差 | 数学差 | 代码差 | 指令差 | ARC 差 | 与首评不同 |",
        "| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for obj in ("sft", "rl"):
        for step in (64, 128, 192):
            if step == 192 and obj == "rl" and not complete:
                continue
            for version in VERSIONS:
                if version == "diag-pair-g0" and (obj, step) != ("rl", 128):
                    continue
                item = one(effects, version=version, objective=obj, step=step)
                lines.append(repeat_line(item, results))
    lines.extend(
        [
            "",
            "### 复跑开销与差异计数",
            "",
            "按回答计数。各次都从相同封存权重重新生成。每组包含 ARC，开销以面板秒数累加，未计引擎加载和分数复判。换卡复跑与训练预算页中的记录相同，只计一次。",
            "",
            "| 版本 | 回答数 | token 序列变化 | 停止变化 | 判分变化 | 生成 token | 生成秒数 | 判分秒数 |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for v, name in {**VERSIONS, "diag-single-g3": "串行第 128 步单独换卡"}.items():
        if v == "primary":
            continue
        r = pick(results, version=v)
        nums = [
            f"{sum(int(x[k]) for x in r):,}"
            for k in ("n", "tokens_changed", "stops_changed", "scores_changed", "tokens")
        ]
        secs = [f"{sum(float(x[k]) for x in r):,.1f}" for k in ("seconds", "judge_s")]
        lines.append(f"| {name} | " + " | ".join([*nums, *secs]) + " |")
    if len(history) != 21 or any(
        int(r["batches"]) != 14 or int(r["tokens"]) != 27874 for r in history
    ):
        raise ValueError("Check probe scheduling")
    elapsed = sum(float(r["seconds"]) for r in history)
    lines.extend(
        [
            "",
            f"另有 3 个独立 vLLM 进程专门复核 ARC 的加载顺序。每个进程各读出 7 次，每次 297 题。合计 6,237 个单 token，解码共 {elapsed:,.1f} 秒。每次有 14 个非空调度批次，处理 27,874 个输入 token。",
            "",
            "[逐面板复跑](tables/decode-repeats.csv) · [同一版本分差](tables/decode-gaps.csv) · [ARC 进程探针](tables/decode-history.csv)",
        ]
    )
    lines.extend(agreement_tables(complete))
    return lines


def agreement_tables(complete):
    summary = persistence(complete)
    out = [
        "",
        "### 每次都由同一组答对的题有多少",
        "",
        "事后按同一题对齐首评、换卡、正序与逆序共四版。排查用的两个进程只包含部分状态，未计入本表。各行均有 288 道开发题。仅串行和仅混合指该组独自答对。反转指某一版仅串行答对且另一版仅混合答对。净差范围用四版各自的串行通过数减混合通过数，单位为题，未做重采样。",
        "",
        "| 目标 | 步 | 首评仅串行 | 首评仅混合 | 四次均仅串行 | 四次均仅混合 | 至少一次两组判分不同 | 反转 | 净差范围 |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in pick(summary, suite="dev3"):
        name = "SFT" if row["objective"] == "sft" else "GRPO"
        cols = [
            str(row[k])
            for k in (
                "step",
                "primary_seq",
                "primary_mixed",
                "stable_seq",
                "stable_mixed",
                "ever_different",
                "opposite",
            )
        ]
        out.append(
            f"| {name} | " + " | ".join(cols) + f" | [{row['min_net']:+d}, {row['max_net']:+d}] |"
        )
    out.extend(
        [
            "",
            "[同题四版配对频数](tables/decode-patterns.csv)中，`seq`、`mixed`、`both`、`neither` 依次表示该题仅串行答对、仅混合答对、都答对、都答错。未出现的组合计数为零。相同模型在不同进程可能得到相同回答，四次相同不表示独立复现了四次训练。",
        ]
    )
    if not complete:
        return out
    out.extend(
        [
            "",
            "### 首评的净差和逐题差异",
            "",
            "以下均以题为单位。每个读出 288 题，三个领域各 96 题。令 $w_i,l_i$ 为领域 $i$ 中分别只有串行、只有混合通过的题数。设 $G=\\sum_i(w_i-l_i)$，$A=\\sum_i|w_i-l_i|$，$D=\\sum_i(w_i+l_i)$。两组判分不同的 $D$ 题可写成 $|G|+(A-|G|)+(D-A)$。后两项分别数出跨领域、同一领域内正负分差相互抵消的题数，抵消一对计两题。所有计数只涉及首次解码和计分。",
            "",
            "| 目标 | 读出 | 净差 G | 各领域绝对差之和 A | 判分不同 D | 跨领域抵消 | 领域内抵消 |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    out[3:3] = [
        "![首评和复跑的净差与各自独自答对的题数](figures/decode-agreement.png)",
        "",
        "图左每个点代表两组的净差，图右深色为四次均由该组独自答对的题，浅色加深色为首评中该组独自答对的题。左侧蓝条是仅混合通过，右侧绿条是仅串行通过。",
        "",
    ]
    pairs = table("paired-effects")
    for key, name in (("sft", "SFT"), ("rl", "GRPO")):
        for d in range(1, 5):
            rows = pick(pairs, objective=key, depth=d, mode="dev")
            cells = [one(rows, suite=k) for k in DEV[:3]]
            x = decompose([(int(z["win"]), int(z["loss"])) for z in cells])
            all_three = one(rows, suite="dev3")
            if x["disagreements"] != int(all_three["win"]) + int(all_three["loss"]) or x[
                "net"
            ] != int(all_three["win"]) - int(all_three["loss"]):
                raise ValueError("Totals differ across three domains")
            out.append(
                f"| {name} | {d} | {x['net']:+d} | {x['abs_by_domain']} | {x['disagreements']} | {x['across']} | {x['within']} |"
            )
    return out


def effective(r):
    n = int(r["n"])
    for num, key, m in (
        ("original_correct", "original", 1),
        ("four_correct", "accuracy", 4),
        ("same_content", "invariant", 1),
        ("all_correct", "always_correct", 1),
    ):
        if not 0 <= int(r[num]) <= m * n or abs(100 * int(r[num]) / (m * n) - float(r[key])) > 1e-7:
            raise ValueError("Rotation score and numerator differ")
    if int(r["all_correct"]) > min(int(r["same_content"]), int(r["original_correct"])):
        raise ValueError("Unexpected rotation consistency")
    return n


def arc_line(r, name):
    if effective(r) != 293:
        raise ValueError("Wrong number of original questions")
    return (
        f"| {name} | {pct(r['original'])} | {pct(r['accuracy'])} | {pct(r['choose_D'])} | "
        f"{pct(r['wrong_D'])} | {r['same_content']} | {r['all_correct']} |"
    )


def arc_tables():
    status, rows, changes, restored = (
        table(k) for k in ("arc-check", "arc-rotation", "arc-time", "arc-recovery")
    )
    if [len(z) for z in (status, rows, changes, restored)] != [52, 104, 384, 16]:
        raise ValueError("Missing ARC evidence")
    lines = [
        "![三轮与四轮的正确率、非 D 金标时选 D 的比例和同一内容一致率](figures/arc-order.png)",
        "",
        "### 297 题原始选项变化",
        "",
        "表中使用首评。改选为从 64 步到 128 步选择的字母发生变化，含错到错。失去为答对变答错，恢复为这些题在 192 步重新答对。回选表示所有改选题里有多少在终点回到第 64 步选择的字母。",
        "",
        "| 轨迹 | 读出 | 改选 | 转到 D | 离开 D | 失去 | 失去且选 D | 新增 | 恢复 | 回选 |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for arm in ARMS:
        for d in range(1, 5):
            r = one(restored, arm=arm, depth=d)
            lines.append(
                f"| {METHODS[arm]} | {d} | "
                + " | ".join(
                    r[k]
                    for k in (
                        "changed",
                        "to_D",
                        "from_D",
                        "lost",
                        "lost_to_D",
                        "gained",
                        "recovered",
                        "reverted",
                    )
                )
                + " |"
            )
    diff = [sum(int(x["changed"]) for x in pick(status, depth=d)) for d in range(1, 5)]
    tokens = sum(int(x["prompt_tokens"]) for x in status)
    elapsed = sum(float(x["seconds"]) for x in status)
    lines.extend(
        [
            "",
            "### 293 题的四序比较",
            "",
            f"原序 297 题的重新解码相对首评，1–4 轮的字母选择分别有 {'、'.join(map(str, diff))} 处不同，各深度分母为 3,861。下面的原序列使用本次核验重新解码的四选题。全套核验含原序和轮换，共处理 {tokens:,} 个输入 token，生成 61,152 个 token，面板解码合计 {elapsed:,.1f} 秒。单步只生成一个字母。",
            "",
            "前四列指标以百分数表示。原序准确率分母为 293，四序均分和选 D 比例分母为 1,172。金标非 D 的版本共 879 个。末两列分母为 293 题。",
        ]
    )
    for d in (3, 4):
        lines.extend(
            [
                "",
                f"#### {d} 轮读出",
                "",
                "| 状态 | 原序 | 四序均分 | 选 D | 金标非 D 时选 D | 四次同一内容 | 四次都对 |",
                "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        lines.append(arc_line(one(rows, depth=d, subset="all", point="start"), "共同起点"))
        for arm in ARMS:
            for t in (64, 128, 192):
                r = one(rows, depth=d, subset="all", point=f"{arm}-{t:03d}")
                lines.append(arc_line(r, f"{METHODS[arm]} · {t}"))
    lines.extend(
        [
            "",
            "### 串行 SFT 的两个相邻窗口",
            "",
            "每个数为窗口末减窗口初的百分点变化，括号内为 95% 逐题配对区间。四序全样本 293 题。文本规则剔除 1 题后保留 292 题。下表只展示最初引出核查的轨迹，其余轨迹与读出的变化量和区间一并提供。",
            "",
            "| 读出 | 步数 | 四序均分 | 金标非 D 时选 D | 四次同一内容 | 筛查后四序均分 |",
            "| ---: | --- | ---: | ---: | ---: | ---: |",
        ]
    )
    for d in (3, 4):
        for t in (64, 128):
            cells = []
            for key, view in [
                ("accuracy", "all"),
                ("wrong_D", "all"),
                ("invariant", "all"),
                ("accuracy", "screened"),
            ]:
                r = one(changes, arm="seq-sft", depth=d, subset=view, start=t, metric=key)
                if int(r["n"]) != (293 if view == "all" else 292):
                    raise ValueError("Wrong ARC subset")
                cells.append(f"{signed(r['diff'])} {bounds(r)}")
            lines.append(f"| {d} | {t}→{t + 64} | " + " | ".join(cells) + " |")
    lines.extend(
        [
            "",
            "[四个深度的全部轮换结果](tables/arc-rotation.csv) · [成对变化](tables/arc-time.csv) · [原序恢复](tables/arc-recovery.csv) · [首评与复跑](tables/arc-check.csv)",
        ]
    )
    return lines


def fixed_line(name, x):
    a, b, c, d, raw, now, change = (
        float(x[k])
        for k in (
            "primary_first",
            "primary_second",
            "first",
            "second",
            "primary_gap",
            "diff",
            "gap_change",
        )
    )
    if max(abs(a - b - raw), abs(c - d - now), abs(now - raw - change)) > 1e-7:
        raise ValueError("Fixed and initial contrasts do not agree")
    return (
        f"| {name} | {pct(a)} | {pct(b)} | {signed(raw)} | {pct(c)} | {pct(d)} | "
        f"{signed(now)} | {bounds(x)} | {signed(change)} |"
    )


def fixed_tables():
    from .publish import NAMES, BENCH

    data, gaps = table("fixed-decode"), table("fixed-effects")
    if len(data) != 107 or len(gaps) != 78:
        raise ValueError("Missing fixed results")
    lines = [
        "![终点顺序分差在两种解码设置下的变化](figures/fixed-gaps.png)",
        "",
        "两种设置使用同一批问题。图中实心圆为首评，空心方块为固定归约设置的另一次生成。蓝底为开发集。计算区间时按题重采样，每次一起抽取两种调度和两次解码的四份结果。[同题分差变化和区间](tables/fixed-pairs.csv)只列汇总。区间不能估计配置间的普遍变异。",
        "",
        "### 与首次解码的逐题比较",
        "",
        "主分数变化按通过或失败统计。两列差异数都以回答为单位。耗时是各评测面板的生成和判分秒数之和，不含初始化、重复核验、训练及空闲时间。",
        "",
        "| 面板 | 回答数 | token 序列不同 | 主分数不同 | 新增通过 | 不再通过 | 生成 token | 生成秒数 | 判分秒数 |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for mode, label, n in (("dev", "开发", 7605), ("external", "外部", 83240)):
        part = pick(data, mode=mode)
        totals = [
            sum(int(r[k]) for r in part)
            for k in ("n", "tokens_changed", "scores_changed", "gained", "lost", "tokens")
        ]
        if totals[0] != n or totals[2] != totals[3] + totals[4]:
            raise ValueError("Different panel coverage")
        seconds = [sum(float(r[k]) for r in part) for k in ("generate_s", "judge_s")]
        values = [f"{v:,}" for v in totals] + [f"{s:,.1f}" for s in seconds]
        lines.append(f"| {label} | " + " | ".join(values) + " |")
    controls = [int(x["control_match"]) for x in data if x["control_match"]]
    if len(controls) != 3:
        raise ValueError("Missing direct probes")
    lines.extend(
        [
            "",
            f"串行 GRPO 第 128 步的数学和 ARC，以及混合 GRPO 第 128 步的 ARC，共 3 组输出摘要。其中 {sum(controls)} 组与两个独立全 1024 控制进程的摘要一致。",
            "",
            "下表各组均使用四轮读出。分数为百分比，分差为串行减混合，末列为固定设置的分差减首评分差。区间在固定解码结果内按题配对，与首评重采样方式相同，未纳入解码或重新训练的变异。",
        ]
    )
    for objective, title in (("sft", "SFT"), ("rl", "GRPO")):
        lines.extend(
            [
                "",
                "### " + title,
                "",
                "| 评测 | 首评串行 | 首评混合 | 首评差 | 固定串行 | 固定混合 | 固定差 | 固定差 95% 区间 | 差值变化 |",
                "| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: |",
            ]
        )
        for t in (64, 128, 192):
            for k in ("dev3", *DEV):
                lines.append(
                    fixed_line(
                        f"{t} 步 · {NAMES[k]} 开发",
                        one(gaps, mode="dev", step=t, objective=objective, suite=k),
                    )
                )
        for k, name in BENCH.items():
            lines.append(
                fixed_line(name, one(gaps, mode="external", step=192, objective=objective, suite=k))
            )
    lines.extend(
        [
            "",
            "[全部面板核验、得分与生成成本](tables/fixed-decode.csv) · [分差、配对区间及两目标间的变化](tables/fixed-effects.csv)",
        ]
    )
    return lines


def append(stem, lines):
    marker = "## 数值结果"
    intro = (ROOT / (stem + ".md")).read_text().split("\n" + marker + "\n")[0]
    save(stem, intro.rstrip() + "\n\n" + marker + "\n\n" + "\n".join(lines) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--complete", action="store_true")
    p.add_argument("--fixed", action="store_true")
    args = p.parse_args()
    if args.fixed:
        append("fixed-decode", fixed_tables())
    if args.complete or not args.fixed:
        append("decode-check", repeats(args.complete))
        if args.complete:
            append("arc-check", arc_tables())
