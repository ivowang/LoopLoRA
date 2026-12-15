"""Render the complete matrices and paired summaries as reviewable Markdown."""

from .analysis import OLD
from .common import DEPTHS, STAGES, TASKS

LABELS = {"3-2": "3 − 2", "4-3": "4 − 3", "4-2": "4 − 2"}
KEYS = ("forgetting", "immediate", "average", "acquisition", "bwt", "forward_transfer")
SCORE_NAMES = ["F", "即时 I", "最终 A", "净习得 G", "BWT", "FWT"]


def fmt(x, places=2, signed=False):
    if x is None:
        return "—"
    return format(x, ("+" if signed else "")+f".{places}f")


def pm(item, places=2):
    return f'{fmt(item["mean"], places)} ± {fmt(item["sd"], places)}'


def grid(header, rows):
    def line(cells):
        return "| " + " | ".join(map(str, cells)) + " |"
    return "\n".join([line(header), line(["---"]+["---:"]*(len(header)-1)), *map(line, rows)])


def seed_text(r, cube):
    depths, contrasts = r["depths"], r["contrasts"]
    seed = r["seed"]
    direction = "满足" if r["strictly_increasing"] else "未满足"
    sections = [
        f"# Ouro-1.4B 全参数 SFT · 训练种子 {seed}",
        f"训练和推理使用相同深度，共用学习率 {r['lr']:g}。该次运行**{direction}** F(2) < F(3) < F(4)。"
        "判定依据是前九项任务合计 3,600 道题的整数净损失，保留所有零分和负值。",
        "## 主要比较",
        "F = −BWT。即时与最终得分以百分数计，差值以百分点计。即时 I 和最终 A 覆盖十项任务。"
        "G 为刚学完相对学习前的平均增益，FWT 为后九项在学习前相对冻结模型的平均增益。",
        grid(["深度", *SCORE_NAMES, "冻结均分"], [
            [d, *(fmt(depths[d]["metrics"][k]) for k in KEYS+("frozen_average",))] for d in DEPTHS]),
        grid(["深度差", "净少答对的题数差", "ΔF", "上升 / 持平 / 下降任务数", "删去任一旧任务的 ΔF 范围"], [
            [LABELS[k], f'{x["net_lost_delta"]:+d}', fmt(x["delta"], 3, True),
             f'{x["positive_tasks"]} / {9-x["positive_tasks"]-x["negative_tasks"]} / {x["negative_tasks"]}',
             f'{min(x["leave_one_out"].values()):+.3f} 到 {max(x["leave_one_out"].values()):+.3f}']
            for k, x in contrasts.items()]),
        "## 旧任务的逐题变化",
        "以下只取前九项。净损失为答对转错题数减去答错转对题数。相对遗忘把净损失除以即时答对总数。"
        "转错率把答对转错数除以同一分母。格式无效率和触及上限的比例仅在转错题上统计，两项可能重叠。",
        grid(["深度", "即时正确", "最终正确", "对转错", "错转对", "净损失", "相对遗忘 %", "转错率 %"], [
            [d, *[x[k] for k in ("immediate", "final", "lost", "gained", "net_lost")],
             fmt(x["relative"]), fmt(x["lost_pct"])] for d in DEPTHS for x in [depths[d]["old"]]]),
        grid(["深度", "即时格式有效 %", "最终格式有效 %", "转错中格式无效 %", "转错中触顶 %", "ΔNLL"], [
            [d, *(fmt(x[k]) for k in ("valid_immediate", "valid_final", "lost_invalid_pct", "lost_capped_pct")),
             fmt(x["delta_nll"], 4, True)] for d in DEPTHS for x in [depths[d]["old"]]]),
        "ΔNLL 取每项任务最终减即时的参考答案平均负对数似然，再在九项任务间平均。单位为 nat/token，"
        "按真实前缀计算，包含 EOS。多解题仅衡量指定参考答案的概率。",
        "## 共同答对的旧题",
        "按题 ID 对齐三个深度。共同答对指各自在学完该任务时都正确。共同新答对还要求三组在学习该任务前都答错。"
        "表中比例为最终转错率。宏平均等权对待有共同题的任务，按题汇总会提高大子集的权重。"
        "这些结果只描述入选题目，空集显示为破折号。",
        grid(["子集", "题数", "非空任务", "深度", "转错题数", "按题 %", "宏平均 %"], [
            [label, p["count"], p["nonempty"], d, s["lost"], fmt(s["micro"]), fmt(s["macro"])]
            for key, label in (("common", "共同答对"), ("common_new", "共同新答对"))
            for p in [r[key]] for d, s in p["scores"].items()]),
        grid(["任务", "共同答对", "d=2 转错 %", "d=3 转错 %", "d=4 转错 %"], [
            [task, x["count"], *(fmt(x["scores"][d]["lost_pct"]) for d in DEPTHS)]
            for task, x in r["common"]["by_task"].items()]),
        "## 逐任务遗忘量与阶段轨迹",
        grid(["旧任务", "F₂", "F₃", "F₄", "F₄ − F₂"], [
            [task, *(fmt(depths[d]["per_task"][task]["forgetting"]) for d in DEPTHS),
             fmt(contrasts["4-2"]["task_differences"][task], signed=True)] for task in OLD]),
        "第 k 行比较前 k−1 项各自学完时与第 k 阶段末的均分。每行覆盖的旧任务集合不同。",
        grid(["已学任务数", "F₂", "F₃", "F₄"], [
            [k, *(fmt(depths[d]["trajectory"][k]["forgetting"]) for d in DEPTHS)] for k in range(2, 11)]),
        "## 完整 pass@1 矩阵",
        "列为任务编号。第 0 行为冻结参照，粗体为即时得分。每格由 400 道固定测试题得到。",
        " · ".join(f"{i} {t}" for i, t in enumerate(TASKS, 1))]
    for d in DEPTHS:
        matrix = []
        for i in STAGES:
            row = [i]
            for k, t in enumerate(TASKS, 1):
                score = fmt(100*cube[d][i][t].stats["score"])
                row.append(f"**{score}**" if k == i else score)
            matrix.append(row)
        sections.extend((f"### 深度 {d}", grid(["阶段", *range(1, 11)], matrix)))
    sections.extend([
        "## 核验与文件",
        grid(["深度", "更新", "样本暴露", "监督 token", "含填充 token", "裁剪步数", "训练峰值 GiB"], [
            [d, x["updates"], x["example_exposures"], x["tokens"], x["padded_tokens"],
             x["clipped_steps"], fmt(x["peak_bytes"]/2**30)] for d, x in r["training"].items()]),
        "每个深度的 11 个阶段均有完整测试记录。每阶段 4,000 条生成和 71,306 个参考 token。"
        "本种子合计 132,000 条生成。训练峰值取 PyTorch 分配的显存峰值。",
        "[逐阶段原始数字](matrix.csv) · [逐任务变化](tasks.csv) · [遗忘轨迹](trajectory.csv) · "
        "[训练记录](training.csv) · [指标 JSON](summary.json) · [逐题及逐步记录](records.zip) · "
        "[权重核验](checkpoints.json) · [文件摘要](sha256.json)"])
    return "\n\n".join(sections)+"\n"


def aggregate_text(a, results):
    scores = a["depths"]
    seed11 = results[0]
    metrics = [fmt(seed11["depths"][d]["metrics"]["forgetting"]) for d in DEPTHS]
    diffs = a["contrasts"]
    endpoint = diffs["4-2"]
    changes = endpoint["paired_changes"]
    omissions = endpoint["leave_two_out"]
    lowest = min(omissions, key=lambda x: x["mean"])
    stage_means = a["trajectory"]
    highest = sum(all(x["means"][4] > x["means"][d] for d in (2, 3)) for x in stage_means.values())
    change_labels = (("immediate", "旧题即时正确率"), ("final", "旧题最终正确率"),
                     ("relative", "相对遗忘"), ("common_micro", "共同题转错率，逐题等权"),
                     ("common_macro", "共同题转错率，非空任务等权"), ("delta_nll", "ΔNLL"))
    main_status = "严格递增" if seed11["strictly_increasing"] else "未严格递增"
    average_status = "严格递增" if a["increasing_mean"] else "未严格递增"
    frozen = "一致" if all(a["frozen_identical"].values()) else "存在差异，详见 JSON"
    sections = [
        "# 增加循环深度后，Ouro 对旧任务的遗忘如何变化？",
        f"在 CRG 固定任务顺序下，d=2、3、4 的平均遗忘量为 "
        f"**{'、'.join(fmt(scores[d]['forgetting']['mean']) for d in DEPTHS)}** 个百分点。"
        f"有 **{endpoint['positive']} / 3** 个种子满足 F(4) > F(2)，平均配对差为 "
        f"**{endpoint['mean']:+.2f}** 个百分点。只有 **{a['increasing_count']} / 3** 个种子满足 "
        f"F(2) < F(3) < F(4)。三次均值{average_status}。",
        f"主实验种子 11 的三个深度依次遗忘 {'、'.join(metrics)} 个百分点，{main_status}。"
        "种子 22 和 33 使用相同配方，独立改变训练样本顺序。",
        "![旧任务遗忘、即时与最终成绩、共同答对题的转错率](depth.png)",
        "左图和右图逐种子连线。左图 d=4 处种子 22 和 33 的点几乎重合。"
        "中图只取前九项，点为三个种子的均值，误差线为最小值到最大值。"
        "右图按各自学完时三组都答对的题计算转错率。",
        "[矢量图](depth.pdf) · [按阶段与任务拆解](diagnostics.png) · [拆解矢量图](diagnostics.pdf) · "
        "[完整数字](summary.json) · [输出诊断](matrix/summary.md) · [实验设计和复现](../README.md)",
        "## 主结果与洗牌重复",
        "F = −BWT，以百分点计。前九项任务分别比较学完当时与学完第十项后的 pass@1，等权平均。"
        "F 为正表示出现净遗忘，越大表示下降越多。三次训练的任务排序和题目完全相同，只有训练阶段种子变化。",
        grid(["种子", "F₂", "F₃", "F₄", "F₃ − F₂", "F₄ − F₃", "F₄ − F₂", "严格递增"], [
            [f'[{r["seed"]}](seed{r["seed"]}/summary.md)',
             *(fmt(r["depths"][d]["metrics"]["forgetting"], 3) for d in DEPTHS),
             *(fmt(r["contrasts"][k]["delta"], 3, True) for k in LABELS),
             "是" if r["strictly_increasing"] else "否"] for r in results]),
        grid(["深度差", "配对 ΔF 均值 ± 标准差", "ΔF > 0 的次数", "去掉单个任务后三次平均 ΔF 范围"], [
            [LABELS[k], pm(x, 3), f'{x["positive"]} / 3',
             f'{min(x["leave_one_out"].values()):+.3f} 到 {max(x["leave_one_out"].values()):+.3f}']
            for k, x in diffs.items()]),
        "所有差值先在同一种子内用未舍入的整数正确数计算。± 为三个洗牌种子之间的样本标准差。"
        "去掉单个任务后的范围衡量各项对结果的影响。两者都不能作为跨模型或跨任务顺序的置信区间。",
        "## 学会了多少，最后保留了多少",
        "十项任务的即时 I 与最终 A 以百分数计，其他分差以百分点计。G 比较学习前后，"
        "FWT 比较后九项学习前与冻结底座。A = I − 0.9 F。",
        grid(["深度", *SCORE_NAMES], [[d, *(pm(scores[d][k]) for k in KEYS)] for d in DEPTHS]),
        "下表只取前九项。相对遗忘用净损失除以即时正确总数。共同转错率取三组刚学完时都答对的试题，"
        "计算最终答错的比例，按题汇总。各次重复的共同题集合可以不同。ΔNLL 为最终减即时的参考答案 NLL，"
        "以 nat/token 计，在任务内按目标 token 加权，在任务间等权。",
        grid(["深度", "旧题即时 %", "旧题最终 %", "相对遗忘 %", "共同转错 %", "ΔNLL"], [
            [d, *(pm(scores[d][k]) for k in ("immediate_pct", "final_pct", "relative", "common_micro")),
             pm(scores[d]["delta_nll"], 4)] for d in DEPTHS]),
        grid(["种子", "共同题数 / 3,600", "非空任务 / 9", "d=2 转错 %", "d=3 转错 %", "d=4 转错 %"], [
            [r["seed"], c["count"], c["nonempty"], *(fmt(c["scores"][d]["micro"]) for d in DEPTHS)]
            for r in results for c in [r["common"]]]),
        "## 为什么 d=4 与 d=2 的遗忘量不同",
        "同一批旧题上，ΔF 等于即时正确率差减去最终正确率差。按 d=4 减 d=2 计算，"
        f"三次平均为 **{changes['immediate']['mean']:+.3f} − ({changes['final']['mean']:+.3f}) "
        f"= {endpoint['mean']:+.3f}** 个百分点。逐项差值先用原始题数计算。"
        "遗忘量较大可以和较高的即时正确率同时出现，不能由此推断最终成绩更差。",
        "下表均为 d=4 减 d=2，除 ΔNLL 外均以百分点计。逐题等权反映共同答对题中有多少转错，"
        "按任务等权时，只有少量共同题的任务与有几百道共同题的任务权重相同。两种口径都只覆盖所选子集。",
        grid(["指标", "种子 11", "种子 22", "种子 33", "配对差均值 ± 标准差"], [
            [label, *(fmt(v, digits, True) for v in changes[key]["values"]), pm(changes[key], digits)]
            for key, label in change_labels for digits in [4 if key == "delta_nll" else 3]]),
        "## 遗忘怎样随训练进度变化",
        "![前九项遗忘的时间变化与末阶段任务拆解](diagnostics.png)",
        f"学完第 k 项后只统计前 k−1 项。三个种子的平均 F 在 {highest} / {len(stage_means)} 个阶段以 d=4 最高。"
        "各阶段的旧题范围不断变化，且沿用同一条训练轨迹，不能把阶段当作独立重复。",
        grid(["阶段 k", "刚学完的任务", "旧题数", "平均 F₂", "平均 F₃", "平均 F₄", "F₄ > F₂ 的次数"], [
            [k, TASKS[k-1], x["count"], *(fmt(x["means"][d]) for d in DEPTHS), f'{x["positive"]["4-2"]} / 3']
            for k, x in stage_means.items()]),
        "## 各项任务的影响",
        "下表为三次训练的平均遗忘量及深度差，单位为百分点。最后一项任务 ab 没有后续学习阶段。",
        grid(["旧任务", "F₂", "F₃", "F₄", "F₃ − F₂", "F₄ − F₃", "F₄ − F₂"], [
            [t, *(fmt(sum(r["depths"][d]["per_task"][t]["forgetting"] for r in results)/3) for d in DEPTHS),
             *(fmt(diffs[k]["by_task"][t]["mean"], signed=True) for k in LABELS)] for t in OLD]),
        "**事后敏感性分析**。逐一枚举九项旧任务中任意两项，仅在汇总时去掉这两项。"
        f"在 {len(omissions)} 种组合中，有 {sum(x['mean'] > 0 for x in omissions)} 种的三次平均 F(4) − F(2) 仍为正。"
        f"去掉 {' 和 '.join(lowest['omitted'])} 时差值最小，为 {lowest['mean']:+.3f} 个百分点。"
        "训练顺序和试题预测均未改变。全部组合见 [summary.json](summary.json) 的 leave_two_out。",
        "另见[输出诊断](matrix/summary.md)。矩阵旋转题中，只生成正确首行便停止的现象随种子而变，"
        "未观察到稳定的逐深度上升。严格判分下的转错既包括格式无效，也包括格式正确但内容错误。",
        "## 解释范围",
        f"三组从同一底座开始，按开发成绩选用共同学习率 {a['lr']:g}。每条轨迹全参数微调 3,000 步，"
        f"监督量 865,647 个 token。共记录 396,000 条生成。每个深度的冻结预测和逐题 NLL 跨种子{frozen}。",
        "保持训练步数和目标 token 数一致时，计算量仍随循环深度上升。三组同时改变训练深度和推理深度，"
        "原生配置为四轮。该实验只能描述这份权重、这套 CRG 顺序和当前配方下的深度效应。"
        "没有独立层的等算力对照，不能仅凭这三组结果归因于权重共享。"]
    return "\n\n".join(sections)+"\n"
