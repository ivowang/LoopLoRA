"""Summarize reviewed raw probes, including failures. No new training, selection or generation."""
from experiments.working_memory.report import BENCH_LABEL, NAMES, table
from looplora import run
from . import runner, validation
from .acceptance import eos_ids
from .probe import LENGTH
from .protocol import ROOT, MODELS, BENCHES, digest, read
from .report import LABEL, OUTPUT


def counts(rows, eos):
    points, active = [], []
    for row in rows:
        if any(len(row[k]) != LENGTH for k in ("tokens","top","gaps")):
            raise ValueError("All fixed-length positions are required.")
        ended = False
        for token, rank, gap in zip(row["tokens"], row["top"], row["gaps"], strict=True):
            if not ended and token not in rank:
                raise ValueError("Top-ten comparison failed.")
            pair = (int(rank[0] == token), gap, int(token in rank))
            points.append(pair)
            if not ended:
                active.append(pair)
            ended |= token in eos
    result = {"after_eos":len(points)-len(active)}
    for k, values in (("all",points),("through_eos",active)):
        result[k+"_n"] = len(values)
        result[k+"_hit"] = sum(x for x,_,_ in values)
        result[k+"_max"] = max(y for _,y,_ in values)
        result[k+"_top10"] = sum(z for _,_,z in values)
    return result


def collect(arms=validation.PROTECTED_WAVE):
    runner.admit(arms)
    raw = validation.preflight(arms)
    review_file = ROOT / "preflight/reviews.json"
    reviews = read(review_file) if review_file.is_file() else {}
    evidence, listed = {}, {}
    for model in MODELS:
        eos = eos_ids(model)
        for bench in BENCHES:
            base = ROOT / "preflight" / model / bench
            pair = f"{model}-{bench}"
            group = raw[pair]
            result = dict(fit=group["fit"], eos=sorted(eos), cases={})
            if model == "ouro":
                result["math"] = runner.verify_strict(base/"fit.json")
            for arm in arms:
                entry = group["cases"][arm].copy()
                folder = base / arm
                training = read(folder/"training.json")
                entry["training"] = digest(training)
                if model == "ouro":
                    entry["math"] = runner.verify_strict(folder/"training.json")
                entry["replay"] = [training["stages"][str(i)]["replay"] for i in (2,3)]
                report = read(folder/"probe.json")
                entry["raw_passed"] = report["passed"]
                entry["count"] = {m:counts(rows,eos) for m,rows in report["records"].items()}
                for k,c in entry["count"].items():
                    s = entry["reads"][k]
                    if (c["all_hit"],c["all_n"],c["all_max"],c["all_top10"]) != (s["top1"],s["n"],s["max_gap"],s["top10"]):
                        raise ValueError("Raw position statistics changed.")
                checks = entry["verification"]
                for key, name in (("gap","gap-check"),("layer","layer-probe"),("batch","batch-check")):
                    if key in checks:
                        rec = read(folder/f"{name}.json")
                        if digest(rec) != checks[key]:
                            raise ValueError("Inconsistent reviewed artifact.")
                        entry[key] = rec
                if checks["alerts"]:
                    key = f"{pair}-{arm}"
                    listed[key] = reviews[key]
                result["cases"][arm] = entry
            evidence[pair] = result
    return dict(preflight_sha256=digest(raw), cases=evidence, reviews=listed)


def publish(body):
    OUTPUT.mkdir(exist_ok=True,parents=True)
    run.write_json(OUTPUT/"preflight.json",body)
    fit_rows, replay_rows, probes, layers, risks = [], [], [], [], []
    for model in MODELS:
        for bench in BENCHES:
            label = f"{NAMES[model]} {BENCH_LABEL[bench]}"
            item = body["cases"][f"{model}-{bench}"]
            for task, fit in item["fit"]["cases"].items():
                a, b = fit["native-lora"], fit["lag"]
                def ends(v):
                    return f'{v["losses"][0]:.5g} → {v["losses"][-1]:.5g}'
                repeat = b.get("replay",{})
                fit_rows.append([label,task,", ".join(map(str,b["lengths"])),ends(a),ends(b),
                                 f'{b["first_step_norm"]/a["first_step_norm"]:.4f}',
                                 f'{repeat["relative_gradient_error"]:.2g}' if repeat else "—"])
            for arm, entry in item["cases"].items():
                name = LABEL[arm]
                review = entry["verification"]
                text = ", ".join(review["alerts"]) or "无"
                replay_rows.append([label,name,*[s["tensors"] for s in entry["replay"]],
                                    "一致" if entry["singleton"] else "有差异",text])
                for mode, c in entry["count"].items():
                    probes.append([label,name,mode,f'{c["all_hit"]}/{c["all_n"]}',
                                   f'{c["all_top10"]}/{c["all_n"]}',f'{c["all_max"]:.5f}',c["after_eos"],
                                   f'{c["through_eos_hit"]}/{c["through_eos_n"]}',
                                   f'{c["through_eos_top10"]}/{c["through_eos_n"]}',
                                   f'{c["through_eos_max"]:.5f}'])
                if "layer" in entry:
                    values = entry["layer"]["metrics"]
                    layers.append([label,values["zero"]["checks"], f'{entry["cosine"]:.4f}',
                                   f'{values["stress"]["rank_cosine"]:.4f}',
                                   *[f'{values[k]["response"]:.4f}' for k in ("nonzero","stress","trained")],
                                   *[f'{min(v[k] for v in values.values()):.4f}' for k in ("input_min","z","worst")]])
                if review["alerts"]:
                    approval = body["reviews"][f"{model}-{bench}-{arm}"]
                    risks.append(f'**{label} · {name}（{text}）**　{approval["finding"]}')
    sections = [
        "# 启动前的真实网络检查",
        "[运行协议](../README.md) · [原始汇总、补证和审查记录](preflight.json)",
        "两种底座分别使用原生终轮。短训与以下推理核验只用训练来源、标定来源和开发调参题。"
        "正式训练重新初始化，不继承短训权重。Ouro 训练采用严格确定性，Inkling 沿用原始设置。",
        "## 拟合和重算",
        "每组在固定批上运行 32 步。表中位移比为 Lag 与原生 LoRA 第一次参数位移范数之比。"
        "仅短批另测重算梯度，Ouro 对照关闭所有循环层重算，Inkling 只关闭物理第 6 层的重算（从零计）。",
        table(["设置","任务","长度","LoRA 初末 CE","Lag 初末 CE","位移比","梯度相对误差"],fit_rows,left=2),
        "## 两次独立恢复",
        "每段 32 条样本、1 遍，在第 2 和第 3 段分别新建训练器从上一段恢复，"
        "与连续训练比较批次、损失和所有持久张量。下列两列为逐位相等的张量数。"
        "第 3、1、3 段换权回放一致。同一提示在单题与混批间的比较另列。",
        table(["设置","处理","第 2 段","第 3 段","单题与混批","原始告警"],replay_rows,left=2),
        "## vLLM 生成与原生端同前缀读出",
        "每个任务取 8 个调参提示，每题强制生成 8 个 token。所有位置均计入原始检查。"
        "同选表示两端首选相同，最大差为原生端首选与服务端选词的 logit 差。"
        "前十命中以原生端排名为准。另按模型配置中的 EOS 统计截至第一个 EOS（含）的前缀。"
        "post_eos_top10 为看到原始失败后追加的例外审查，要求同一请求在正常重放时已按 EOS 停止。全部位置和原始失败均保留。",
        table(["设置","处理","条件","全部同选","全部前十","最大差","EOS 后位置","截至 EOS 同选","截至 EOS 前十","最大差"],probes,left=3),
        "## 跨轮读写和双端响应",
        "独立 Lag 各用零增量、固定弱干预、双输出因子放大 8 倍、短训四种条件。"
        "首列计数为每一引擎在每种条件下检查的投影位置。原始弱秩使用实时生成，其余列来自共同后缀。"
        "连续响应是每条请求按词表中心化后展平的全局余弦，分层最小值在给定投影和轮次上跨请求计算。"
        "弱、强和短训的逐题读出仍可能有分歧。",
        table(["设置","每端检查","原始弱秩","强秩","弱响应","强响应","短训响应","输入最低","z 全局最低","z 分层最低"],
              layers),
        "## 保留的告警与独立复核",
        "rank 为弱干预的首位置倒数排名变化，gap 为生成位置原生读出的首选间隔，batch 为混批与单题的首选差异。"
        "补证用于核对实现与数值影响，原始失败标记和所有比较位置保留。正式结果对应固定的 vLLM 实现和组批方式。",
        *risks]
    (OUTPUT/"preflight.md").write_text("\n\n".join(sections)+"\n")


if __name__ == "__main__":
    publish(collect())
