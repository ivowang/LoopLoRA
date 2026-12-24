"""Paired two-factor analysis of the archived SD-LoRA checkpoints on tuning prompts."""
import math
from statistics import fmean
from types import SimpleNamespace

import numpy as np

from experiments.working_memory.report import BENCH_LABEL, NAMES, csv_file, table
from looplora import run
from looplora.backends import model_snapshot
from .protocol import BENCHES, HERE, MODELS, digest, read
from . import sd_intervention as sd

OUTPUT = HERE / "report"
FIELDS = ("net", "old", "new", "restore", "disable", "interaction")
NAMES_ZH = ("段末−入口", "旧幅度贡献", "新方向贡献", "仅恢复旧幅度", "仅关闭新方向", "交互")


def effects(scores):
    if set(scores) != set(sd.CELLS) or not all(map(math.isfinite, scores.values())):
        raise ValueError("Four finite cell means are required.")
    a, b, c, d = (scores[k] for k in sd.CELLS)
    old = ((b-a) + (d-c)) / 2
    new = ((c-a) + (d-b)) / 2
    if not math.isclose(old+new, d-a, abs_tol=1e-10, rel_tol=0):
        raise ValueError("Factor contributions do not reconstruct the score change.")
    return dict(net=d-a, old=old, new=new, restore=c-d, disable=b-d, interaction=(c-d)-(a-b))


def aggregate_series(series, draws=sd.DRAWS):
    """Bootstrap each underlying question once, then reuse it at each switch where it appears."""
    if not series or any(not row for row in series):
        raise ValueError("Missing switching evaluations.")
    tasks, combined = {}, {}
    for row in series:
        for task, (ids, values) in row.items():
            if (len(set(ids)) != len(ids) or not len(ids) or values.ndim != 2 or len(values) != len(ids)
                    or not np.isfinite(values).all() or list(ids) != tasks.setdefault(task, list(ids))):
                raise ValueError("Inconsistent repeated prompts.")
            if task in combined and combined[task].shape != values.shape:
                raise ValueError("Different observation keys.")
            combined[task] = combined.get(task, 0.) + values / (len(series)*len(row))
    point, samples = 0., 0.
    for task, values in combined.items():
        rng = np.random.default_rng(int(digest([11, task])[:16], 16))
        n = len(values)
        point += values.mean(0)
        samples += rng.multinomial(n, np.full(n, 1/n), size=draws) @ values / n
    return np.column_stack((point, np.quantile(samples, [.025, .975], axis=0).T))


def regrade(task, target, item):
    if (item["id"] != target["id"] or set(item["generation"]) != set(sd.CELLS)
            or set(item["cells"]) != set(sd.CELLS)):
        raise ValueError("Missing SD-LoRA question or intervention.")
    for name in sd.CELLS:
        output, result = item["generation"][name], item["cells"][name]
        expected = sd.grade(task, target, output["prediction"], output["finish_reason"])
        if (set(result) != set(expected) | {"nll", "kl", "nll_first", "kl_first"}
                or any(not math.isclose(result[key], value, rel_tol=0., abs_tol=1e-9)
                       for key, value in expected.items())
                or not all(math.isfinite(v) and v >= -1.e-10 for v in result.values())
                or len(output["token_ids"]) > run.EVAL_TOKENS[task]):
            raise ValueError("Invalid individual intervention result.")
    entry = item["cells"]["restored_off"]
    if (entry["kl"] or entry["kl_first"] or sd.paired(item["cells"]) != item["paired"]):
        raise ValueError("Different intervention reference or per-example contrast.")


def check_tokens(task, tokenizer, item, expected):
    if any(item[k] != v for k,v in expected.items()):
        raise ValueError("Changed tokenized input or reference answer.")
    for out in item["generation"].values():
        ids = out["token_ids"]
        if (not ids or len(ids) > run.EVAL_TOKENS[task]
                or (out["finish_reason"] == "length" and len(ids) != run.EVAL_TOKENS[task])
                or out["finish_reason"] not in ("stop","length")
                or out["prediction"] != tokenizer.decode(ids,skip_special_tokens=True,
                                                        clean_up_tokenization_spaces=False)):
            raise ValueError("Invalid output token sequence or stopping evidence.")


def _stats(cells, metric="score"):
    return effects({k:x[metric] for k,x in cells.items()})


def series_task(records):
    return [x["id"] for x in records], np.array([
        [_stats(x["cells"])[k] for k in FIELDS] for x in records])


def check_cells(estimate, reported):
    for label in sd.CELLS:
        for metric, value in estimate["cells"][label].items():
            if not math.isclose(value, reported["cells"][label][metric], abs_tol=1e-9, rel_tol=0.):
                raise ValueError("Different recomputed intervention macro average.")
    for name in sd.CONTRASTS:
        if not np.allclose(estimate["paired_score_ci95"][name], reported["paired_score_ci95"][name],
                           rtol=0., atol=1e-9):
            raise ValueError("Different conditional interval.")


def analyze(model, bench):
    from transformers import AutoTokenizer
    complete = sd.verify_case(model, bench)
    cfg, path, targets, _ = sd._inputs(model, bench)
    tok = AutoTokenizer.from_pretrained(str(model_snapshot(model,cfg.cache_dir)),trust_remote_code=model=="ouro",
                                        local_files_only=True)
    expected = sd.prepare(SimpleNamespace(tokenizer=tok,config=cfg),targets)
    series = {"old":[], "new":[]}
    rows, task_rows, aggregate, displays = [], [], [], {}
    for index in range(2, len(targets)+1):
        info = complete["stages"][str(index)]
        samples = read(path / f"stage-{index}.json")["rows"]
        positions = list(targets)[:index]
        new = positions[-1]
        if (new != info["task"] or info["generations"] != 4*info["entry_checked"]
                or info["folded_qv_sha256"]["entry"] != info["folded_qv_sha256"]["restored_off"]):
            raise ValueError("Question budget or initial SD-LoRA state changed.")
        base = dict(model=model, benchmark=bench, stage=index, task=new)
        for t in positions:
            for target, item, tokens in zip(targets[t], samples[t],expected[t].receipts, strict=True):
                check_tokens(t,tok,item,tokens)
                regrade(t, target, item)
            stats = info["tasks"][t]
            check_cells(sd.aggregate({t:[x["cells"] for x in samples[t]]}), stats)
            for cell in sd.CELLS:
                task_rows.append(base | dict(evaluated=t, subset="new" if t == new else "old", cell=cell,
                                             n=stats["count"]) | stats["cells"][cell])
        for part, group in (("old", positions[:-1]), ("new", [new])):
            stats = info[part]
            cells = stats["cells"]
            series[part].append({t:series_task(samples[t]) for t in group})
            check_cells(sd.aggregate({t:[x["cells"] for x in samples[t]] for t in group}), stats)
            points = {k:s["score"] for k,s in cells.items()}
            delta = effects(points)
            for k,n,sign in (("restore","restore_on",1), ("disable","enable_current",-1),
                             ("net","end_minus_entry",1), ("interaction","restore_x_enable",1)):
                if not math.isclose(delta[k], sign*stats["paired"][n]["score"], abs_tol=1e-9, rel_tol=0):
                    raise ValueError("Wrong polarity of a transition.")
            other = {f"{metric}_{name}":v[metric] for name,v in cells.items() for metric in ("kl","nll","at_limit")}
            row = base | dict(subset=part, n=stats["count"]) | points | delta | other
            for name in ("end_minus_entry", "restore_on", "enable_current", "restore_x_enable"):
                row[f"lo_{name}"],row[f"hi_{name}"] = stats["paired_score_ci95"][name]
            row["lo_disable"],row["hi_disable"] = -row["hi_enable_current"],-row["lo_enable_current"]
            rows.append(row)
    for part, data in series.items():
        estimates = aggregate_series(data)
        means = [r for r in rows if r["subset"] == part]
        if not np.allclose(estimates[:,0], [fmean(r[k] for r in means) for k in FIELDS], atol=1e-9, rtol=0):
            raise ValueError("Repeated-prompt estimator disagrees with switch means.")
        outcome = {name:dict(zip(("point","lower","upper"), vector, strict=True))
                   for name,vector in zip(FIELDS,estimates.tolist(), strict=True)}
        displays[part] = outcome
        for name, values in outcome.items():
            aggregate.append(dict(model=model, benchmark=bench, subset=part, effect=name) | values)
    lengths = {task:dict(n=len(group.receipts),
                        prompt=sum(e["prompt_truncated"] for e in group.receipts),
                        answer=sum(e["target_truncated"] for e in group.receipts))
               for task, group in expected.items()}
    return (dict(signature=complete["signature"], stages=complete["stage_sha256"], intervals=displays,
                 truncation=lengths,
                 n=complete["entry_checked"], generations=complete["generations"],
                 seconds=complete["switch_seconds"]), rows, task_rows, aggregate)


def formatted(item):
    return f"{item['point']:+.2f} [{item['lower']:+.2f}, {item['upper']:+.2f}]"


def publish(records, rows, task_rows, aggregate):
    OUTPUT.mkdir(exist_ok=True)
    run.write_json(OUTPUT/"sd-diagnostic.json", records)
    csv_file(OUTPUT/"sd-transitions.csv", rows)
    csv_file(OUTPUT/"sd-contrasts.csv", aggregate)
    columns = list(dict.fromkeys(k for r in task_rows for k in r))
    csv_file(OUTPUT/"sd-task-cells.csv", [{k:r.get(k,"") for k in columns} for r in task_rows])
    new = sum(r["n"] for r in records.values())
    n = sum(r["generations"] for r in records.values())
    if (len(rows), len(task_rows), n, new) != (64, 712, 44536, 11134):
        raise ValueError(f"Incomplete intervention coverage {len(rows)}, {len(task_rows)}, {n}, {new}.")
    chunks = ["# SD-LoRA 逐次切换干预",
              "[实验记录](../README.md) · [逐分界四格、KL 与 NLL](sd-transitions.csv) · "
              "[逐任务四格含格式诊断](sd-task-cells.csv) · [成对区间](sd-contrasts.csv) · [运行摘要](sd-diagnostic.json)",
              f"使用原始 SD-LoRA 的 36 个阶段检查点，覆盖 32 次切换。复验入口 {new:,} 次，四格共 {n:,} 次生成与"
              f" {n:,} 次同前缀答案评分。同一题在不同切换中重复出现。数据只来自调参片，不纳入正式测试分数。",
              "## 两因素和计分",
              "每次切换使用四套权重。A 保留入口旧幅度并关闭本次新方向，B 使用段末旧幅度并关闭新方向，"
              "C 恢复入口旧幅度并保留新方向，D 是实际段末。A 与独立加载的入口逐项核对权重摘要、生成 ID 和停止原因。"
              "旧方向本身固定，所有题均加载同一组权重。新方向含其段末幅度。",
              "计分单位为百分点。净变化为 D−A，单独恢复旧幅度为 C−D，单独关闭新方向为 B−D，"
              "交互为 (C−D)−(A−B)。为了区分两因素，分别按先改变幅度和先加入新方向两条路径做算术平均。"
              "旧幅度贡献为 [(B−A)+(D−C)]/2，新方向贡献为 [(C−A)+(D−B)]/2，两者精确相加为净变化。"
              "这是对已训练权重的事后分解。这里没有重新训练冻结旧幅度的模型。",
              "旧题在每次切换内先对每个旧任务等权，新题只含本次训练任务，然后对切换等权。跨切换指标描述平均一步变化，"
              "与整条轨迹的净遗忘定义不同。括号内为 2,000 次按任务内提示配对重抽的 95% 条件区间，"
              "同一提示在不同切换和不同干预使用同一抽样权重，固定种子 11 和训练轨迹。",
              "KL 为入口分布到各权重分布的全词表 KL，NLL 为参考答案负对数似然。四格对齐相同提示和参考答案前缀，"
              "教师强制只覆盖任务生成预算内的答案 token，不追加 EOS。先对答案 token 求均值，再按样本与任务平均，"
              "单位 nat/token。生成得分仍按原评测器对完整参考答案评分。下表按独立面板题目计数，重复出现不重复计入。",
              table(["设置","题数","截断提示","截断参考答案"], [
                  [name,*[sum(row[k] for row in record["truncation"].values()) for k in ("n","prompt","answer")]]
                  for name,record in records.items()])]
    for part, title in (("old","旧题"), ("new","新题")):
        chunks += [f"## {title}平均一步变化", table(["设置",*NAMES_ZH], [
            [name,*[formatted(record["intervals"][part][k]) for k in FIELDS]] for name,record in records.items()])]
    for name in records:
        r = [v for v in rows if f"{NAMES[v['model']]} · {BENCH_LABEL[v['benchmark']]}" == name]
        chunks += [f"## {name}", table(["切换到","题组","题数","A","B","C","D","D−A","C−D","B−D","KL(D)","NLL(D)−NLL(A)"], [
            [f"{x['stage']} · {x['task']}", "旧" if x["subset"]=="old" else "新", x["n"],
             *[f"{x[k]:.2f}" for k in sd.CELLS], *[f"{x[k]:+.2f}" for k in ("net","restore","disable")],
             f"{x['kl_current_on']:.3f}", f"{x['nll_current_on']-x['nll_restored_off']:+.3f}"] for x in r
        ], left=2)]
    (OUTPUT/"sd-interventions.md").write_text("\n\n".join(chunks)+"\n")


def main():
    records = {}
    rows, tasks, contrasts = [], [], []
    for m in MODELS:
        for b in BENCHES:
            r, x, y, z = analyze(m,b)
            records[f"{NAMES[m]} · {BENCH_LABEL[b]}"] = r
            rows.extend(x)
            tasks.extend(y)
            contrasts.extend(z)
    publish(records, rows, tasks, contrasts)


if __name__ == "__main__":
    main()
