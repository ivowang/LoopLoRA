# 逐轮 Q/V 混合的匿名数值记录

[实验设置与复现](../README.md) · [原始顺序 LoRA 轨迹](../../loop_adam/records/) · [首次偏离的参考记录](../../loop_continuation/records/)

## 读取与配对

主实验的 `answers.json.gz` 使用 gzip 压缩 JSON。`rows` 含 172 组独立生成，每组由 `spec.k`（从 1 开始的阶段号）和 `spec.label`（四轮权重安排）标识。第 1 阶段只生成 NNNN，从第 2 阶段起每个安排各有一行。`cells` 按固定顺序存放十个任务，每个任务的 `position` 从 1 开始。分析按阶段、任务和任务内的同一题号配对。每个数组中从 0 开始的下标仅在同一任务内可比。

| 字段 | 含义 |
|---|---|
| `pass` | 256 道题按原始判分器评出的 0/1，与各项 pass@1 对应 |
| `valid`、`length` | 格式合法和触发生成长度上限的标记，二者可同时成立 |
| `tokens` | 每条生成的长度，不含 token ID |
| `ids`、`prompts`、`texts` | 按原题序计算的三组哈希，分别核对题号、提示和输出文本 |
| `rows_sha256`、`sha256`、`meta_sha256` | 完整记录、压缩文件和生成元数据的哈希 |
| `grades` | 元数据、题序与逐题数值组成的摘要，用来检测同分换序 |
| `projection_sha256` | 按物理层和轮次对实际使用的 Q/V 权重计算的摘要，整行共用 |

`independent` 含独立 CPU 折叠的逐行哈希。`prefixes` 存放 465 个相邻任务错误的生成分叉标记。原始数据、LoRA 权重、提示与输出文本都保留在数据盘。

以下命令在仓库根目录从主实验档案复算末轮换旧后的第十项及终点旧九项。第十项是 `ab`，这里前九项和第十项各自按题取平均。

```python
from experiments.depth_mix.records import load

tasks, lookup, prefixes = load()
for label in ("NNNN", "NNNO", "ONNN", "U75"):
    cells = lookup[10, label]["cells"]
    new = sum(cells[9]["pass"])
    old = sum(sum(c["pass"]) for c in cells[:9])
    print(label, tasks[9], new, "/ 256", "old", old, "/ 2304")
```

## 补充对照

`singular.csv` 逐投影记录加到底座前的插值矩阵频谱。`rank8.json.gz` 只含补测的九行 `U75-r8` 和独立重建记录，第一行和主实验共用。该对照的生成没有进入主实验的 19 项比较。见[截断定义](../rank-control.md)。

[核验脚本](../verify.py)在 CPU 上检查原始轨迹、逐题数组、轮次分组、计分和所有生成的报告文件。`swanlab.json` 仅记录私有项目的汇总指标核对结果。

用相同档案可复算论文 §4.20 末尾两组失答在追加 U75-r8 前后的并集。下面的打印顺序是第 9 阶段是否仍答对、失答题数、原 17 种混合中至少一种能答对的题数、U75-r8 单独答对数、并入补测后至少一种能答对的题数。

```python
import gzip
import json
from experiments.depth_mix import policy, rank_report, records

_, lookup, _ = records.load()
archive = json.loads(gzip.decompress(rank_report.FILE.read_bytes()))
ranked, _ = rank_report.validate(archive, lookup)
def passes(label, k, i, j):
    return lookup[k, label]["cells"][i-1]["pass"][j]

mixes = [s for s in policy.POLICIES if s not in (policy.CURRENT, policy.OLD)]
for previous in (1, 0):
    losses = {(i, j) for i in range(1, 10) for j in range(256)
              if passes("NNNN", i, i, j) and not passes("NNNN", 10, i, j)
              and passes("NNNN", 9, i, j) == previous}
    covered = {(i, j) for i, j in losses if any(passes(s, 10, i, j) for s in mixes)}
    extra = {(i, j) for i, j in losses if ranked[10]["cells"][i-1]["pass"][j]}
    print(previous, len(losses), len(covered), len(extra), len(covered | extra))
```

两行分别为 `1 103 97 25 97` 和 `0 639 74 27 75`。并集使用了后验判分，只统计覆盖范围。
