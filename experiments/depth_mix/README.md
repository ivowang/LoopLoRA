# 在四轮里混合上一阶段与当前阶段的 LoRA

[19 种安排与全部 10×10 矩阵](report/README.md) · [终点逐任务与历史失答](report/terminal.md) · [轮次效应与区间](report/placement.md) · [逐题得失](report/answers.md) · [偏离位置与整题](report/prefix.md) · [秩 8 补充结果](report/rank/README.md) · [论文 §4.20](../../paper.md#420-相邻阶段的逐轮-qv-混合)

[实验设计与冻结比较](../../docs/superpowers/specs/2026-12-28-depth-mix-design.md) · [执行清单](../../docs/superpowers/plans/2026-12-28-depth-mix.md) · [原始训练轨迹](../loop_adam/) · [均匀插值的秩 8 补充对照](rank-control.md)

本实验只有推理。Ouro-1.4B × CRG、种子 101、顺序 LoRA + Adam、总训练呈现量 256k。在学完任务 $k$ 后，所有题共用第 $k-1$ 阶段的 O 和第 $k$ 阶段的 N。`NNNO` 表示前三轮使用 N 的 Q/V，第四轮使用 O 的 Q/V。`U75` 每轮均在有效增量矩阵上取 75% N 和 25% O。每次生成从头计算，隐状态在轮间连续传递。

19 种安排共享第 1 行，其余 9 行分别遍历全部 10 个任务。总计 1,720 个独立评测单元、440,320 次完整生成。旧题统计对每个切换等权。未来任务只在完整矩阵展示。权重序列不随干预改变。

独立补测 U75 的秩 8 截断版本。第 2–10 阶段共 90 个单元、23,040 次完整生成。两部分合计 463,360 次生成，复用同一组 2,560 道开发题。[运行与计时](report/audit.md) · [逐题匿名记录](records/README.md) · [重建校验摘要](report/verified.json) · [云端回执](records/swanlab.json)

## 主要观测

- 九次切换等权，四轮用当前模型时新任务为 61.11%，旧任务为 15.41%。只把第 4 轮换旧后为 43.84% 和 19.92%，只换第 1 轮为 57.55% 和 17.19%。17 种非端点安排的新任务均分都降低，旧任务均分都提高。
- 按相同的新权重比例比较，14 种硬切换中 12 种两项点估计都低于均匀插值，另外两种各高一项。每轮均取 75% 当前、25% 旧权重时为 57.90% 和 20.20%。逐投影截为秩 8 后为 57.29% 和 19.86%。
- 终点全新模型答对 725/2,560 题。14 个非端点硬切换中最高的 ONNN 答对 709 题。它多答对 22 道旧题，少答对 38 道新题，均为净变化。
- 终点旧题中有 742 道在各自任务刚学完时答对、第 10 阶段全新模型答错。其中 639 道在第 9 阶段已答错。即使统计哪些题能被 17 种混合中的至少一种答对，也只有 74/639。此并集只用于分析，不能当成一种策略的成绩。

## 七张图

| 问题 | 预览 | 矢量图 |
|---|---|---|
| 哪些安排同时保留新旧任务得分 | [19 种安排](report/figures/tradeoff.png) | [PDF](report/figures/tradeoff.pdf) |
| 改变集中在哪些阶段和任务 | [逐阶段与终点分差](report/figures/transitions.png) | [PDF](report/figures/transitions.pdf) |
| 固定其余三轮，只改一轮有什么影响 | [八种背景下的单轮作用](report/figures/marginal.png) | [PDF](report/figures/marginal.pdf) |
| 同占比下，轮间切换和每轮插值相差多少 | [配对分差与区间](report/figures/positions.png) | [PDF](report/figures/positions.pdf) |
| 挽回旧题、破坏原有正确和损失新题分别有多少 | [逐题分解](report/figures/answers.png) | [PDF](report/figures/answers.pdf) |
| 终点答错的旧题中，有多少在至少一种混合下答对 | [按上一阶段得分分组](report/figures/coverage.png) | [PDF](report/figures/coverage.pdf) |
| 经过原先分叉的位置后，整道题能答对吗 | [固定前缀与独立生成](report/figures/prefix.png) | [PDF](report/figures/prefix.pdf) |

## 在原有环境重现

从仓库根目录执行。沿用 [loop_adam](../loop_adam/run.sh) 的固定依赖、原始检查点、CRG 问题及评分代码。冻结的顺序 LoRA 轨迹在 `$LOOP_ADAM_ROOT/lora-adam`，原始回答在 `$LOOP_ADAM_ROOT/eval/lora-adam`。新输出默认写在 `$LOOPLORA_DATA/depth-mix-ouro-crg-101`。脚本提供本机路径默认值，外部机器可覆盖这些变量和 `LOOP_ADAM_SOURCE`、`LOOPLORA_OURO_SNAPSHOT`、`LOOP_ADAM_DECODE_PY`。

```bash
bash experiments/depth_mix/run.sh cpu test -q
bash experiments/depth_mix/run.sh cpu generate --check-only
# 仅在 GPU 空闲时，在每张计划使用的卡上各起一个进程。
for gpu in 0 1 2 3; do
  bash experiments/depth_mix/run.sh "$gpu" generate &
done
wait
```

[策略](policy.py)固定每轮来源。[生成](generate.py)以完整的一行作为排他调度单元，进程可以重启。每个单元均检查问题顺序、最大长度、真实 token、停止原因、逐题判分、模型快照、Q/V 哈希和四轮钩子。vLLM 0.18.0，TP1 eager，禁用前缀缓存。`deploy.fold` 中 `inflora` 是两种旧基线共用的 A/B 对列表读入格式。本实验的源文件固定为 `lora-adam`，每个投影恰有一对秩 8 因子。

## 重新核验原始回答

在运行时环境执行下列命令。[独立校验](independent.py)在 CPU 上从 Hugging Face 的单独投影与检查点因子重建四轮权重。使用独立枚举和合并逻辑。可以在生成期间执行第一条命令。

```bash
bash experiments/depth_mix/run.sh cpu evidence --cpu-folds
bash experiments/depth_mix/run.sh cpu evidence
```

[核验程序](evidence.py)从磁盘重新读取每条生成和 1,720 份元数据，核对行顺序、题目、token、完整性及逐题分数，然后比对独立的投影哈希。完成前可加 `--ready` 查看已结束的整行，不会写出部分档案。复测计时和硬件标识可能变化，可用 `--output /path/to/new.json.gz` 指定新的数值档案并保留原件。

[统计](analysis.py)将九次切换等权，每次切换的旧任务等权。对 2,560 道题按任务分层配对重采样，一道题在所有阶段的记录共享同一抽样次数。[分解](tables.py)另算按题汇总的原始事件数、按相同新权重占比的深度对照和逐阶段得分。

如需从原始权重重跑补充实验，请在原主实验完成后按[秩 8 补测步骤](rank-control.md#复算步骤)生成其数值记录。

## 从 Git 中的数值记录复算

[相同错误位置的核对](bridge.py)使用 [loop_continuation](../loop_continuation/records/) 的历史数值记录。只保留 $k=i+1$ 而且上次满足严格可比条件的 465 道旧题。所选任务仅在事后分析用到。每题记录生成在原偏离位置以前分叉、在原位置分叉或通过原位置，不存提示、答案或 token。

[报告脚本](report.py)用 CPython 3.11.15、NumPy 2.2.6 生成 19 张矩阵、配对估计及明细表。[作图脚本](figures.py)读取这些 CSV，作图环境为 Matplotlib 3.10.8、NumPy 2.4.3，使用 DejaVu Sans 和 Droid Sans Fallback。运行命令如下。

```bash
python -m experiments.depth_mix.report
python -m experiments.depth_mix.figures
python -m experiments.depth_mix.verify
```

## 复核与记录

- `python -m experiments.depth_mix.verify` 使用第二套逐题计数与均值计算交叉核对得分。它从匿名记录重建每张表并比对文件，校验论文图的哈希。
- 首次完整生成所有图表后，用 `python -m experiments.depth_mix.verify --seal` 写入校验摘要。已归档结果的复核不需要重写摘要。
- 私有 SwanLab 项目 `loora` 中的一条汇总记录对应全部 19 个安排。秩 8 补充结果以 `rank8/` 前缀单列。横轴是原始训练步数，第一点为阶段 2 的 3,200 步。所有点均归为离线推理评测。归档用户可通过 `bash experiments/depth_mix/run.sh cpu tracking --verify` 核验云端。
