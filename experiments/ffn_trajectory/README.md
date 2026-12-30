# FFN 跨轮轨迹的两步验证

[完整结果和配对区间](report/README.md) · [CRG 逐任务](report/crg.md) · [TRACE 逐任务](report/trace.md) · [旧题变化热图](report/old-answers.md) · [方法与公式](../../docs/studies/ffn-trajectory/method.md) · [出发点](../../docs/studies/depth-reuse/beyond-mixed.md) · [原 256k 参考实验](../depth_reuse/README.md)

2026-12-30 固定。只做机制验证与独立分支训练。首任务没有历史，CRG 取 2–10，TRACE 取 2–8。每次从 Fisher 的上一阶段退出点重新开始，冻结包括 Q/V 在内的所有参数。后一次切换不读取前一次的新分支。不能把这 16 次切换拼成持续学习终点。

| 对齐项 | CRG | TRACE |
| --- | --- | --- |
| 底座、种子和训练路径 | Ouro-1.4B Base，101，原生 | 同底座与种子，去补齐，顺序 1 |
| 每条分支累计更新 | 14,400 | 13,872 |
| 每条分支累计训练题次 | 230,400 | 219,672 |
| 每条分支监督 token | 4,494,080 | 15,909,097 |
| 每条分支已见开发集题次 | 13,824 | 8,071 |

两种 FFN 读出分别完成 16 个分支。下表为四轮读出 Trajectory 减仅用末轮的 Final，单位为分。各次切换使用相同的入口，先在同一切换内平均旧任务，再平均各次切换。最后一列记录相对 Final 新任务提高、旧任务均分不下降同时成立的次数。

| 基准 | 新任务增益差 | 旧任务变化差 | 已见任务变化差 | 同时满足 |
| --- | ---: | ---: | ---: | ---: |
| CRG | −2.778 | −1.848 | −2.036 | 0/9 |
| TRACE | +1.466 | −0.336 | −0.515 | 1/7 |

TRACE 的 NumGLUE-cm 共 41 题。Final、Trajectory、原 Fisher 分别答对 13、18、20 题。去掉这次切换与后续评测中的这一列，三个差值为 −0.322、+0.715、+0.005 分。保留原始训练权重。[去掉该项的完整对照](report/trace.md#去掉-numglue-cm)

相对原 Multi-depth Fisher 的同阶段出口，Trajectory 在 16 次切换中的旧任务平均变化均更低。新任务成绩在 14 次更低，2 次持平。该参照继续训练 Q/V，而这两条 FFN 分支冻结 Q/V，训练参数量也不同。

## 1　局部可塑性与稳定性

[逐次切换结果和可视化](report/probe.md) · [完整网格](report/probe.csv) · [按旧任务拆分的 73 格对照](report/old-cells.md)

预算 0.001 时，Trajectory 与 Final 的旧题 RMS 之比分别为 CRG 1.02 和 TRACE 1.08，旧 KL 均值之比分别为 10.4 和 20.5。固定 Trajectory 选出的通道、以末轮重算方向和代价后，旧 KL 分别为 0.00642 和 0.00833，Final 为 0.00644 和 0.00789。这组对照同时改变了读取系数、临时更新方向和归一化代价。

- 冻结日程及原始数据来源同 [depth_reuse](../depth_reuse/README.md)。按原任务的 128 条训练标定 ID 划成两半各 64 条，检查提示重合。额外前向、反传只进行标定。历史矩在各自出口估计，后续只用摘要。每次独立探针按训练池抽样，排除标定题及相同提示，当前最多 64 条，每项旧任务最多 16 条。小任务实际题数单列。旧题是原 Fisher 训练过的题，只与标定样本隔离。探针不参与方向选择和训练超参选择。第二步仍使用原训练全集。
- Final、Mean、Trajectory、Shuffled 各选 4 通道。主预算 0.01，另报 0.001、0.003、0.03、0.10 和反向 −0.01。每种方案独立重算代价。再以 Trajectory 通道和末轮读出核对选择作用。通过实际网络重新测量新任务 CE 降幅、旧任务平均 CE 增幅、旧任务输出分布前向 KL（入口分布到扰动分布） 及真实第四轮写入能量。主表不按实测结果挑步长。
- 相同旧 KL 0.01、相同新 CE 降幅 0.05 为辅助对照，以零点起第一段达到目标的相邻正步线性插值，逐对只比较共同达到目标的切换，报告覆盖数，不外推。量纲均为 nat/监督 token。按旧任务等权，再按切换等权，分开报告两基准。

## 2　独立训练与原生生成

[16 对完整训练曲线](report/training.md)　每个分支合计 28,272 次更新。末 100 步目标 token 加权 CE 在 Trajectory 上更低的次数为 CRG 3/9、TRACE 1/7。CRG 两分支都未触及 0.10 上限。TRACE 按切换等权的层更新缩放比例为 Final 9.96%、Trajectory 12.73%。

[同一切换集合上的原 Multi-depth Fisher](report/reference.md)　CRG 每次切换的平均新题增益与旧题变化为 +51.693 和 −0.351。TRACE 对应为 +32.373 和 −0.571。旧题变化把同一任务里的失分和回升都计入，详见逐题分解。

- Final 和 Trajectory 各 16 个独立分支。每层 4 个向量，第四轮归一化前写入，按 [方法文档](../../docs/studies/ffn-trajectory/method.md) 归一化并约束。AdamW，学习率 0.001，默认动量，权重衰减 0，梯度裁剪 1。只用 CE4，原批次的监督 token 数含 EOS。每次切换重置，训练到原阶段最后一步，无开发集早停。前三轮完全冻结，两臂可共用同一微批次的前三轮计算。额外记录分段损失、更新量和预算缩放。
- 对每个入口先用零输出重放原 Fisher，再用两种训练分支。原生 vLLM 四轮，沿用锁定的原任务顺序、提示、题序、长度上限、解码和判分。评测当期及全部已见任务。每次切换给出入口、两分支和原 Fisher 同阶段参照。记录原始答卷摘要、首步 EOS、达到上限及有效格式。
- 每次切换比较相同入口下的新任务改善 $n$、旧任务平均变化 $o$、最差旧项以及 $(n+(k-1)o)/k$。报告逐题失分、回升和任务内提示簇配对区间，同一提示跨阶段沿用相同抽样权重。另做留一切换、去掉 NumGLUE-cm 的复核（排除该切换和后续评测中的该列）。主判据是 Trajectory 相对 Final 在两个基准分别提高新任务增益且不降低旧任务均分，并核对原 Fisher 的实际习得水平。仅在局部 CE 占优无法确认分支有效。
- 本轮不检验完整串行终点。后续整体目标仍为同预算普通 Mixed LoRA 加 2 分，并报告同容量 Mixed。开发集与单种子限制保持不变。

### 同一任务作为新题和旧题的两次观察

CRG 的第 2 项 `binary_alternation` 有 256 题。下表只取这一列，列出相对各自行入口由错变对、由对变错的题数。两次入口不同。第 3 项训练一律从 Fisher 已答对 207 题的模型开始。两个 FFN 分支在上一行的成绩不会带入下一行。

| 本次训练 | 当前分支 | 入口答对 | 错转对 | 对转错 | 训练后答对 | pass@1 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 第 2 项 binary_alternation | Final | 19 | 108 | 4 | 123 | 48.05 |
| 第 2 项 binary_alternation | Trajectory | 19 | 109 | 7 | 121 | 47.27 |
| 第 2 项 binary_alternation | 原 Fisher | 19 | 189 | 1 | 207 | 80.86 |
| 第 3 项 binary_matrix | Final | 207 | 21 | 75 | 153 | 59.77 |
| 第 3 项 binary_matrix | Trajectory | 207 | 14 | 69 | 152 | 59.38 |
| 第 3 项 binary_matrix | 原 Fisher | 207 | 3 | 7 | 203 | 79.30 |

两次对第 2 项的评测中，所有读出均有 256 条格式有效的答案，没有首步停止或达到长度上限。第 3 项本身的准确率为 Final 98.83、Trajectory 94.92、Fisher 99.61。该两次切换的数据和原始答卷摘要可从 [第 2 项](records/crg/eval/2.json.gz) 与 [第 3 项](records/crg/eval/3.json.gz) 复算。

### 旧任务总分不变时的逐题变化

[TRACE 第 2 项的配对生成](records/trace/eval/2.json.gz)中，学习 FOMC 前，C-STANCE 有 124/256 题答对。Trajectory 训练后总分不变，其中 36 题由对变错，另有 36 题由错变对。这里的题目变化以真实生成的逐题得分计算。

| 读出 | FOMC 得分 | C-STANCE 得分 | 旧题错转对 | 旧题对转错 | 旧题净变化 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Final | 71.48 | 44.53 | 15 | 25 | −3.91 |
| Trajectory | 70.70 | 48.44 | 36 | 36 | 0.00 |
| 原 Fisher | 71.09 | 48.83 | 8 | 7 | +0.39 |

## 复核与日志

原始网格计算后发现，若干扰动在最小正步（0.001）已经越过辅助对照的阈值。为检查从原点到首个点的插值误差，追加 0.00003、0.0001、0.0003、0.0006 和 −0.0003 五个预算。沿用原题、通道、方向和代价，并核对同一未扰动 CE。在结果中分开报告原始网格与加入补点后的网格。这是看到首轮结果后决定的诊断，两个训练分支保持原方案。

[追加步长与插值结果](report/local.md) · [读写交换和位置诊断](report/diagnosis.md) · [干预设计](../../docs/studies/ffn-trajectory/diagnostics.md)　读写交换使用两个网格中的 0.001 与 0.0003。可在同一切换的补点完成后执行 `bash experiments/ffn_trajectory/run.sh 0 decompose ouro-crg 2`。切换齐全后使用 `tracking ouro-crg decompose` 上传并核验。

[首位写入对照图](report/positions.png)　两档预算下，关闭 Trajectory 的 BOS 写入均使 73/73 个旧任务单元的 KL 下降。原输入与底座计算保持不变。首位 ID 和目标范围可用 `bash experiments/ffn_trajectory/run.sh cpu positions` 核验。仅在固定真值前缀的局部试步中实施该干预。

每个基准有一条原网格、一条补点、一条读写与位置诊断、一条生成汇总和每次切换一条成对训练记录。SwanLab 使用私有项目 `loora`，分组 `ffn-trajectory-ouro-101`。训练记录包括第 1 步、每 10 步和末步，本地密封日志保留逐步值。上传完成后通过 API 逐系列核对远端与本地记录。[全部 24 条记录](report/swanlab.csv)合计核对 56,788 个标量。同步进程中断时继续用原命令和原运行 ID，先逐点核对服务端已接收的值，只补发剩余指标。

```bash
# 在仓库根目录执行。例为第 2 项，替换标签与阶段即可。每次占用一张本地卡，进程结束释放。
r=experiments/ffn_trajectory/run.sh
bash "$r" 0 collect ouro-crg history 1
bash "$r" 0 collect ouro-crg selection 2
bash "$r" 0 probe ouro-crg 2
bash "$r" 0 train ouro-crg 2
bash "$r" 0 local ouro-crg 2
# 单阶段在第一个 progress.json 出现后即可单独同步。整套 probe / local / eval 待对应阶段齐全。
bash "$r" cpu tracking ouro-crg train 2
bash "$r" cpu tracking ouro-crg train 2 --verify
```

环境与输入沿用 [depth_reuse 的 256k 训练与评测](../depth_reuse/README.md)，需要原 Multi-depth Fisher 出口和锁定的标定 ID。可通过 `LOOPLORA_DATA` 指定数据根目录、`TRAJECTORY_ROOT` 指定输出目录，路径与环境入口见 [run.sh](run.sh)。每个历史出口仅需收集一次。复现多个切换时请先生成所有更早的历史统计。

仅用仓库中的记录复算原网格，每个文件都校验内部摘要、切换顺序和 SwanLab 指标。使用 Python 3.11 及以上版本，制图另需 matplotlib。包含历史与通道选择摘要、逐任务未舍入数值和去标识的回执。用于训练的二阶矩和权重保留在数据盘。

```bash
python -m experiments.ffn_trajectory.records probe
python -m experiments.ffn_trajectory.probe_report
python -m experiments.ffn_trajectory.old_cells
python -m experiments.ffn_trajectory.results --reference
```

### vLLM 复核

```bash
bash experiments/ffn_trajectory/run.sh 0 evaluate ouro-crg 2
# 可在同一条命令中指定多个已完成切换。每个基准全部完成后同步
bash experiments/ffn_trajectory/run.sh cpu tracking ouro-crg eval
bash experiments/ffn_trajectory/run.sh cpu tracking ouro-crg eval --verify
```

[evaluate.py](evaluate.py) 沿用 [旧面板与逐条判分](../depth_reuse/evaluate.py)，加载当前切换的上一个 Q/V 出口，核对投影权重摘要。下投影钩子对齐注意力的 `current_ut`，同一次前向内按 token 行保存每层前三次各 4 个激活，第四次调用与训练共享 FP32 计算及 BF16 加法。每次前向清空缓存，核对四轮调用和首次前向的增量样本。所有任务使用同一套分支参数。每个任务单独一批请求，包含给定开发集的全部样本。先把 Trajectory 的输出向量清零，逐题生成并核对原 Fisher 入口的 token、文本和停止原因摘要。再使用 Final 和 Trajectory，逐题重算官方指标。Fisher 当期分数直接取自对应的原 256k 记录。任何一项入口校验未通过都会阻止写入阶段汇总。

训练审计入口为 [journal.py](journal.py)。按原始题长表、逐步批宽、任务顺序和种子重建每一步训练 ID，并核验原实验完整摘要、每次切换的 ID 顺序、每步监督量与微批次数、两套统计量、零输出起点和 SwanLab 记录。示例如下。

```bash
python -m experiments.ffn_trajectory.journal ouro-crg 2
```

## 归档和独立复算

每个阶段训练密封、远端指标核验通过后，可将去除题目文本的逐步记录导出。开发集评测会把原始生成保存在数据盘。导出时先查验所有答卷摘要、题序和生成 token 数，再发布逐题分数、终止方式、格式判定与不可逆摘要。

```bash
# 以下命令从数据盘导出，不触发训练或推理。省略阶段号表示一整个基准。
export TRAJECTORY_ROOT=/data0/ziyi/looplora/ffn-trajectory-ouro-101
bash experiments/ffn_trajectory/run.sh cpu records probe --export
bash experiments/ffn_trajectory/run.sh cpu records local --export
for tag in ouro-crg ouro-trace; do
  python -m experiments.ffn_trajectory.journal "$tag" --export
  python -m experiments.ffn_trajectory.cells "$tag" --export
done
python -m experiments.ffn_trajectory.diagnosis --export
```

数据齐全后，整套复算只依赖 Git 内的压缩记录。使用 Python 3.11 或更高版本、NumPy 和 matplotlib。固定原评测题目与顺序，在每项任务内对归一化提示簇抽样 10,000 次，同一任务跨切换沿用相同重采样权重。图形渲染可能随字体和库版本变化，校验器对 Markdown 及 CSV 逐字节比较，对图重新生成并检查存在性。

```bash
python -m experiments.ffn_trajectory.release          # 生成所有表和图
python -m experiments.ffn_trajectory.release --check  # 在临时目录复算并与仓库对照
```
