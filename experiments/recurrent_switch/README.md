# Ouro 相邻权重逐轮切换

公开表图复算用 `python -m experiments.recurrent_switch.evidence`、`python -m experiments.recurrent_switch.joint`、`python -m experiments.recurrent_switch.figures --check` 和 `python -m experiments.recurrent_switch.dose --check`。前两条需要 NumPy，后两条还需要 Matplotlib 和中文字体。生成图时去掉 `--check`。具体统计口径见[比较量与区间](../../docs/empirical_study/recurrent-switch/contrasts.md)。

[事先固定的诊断协议](../../docs/empirical_study/recurrent-switch/protocol.md) · [历史环境与原件](../motivation_handoff/README.md)

在仓库根目录用 Bash 运行。需要原交接环境 `venv-ouro` 和 `source/{audit,series,ouro}`。只读四项开发集，核对每项全部 256 个 ID 的摘要与原开发集过滤后的清单相同。单独定位各预算封存的串行普通 LoRA。这里沿用历史加载器中单支 LoRA 的 `mixed=True` 文件格式参数，逐个验证轨迹的 `method=sequential_lora`、`order=serial` 和连续优化器标记。三个预算对应三条独立轨迹。

## 输入检查和执行

```bash
set -euo pipefail
umask 077
export WORK="${WORK:-$HOME/looplm-scaling}"
export OS_ROOT="${OS_ROOT:-/data0/ziyi/looplora/order-scale-ouro}"
export HF_HUB_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 TOKENIZERS_PARALLELISM=false
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUBLAS_WORKSPACE_CONFIG=:4096:8
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
py="$WORK/venv-ouro/bin/python"
job=experiments.recurrent_switch.run

CUDA_VISIBLE_DEVICES='' SWITCH_AUDIT_WEIGHTS=1 "$py" -B -m unittest \
  experiments.recurrent_switch.test_{archive,examples,intervention,results,run,free_data,free_decode,free_results,free_run,acquire}
CUDA_VISIBLE_DEVICES='' "$py" -B -m "$job" --check-inputs
```

反复调试可省略 `SWITCH_AUDIT_WEIGHTS=1`。这项可选检查用交接代码中的 `projections.merged` 直接在 CPU 读取底座张量，独立重建三个预算共 15 套 Q/V，每套 48 个投影，逐套与原机合并摘要核对。原始分词与回放在 `tokenizers 0.22.2` 和 `transformers 4.57.6` 的环境执行。本机默认的绘图环境（`tokenizers 0.15.2`）不能解析该分词器。统计和绘图使用装有 pytest、NumPy、Matplotlib 的分析环境运行 `python -m pytest -q experiments/recurrent_switch/test_{effects,evidence,joint,figures,dose,roles,role_figures,threshold}.py`。

选择已分配的空卡。以下用卡 0 举例。可先试跑一个分块并核验，再按同一配置接着计算其余分块。

```bash
CUDA_VISIBLE_DEVICES=0 "$py" -B -m "$job" --task binary_matrix --budget 16000 --chunk 0
CUDA_VISIBLE_DEVICES='' "$py" -B -m "$job" --verify --task binary_matrix --budget 16000 --chunk 0
CUDA_VISIBLE_DEVICES=0 "$py" -B -m "$job"
CUDA_VISIBLE_DEVICES='' "$py" -B -m "$job" --verify
```

- 可独立指定 `--budget`、`--task` 和从 0 到 3 的 `--chunk`。省略即取该维度全部。按总长度稳定排序，每块 64 题，分两批各 32 题。一次批前向涵盖四轮全部 24 层。每批有 16 个掩码、两次原生合并对照和一次同权重切换。全量共 1,824 次批前向，含填充共 8,423,232 个输入 token。
- 两套权重和空检验副本常驻同一设备。使用 `OuroBackend.hidden_at_depths` 的无缓存原生路径。每个物理层进入前读取 `current_ut`，替换该层 Q/V 模块引用，逐层记录顺序并核对位置，结束或抛错时撤销钩子并恢复底座。仅向词表投影答案及末尾 EOS 的预测位置。两个端点和空检验均逐批比较所有这些位置的完整词表 logits，要求逐值一致。
- 每块先原子保存数值数组，再发布 JSON 回执。已有回执必须通过代码、输入、检查点、题序和数值校验才可跳过。中断后未发布回执的分块可重跑。复核模式只读取文件。输入检查核对底座、分词器、题序、提示边界、训练记录、因子、主评和重放摘要，首次 GPU 实算另核对实际合并投影。

## 按历史原题序读取

本机的 `$OS_ROOT/switch/<budget>/<task>/` 包含 `chunk-0` 至 `chunk-3` 的 NPZ 与 JSON，另有互斥锁文件。数据不含文本或逐题标签。完整读回需要四个分块且索引恰好覆盖 0 至 255。输出各题等权，分数越高越好。

```python
import os
from pathlib import Path
from experiments.recurrent_switch.results import read_cell

cell = Path(os.environ["OS_ROOT"]) / "switch/16000/binary_matrix"
data = read_cell(cell)
y = data["answer_logp"]
after_minus_before = y[:, 15] - y[:, 0]
early_minus_late = y[:, 12] - y[:, 3]
```

| 字段 | 形状 | 含义 |
| --- | --- | --- |
| `index` | 256 | 原始开发题顺序，从零开始 |
| `n_answer` | 256 | 正文 token 数 |
| `answer_logp` | 256 × 16 | 正文平均自然对数概率 |
| `target_logp`、`eos_logp` | 256 × 16 | 包含 EOS 的监督目标均值、仅 EOS |
| `n_digit`、`n_syntax` | 256 | 矩阵的数字及格式符 token 数 |
| `digit_logp`、`syntax_logp` | 256 × 16 | 矩阵数字、空格及换行的分组均值 |
| `margin`、`choice_correct`、`choice_tie` | 256 × 16 | 分类正确项减另一项的 logit 差、严格命中和平局布尔值 |

第 2 维的列号是四位掩码对应的二进制整数，最左位为第 1 轮。JSON 中的 `spec.ids_sha256` 是完整开发集原始 ID 列表按历史 `common.digest` 计算的摘要。两个 `spec.checkpoints` 条目中的 `rows_sha256` 可用于核对原机封存的逐题预测。各分块耗时包括首次用到该对权重时的合并，显存字段为进程启动以来的峰值。

## 学习该任务时的对照

[学习与后续训练的配对规则](../../docs/empirical_study/recurrent-switch/acquisition-protocol.md)。沿用上面的交接环境，从主实验的 `OS_ROOT` 执行，代码将补充结果隔离在 `acquisition` 子目录。选定同一张可用卡时也可以将 `teacher` 与 `free` 合成一次 `both` 调用。条件分数测全部 16 个掩码，实际生成只测 `0000`、`1111` 和 `1100`、`0011`。两边都严格复核历史起止权重。

```bash
CUDA_VISIBLE_DEVICES='' "$py" -B -m experiments.recurrent_switch.acquire both --check-inputs
CUDA_VISIBLE_DEVICES=3 "$py" -B -m experiments.recurrent_switch.acquire teacher
CUDA_VISIBLE_DEVICES=3 "$py" -B -m experiments.recurrent_switch.acquire free
CUDA_VISIBLE_DEVICES='' "$py" -B -m experiments.recurrent_switch.acquire both --verify
```

## 同一张卡上的自由生成、学习与后续更新对照

第一组自由生成的跨机核验触发停机。按[本机复验协议](../../docs/empirical_study/recurrent-switch/local-protocol.md)另起同设备对照并保留原件。两种角色的教师强制读数在 `switch` 和 `acquisition/switch`。本机生成记录位于 `local-generation`，原评历史未改写。以下在对应的正确前缀测量完成后运行。沿用本页的原生环境和权限设置。先完成前述静态、相同权重切换和真实端点的本机核验。

```bash
for phase in later acquisition; do
  CUDA_VISIBLE_DEVICES='' "$py" -B -m experiments.recurrent_switch.path_probe "$phase" --check-inputs
  CUDA_VISIBLE_DEVICES=3 "$py" -B -m experiments.recurrent_switch.path_probe "$phase"
done
for analysis in evidence joint; do
  CUDA_VISIBLE_DEVICES='' "$py" -B -m "experiments.recurrent_switch.$analysis" --from-files --local-device
done
for analysis in roles path_tables; do
  CUDA_VISIBLE_DEVICES='' "$py" -B -m "experiments.recurrent_switch.$analysis" --from-files
done
```

`--from-files --check` 重新核验私有材料后与已导出的表格逐字节比对。已有公开表格时，使用带 NumPy 的 Python 去掉 `--from-files` 和 `--local-device` 复核代数和覆盖。`role-patterns.csv` 的前四位表示学习本项，后四位表示后续更新，各按 `0000 1100 0011 1111` 记录逐题正确性。`roles.csv` 的 `placement` 是 `0011 − 1100`，和 `contrasts.csv` 的 `early_late` 反号。`device.csv` 包含跨机变更和两端点均一致题目的敏感性分析。`path.csv` 记录[非线性分解](../../docs/empirical_study/recurrent-switch/path-protocol.md)。实值区间的精确重算需要本机逐题数组。

完成汇总后，用安装了 Matplotlib 与中文字体的 Python 依次执行 `python -m experiments.recurrent_switch.figures`、`python -m experiments.recurrent_switch.dose`、`python -m experiments.recurrent_switch.role_figures`。添加 `--check` 可在相同环境下核对图像。后者从 `roles.csv` 和 `path.csv` 读取同题前后变化、共用更新的两项成绩与计分分解。

## 检验逐题阈值能否拟合四轮结果

运行[逐题检验](../../docs/empirical_study/recurrent-switch/threshold-protocol.md)前完成两组本机复核、`evidence` 和 `roles`。自由生成使用已公开的 `patterns.csv`，二分类第一步的偏好用经过文件摘要核验的六组匿名频数。在 `choice-signs.csv` 中，`P`、`p`、`T`、`n`、`N` 分别表示正确词比另一个合法词的分数高至少 0.5、高但不足 0.5、相同、低但不足 0.5、低至少 0.5。16 个字符按 `0000` 到 `1111` 排列，题序不公开。

```bash
export CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2
"$py" -B -m experiments.recurrent_switch.threshold --from-files
python -m experiments.recurrent_switch.threshold --check
python -m experiments.recurrent_switch.threshold_figure
python -m experiments.recurrent_switch.threshold_figure --check
```

仅从公开表格复核时去掉第一条 Python 命令。首轮重建时可把 `threshold --check` 换成 `threshold`。`threshold.csv` 对完整表报告整题对错，对非并列和绝对分差至少 0.5 的子集分别重算。`impossible` 是至少无法解释一个选择的题数。`errors` 的分母是 `scored`，只包含保留的选择。`count_errors_two` 使用 `scored_two` 作分母。`joint_only` 只涉及 `0000`、`1100`、`0011`、`1111` 四种掩码。

## 字符串同构的排序与校正

完成后续学习的 `evidence --from-files --local-device` 后，以下命令按交接原件抽取两类分数与类别。`$py` 仍指历史环境，`python` 为绘图环境。

```bash
export CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2
"$py" -B -m experiments.recurrent_switch.binary --from-files
python -m experiments.recurrent_switch.binary
python -m experiments.recurrent_switch.binary_figure
python -m experiments.recurrent_switch.binary_figure --check
```

加 `--from-files --check` 从配对分数重算全部区间和四折读出。公开结果用第二到四条命令检查两类召回、整体得分、并列、方向、区间顺序与变换参数的关系。分折固定为 `switch/iso/v1/` 拼接原提示的 SHA256 摘要升序，每四道题一轮。原始分数留在本机。表中的正例打分以 `True` 为正。两类分别按题有放回抽样，每次重抽同样数量的正负例。

## 同一更新的九档统一系数对照

[探索性方案](../../docs/empirical_study/recurrent-switch/frontier-protocol.md)固定第 2 → 3 项。先完成上述 `local_run` 两组对照与 `roles` 的复核。沿用开头的交接环境，`$py` 为原机 Python，`python` 为公开复算环境。将 `GPU` 设为与原实验同一张卡的编号。程序还会核对物理卡 UUID。

```bash
export CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=6 MKL_NUM_THREADS=6
"$py" -B -m experiments.recurrent_switch.frontier --check-inputs
CUDA_VISIBLE_DEVICES="$GPU" "$py" -B -m experiments.recurrent_switch.frontier
"$py" -B -m experiments.recurrent_switch.frontier_report --from-files
python -m experiments.recurrent_switch.frontier_report
python -m experiments.recurrent_switch.frontier_plot
python -m experiments.recurrent_switch.frontier_plot --check
```

- `frontier --check-inputs` 先对原始权重、提示顺序、原机评价、本机三类控制及已生成结果逐一复核。按每个投影先在 CPU 还原两次 FP32 矩阵乘积，合并取整后在 CPU 核对两端，再对设备上实际装入的每种投影核对字节摘要。三个描述性浮点统计量统一到小数点后 11 位。原始投影不做容差比较。
- `$OS_ROOT/frontier/<budget>/<task>/<policy>` 仅存补充条件。标识 `u1` 到 `u7` 对应系数 1/8 到 7/8。沿用空切换的 `1010` 缓存轨迹，两个槽中放完全相同的投影。与真实 `1010` 切换有不同的目录、条件标识和投影摘要。不能只看文件名推断更新方式。
- `frontier_report --from-files` 调用 `frontier --verify` 从生成令牌复核再导出。已发布后加 `--check` 逐字节比对。公开复算只需最后三条命令。`frontier-patterns.csv` 每行一个任务的联合对错频数。按照 16k、128k、256k 顺序，每档前 16 位为 `0000` 至 `1111`，其后是 `u1` 至 `u7`。题目间的映射保持在同一任务内部。
- `frontier-masks.csv` 的 `weight_old` 是最大加权优势处的旧任务权重。`mix_a` 和 `mix_b` 是只使用统一系数时使两轴中较大差距最小的随机组合，前者概率为 `probability_a`。两种算法逐行独立求解并核对。收益和损失是题数，分差是百分点。`frontier-projections.csv` 中的 `projected`、`off_axis` 和 `relative_norm` 分别为实际位移在两端连线上的系数、正交残差和总长度。后两者都除以两端差的范数。

## 逐题判定能否由统一系数复现

[分析约定](../../docs/empirical_study/recurrent-switch/equivalence-protocol.md)。在九档统一权重的公开表已通过核验后运行。无需额外推理。首次生成省略 `--check`。

```bash
python -m experiments.recurrent_switch.equivalence --check
python -m experiments.recurrent_switch.equivalence_plot --check
```

程序从 `frontier-patterns.csv` 读取匿名同题对错。`equivalence-full` 对每档 16 个位置组合使用九个候选系数。`equivalence-grid` 留出一个内部系数，对照 14 个按轮切换与 7 个统一系数本身。`equivalence-pairs` 给出每个可用系数相对目标的逐任务判定四格表。`gain` 表示目标独对，`loss` 表示统一系数独对。系数和 `omitted` 都以 1/8 为单位。

`fixed`、`task`、`item` 是每 512 题中最小的不一致数，分别允许全局、分任务和逐题挑选。`none_correct` 是所有候选都错但目标答对，`all_correct` 则相反。`best_fixed` 在并列系数中取最小值。`best_score` 先最小化两项正确数的绝对差之和，再最小化逐题不一致，最后取最小系数。`cancelled` 为该系数下对错相抵的题数，一对相反方向的差异计两题。
