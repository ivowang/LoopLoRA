# SD-LoRA 的自回归移植与训练核验

## 两个底座的历史增量

在两套 TRACE 和两套 CRG 的全部 36 个阶段检查点中，逐个投影比较相邻阶段的历史分支。全部旧方向的输入、输出因子均逐位一致。每个任务的幅度在全部 Q/V 投影间共享，与训练日志记录一致。各分支首次保存时，方向的 Frobenius 范数与 1 的最大绝对误差为 $5.93\times 10^{-8}$。 [移植设置](../../../paper.md#42-对比基线) · [各阶段的幅度与检查点摘要](../../../experiments/trace-native-ce-seed11/report/sd-lora-history.json)

下表比较学习最后一项任务前后的历史增量。在两个检查点中都排除最后一项任务的分支。对每个投影先把前 $K-1$ 项任务的方向乘以各自幅度后相加，再将各投影的结果展平并拼接。比值为末阶段范数除以前一阶段范数，余弦取这两个向量的夹角余弦。

| 底座 | 任务流 | 最后一项任务 | 训练前范数 | 训练后范数 | 比值 | 余弦 |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| Ouro | TRACE | 20Minuten | 11.4652 | 4.3749 | 0.3816 | 0.9989 |
| Inkling | TRACE | 20Minuten | 10.2243 | 4.2452 | 0.4152 | 0.9863 |
| Ouro | CRG | `ab` | 8.3493 | 8.9505 | 1.0720 | 0.9776 |
| Inkling | CRG | `ab` | 6.7849 | 5.9394 | 0.8754 | 0.9621 |

记 $B_{i,\ell} A_{i,\ell}$ 为检查点中保存的单位方向。以各任务方向之间的内积构成矩阵 $G$，幅度向量 $c$ 在最后一项置零。历史增量的范数为 $\sqrt{c^\top Gc}$，其中

$$
G_{ij}=\sum_\ell \langle B_{i,\ell}^\top B_{j,\ell},\ A_{i,\ell} A_{j,\ell}^\top\rangle_F .
$$

在保存了原始检查点的实验机器上运行 `python -m experiments.trace-native-ce-seed11.sd_history` 可复算。程序先比对训练记录和各阶段文件的 SHA-256，再在 CPU 上用双精度计算。归档保留各阶段幅度和完整的 $G$，可据此独立重算表中数值。 [核验代码](../../../experiments/trace-native-ce-seed11/sd_history.py) · [主表与逐阶段分数](../../README.md#主结果与阶段矩阵)

## 原生第四轮监督重跑

TRACE 官方顺序 1、种子 11 的秩 8 SD-LoRA 从冻结底座开始训练适配器，使用 $\mathrm{CE}_4$。训练完成 2,220 次更新，监督 2,199,155 个目标 token。逐阶段的训练样本、更新数和监督 token 与两档 Ours 及 InfLoRA 对齐。独立核验覆盖八个检查点，确认 48 个 Q/V 投影的旧方向跨阶段逐位一致，每任务的幅度跨投影共享并随训练更新。 [实验配方](../../../experiments/trace-native-ce-seed11/README.md) · [训练及检查点核验](../../../experiments/trace-native-ce-seed11/report/ouro-trace/sd-lora-training-audit.json)

训练最后一个任务 20Minuten 后，七个旧幅度的绝对值降至前一阶段的 33.46%–40.99%。在每个投影合计七个历史增量再拼接全部投影，Frobenius 范数由 11.47 降至 4.37，前后余弦相似度为 0.9989。新任务增量的范数为 7.84。 [精确幅度及末阶段参数统计](../../../experiments/trace-native-ce-seed11/report/ouro-trace/sd-lora-training-audit.json)

完整 vLLM 评测的最终 OP 为 20.82，BWT 为 -42.16 个百分点。最后一阶段之前，前七任务均分为 52.78，学完 20Minuten 后降至 18.14。对四个整串匹配任务去除首尾空白，最终 OP 为 30.31，BWT 为 -31.31 个百分点。 [完整矩阵及输出格式核验](../../../experiments/trace-native-ce-seed11/report/ouro-trace/sd-lora.md)

## 早期 TRACE 归档

早期 TRACE Transformers 归档中的 SD-LoRA 是论文式（4）的 Ouro/TRACE 生成式移植。深度 4 即时习得为 56.60，八阶段最终均分为 22.72。训练时历史方向固定，各任务的共享幅度继续更新。 [早期顺序 1 归档](order-1.md) · [SD-LoRA 论文](https://arxiv.org/html/2501.13198v3#S3.SS2)

### 实现与训练

移植对每个 Q/V 投影和任务计算 $D_{i,\ell}=B_{i,\ell}A_{i,\ell}/\|B_{i,\ell}A_{i,\ell}\|_F$。每任务的幅度 $\alpha_i$ 共享至 48 个投影和全部循环。训练时更新当前任务的因子和所有已见任务的幅度。新任务的两个因子均为非零初始化，幅度为零，使阶段起点保留此前的函数。方向学习率为 0.001，幅度学习率为 0.008。开发前缀仅比较方向学习率，幅度学习率固定。 [方向实现](../../../looplora/sd_lora.py) · [正式配置](../../../experiments/trace-order1-seed11/configs/sd-lora.json) · [开发选择](../../../experiments/trace-order1-seed11/development/dev-selection.json)

论文实验使用 ViT 分类头，并报告 Adam 0.008。其幅度轨迹分析从全一开始。作者发布代码的活跃分支使用未归一化的乘积，历史分支除以两个因子 Frobenius 范数的乘积。发布代码的幅度初值为 0.8，当前输出因子初值为零，运行入口使用带动量的 SGD 和分段学习率。视觉训练只对当前类的 logits 计算交叉熵，Ouro 移植使用冻结词表头和生成式目标。数字对应这里的 Ouro 配方与 TRACE 顺序 1、种子 11。 [论文实验设置](https://arxiv.org/html/2501.13198v3#S4.SS1) · [发布版前向](https://github.com/WuYichen-97/SD-Lora-CL/blob/8bacded6eb44786db071f66fb90a87dd660d94ea/backbone/lora.py#L161-L195) · [发布版初始化](https://github.com/WuYichen-97/SD-Lora-CL/blob/8bacded6eb44786db071f66fb90a87dd660d94ea/backbone/lora.py#L319-L384) · [发布版优化器](https://github.com/WuYichen-97/SD-Lora-CL/blob/8bacded6eb44786db071f66fb90a87dd660d94ea/models/sdlora.py#L92-L122) · [视觉读出目标](https://github.com/WuYichen-97/SD-Lora-CL/blob/8bacded6eb44786db071f66fb90a87dd660d94ea/models/sdlora.py#L216-L236)

八个正式检查点的 SHA-256 均匹配归档。历史低秩方向跨阶段逐位一致，归档方向的单位范数误差至多为 $5.26\times10^{-8}$。每阶段的 48 个投影存储的幅度均匹配训练日志。最后阶段 20Minuten 完成五遍、315 次更新，深度 4 的每遍训练交叉熵由 1.674 降到 1.420，仅一次更新触发梯度裁剪。 [阶段训练记录](../../../experiments/trace-order1-seed11/reference/sd-lora/training.json)

### 回退集中于 20Minuten 阶段

第 7 到第 8 阶段的深度 2 面板上，前七项任务均分由 41.32 降到 17.23，下降 24.09 个百分点。NumGLUE-ds 由 48.83 降到 0，NumGLUE-cm 由 37.04 降到 0。完整深度 4 上，NumGLUE-ds 的可配对得分由 54.46 降到 0。 [逐阶段得分](order-1.md#训练阶段--测试任务)

最后阶段的七个历史幅度绝对值全都下降。例如 ScienceQA 对应幅度由 1.0228 降到 0.2857，NumGLUE-cm 由 0.3681 降到 0.0575。先在每个投影内合计七支历史更新，再拼接 48 个投影取 Frobenius 范数，结果由 10.89 降到 4.41，减少 59.52%。第八任务新分支的范数为 6.47。 [归档检查点核验](../../../experiments/trace-order1-seed11/logs/validation/sd-lora-audit.json)

### 共享幅度干预

在同一 1,817 条配对面板上比较四种推理条件。第八阶段的两个干预复用同一个检查点。恢复历史幅度只替换前七个系数，关闭新分支只把第八个系数设为零。各条件沿用相同的样本次序和评分。四轮面板直接对同一批样本生成。 [每任务得分及样本标识](../../../experiments/trace-order1-seed11/logs/validation/sd-lora-audit.json)

| 推理条件 | 深度 2 前七任务均分 | 深度 4 前七任务均分 |
|---|---:|---:|
| 第七阶段检查点 | 41.32 | 49.06 |
| 第八阶段正式检查点 | 17.23 | 19.39 |
| 第八阶段，恢复历史幅度 | 39.11 | 43.68 |
| 第八阶段，关闭新分支 | 14.86 | 24.97 |

保留最后分支、恢复历史幅度后，深度 2 与深度 4 分别挽回 21.88 和 24.29 个百分点，约占各自阶段跌幅的 91% 和 82%。深度 4 的 NumGLUE-ds 从 0 回到 53.91，20Minuten 的 SARI 从 39.06 变为 38.98。C-STANCE 的深度 4 得分在恢复历史幅度后为 12.11，单独关闭最后分支时为 36.33。干预量化的是已训练检查点的改变量，开发阶段用固定的 0.008 幅度学习率。

### 合并精度与输出格式

对四项回退明显的任务重跑深度 4 完整测试。折叠路径复现正式得分，逐分支计算时三个零分仍为零。TRACE 原协议使用精确匹配。另计算移除首尾空白并统一大小写后的宽松匹配，量化格式变化影响。

| 任务 | 折叠精确匹配 | 逐分支精确匹配 | 折叠宽松匹配 |
|---|---:|---:|---:|
| C-STANCE | 14.20 | 13.60 | 38.00 |
| FOMC | 0.00 | 0.00 | 47.58 |
| NumGLUE-cm | 0.00 | 0.00 | 1.23 |
| NumGLUE-ds | 0.00 | 0.00 | 0.00 |

FOMC 的 47.58 接近该完整测试集的多数类频率 49.40。两个 NumGLUE 任务在宽松匹配下仍接近零。 [TRACE 精确匹配](https://github.com/BeyonderXX/TRACE/blob/462e39f616134f4f819efeb3baea8638c03c7db4/metrics.py#L74-L86) · [核验数据](../../../experiments/trace-order1-seed11/logs/validation/sd-lora-audit.json)

### 复现

数据、Ouro 缓存和检查点地址使用复现指南中的变量。以下命令从第八阶段检查点加载八个方向，把前七个幅度设为第七阶段值，并在配对面板上生成。使用 `stage7`、`stage8` 或 `drop-new` 可运行表中的其他条件。四项完整测试使用深度 4 和 `--scope full-short`，分别运行 `stage8` 与 `stage8-unmerged`。 [复现指南](../../guides/reproduce-spectral-looplora.md) · [诊断脚本](../../../experiments/trace-order1-seed11/analysis/audit_sd_lora_checkpoints.py)

```bash
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0 PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}" \
  python experiments/trace-order1-seed11/analysis/audit_sd_lora_checkpoints.py \
  --case restore-old --depth 4 --scope panel --manifest "$TRACE_MANIFEST" \
  --cache-dir "$OURO_CACHE" --checkpoint-root "$TRACE_CHECKPOINT_ROOT" \
  --out runs/sd-lora-audit/restore-old-depth4.json
```
