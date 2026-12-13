# Ouro 上的 LoRA 基线

以下训练统计来自早期 TRACE 五方法实验。顺序 LoRA、O-LoRA 和 InfLoRA 共用冻结底座、任务顺序、种子、Q/V 注入位置和监督训练预算。静态更新在全部循环轮次共享，读出使用同一个任务无关的语言模型头。 [早期 TRACE 配置](../../../experiments/trace-order1-seed11/configs/) · [论文主实验基线](../../../paper.md#42-对比基线)

## 顺序 LoRA

标准 LoRA 在冻结的 Ouro 循环核的 48 个 Q/V 投影上各维护一个 $\Delta W=(\alpha/r)BA$。首阶段以 Kaiming-uniform 初始化 $A$，将 $B$ 置零。取 $r=\alpha=8$，dropout 为 0。在随后每个阶段，从前一阶段的 $A,B$ 接续，同时更新两个因子。各轮复用同一个低秩增量，推理时将其合并至底座投影。评测检查点保存每阶段当前的这组因子。 [LoRA 原文](https://arxiv.org/abs/2106.09685) · [线性层发布实现](https://github.com/microsoft/LoRA/blob/c4593f060e6a368d7bb5af5273b8e42810cdef90/loralib/layers.py#L90-L153)

顺序 LoRA 沿用同一两任务开发前缀、五遍训练和选择准则。两组候选在 C-STANCE 与 FOMC 各完成 315 次更新。学习率 0.0003 与 0.001 的深度 4 开发选择分分别为 58.69 和 58.45，正式配置锁定 0.0003。正式协议使用 TRACE 顺序 1、种子 11 的八个任务，深度 4 完整测试与深度 2 配对面板。 [选参记录](../../../experiments/trace-order1-seed11/development/lora-selection.json)

真实 Ouro 短验证覆盖 C-STANCE、2,048 token 的 MeetingBank、两个深度的损失反传、检查点恢复和缓存生成。第二阶段从恢复的同一组因子接续，两阶段均为 48 个 rank-8 投影、1,572,864 个可训练参数。 [长批验证日志](../../../experiments/trace-order1-seed11/logs/validation/lora-ouro-long.log)

正式运行完成八阶段训练和 65 个已训练阶段的得分单元。各阶段有序测试样本、实际训练计数和检查点摘要经配对核验。 [顺序 LoRA 正式归档](../../../experiments/trace-order1-seed11/reference/lora/results.json) · [配对审计](../../../experiments/trace-order1-seed11/report/lora-audit.json)

在下方的选参与正式运行命令中，将两次 `looplora.baseline_experiments` 调用加上 `--methods lora`，并给 `looplora.baseline_runner` 传入选定的单份正式配置。训练在一张卡上进行，空闲卡评测已经保存的阶段。

## O-LoRA

当前任务训练两个 FP32 低秩因子，输入因子用 Kaiming 初始化，输出因子置零。旧任务的输入和输出因子冻结，所有历史增量和当前增量共同参与前向。采用作者发布实现的 `alpha=32`、`dropout=0.1` 和 $\lambda_1=0.5$、$\lambda_2=0$。每次优化器更新加入各投影的新旧输入因子交叉积的逐元素绝对值之和，首任务的正交项为零。发布实现的 L1 交叉积与论文 Eq. 8 的平方形式有差别。 [论文](https://aclanthology.org/2023.findings-emnlp.715/) · [发布版损失](https://github.com/cmnfriend/O-LoRA/blob/07117e1fc4a5f5ad9308a815a42cee8f46502dc8/src/uie_trainer_lora.py#L90-L109) · [发布版前向](https://github.com/cmnfriend/O-LoRA/blob/07117e1fc4a5f5ad9308a815a42cee8f46502dc8/src/peft/tuners/lora.py#L570-L598)

## InfLoRA

在当前任务开始前，以当前模型在同一标定切分上收集所有四轮的非 padding 投影输入。用未中心化 covariance $C=HH^\top$ 表示输入矩阵 $H$，对可用空间投影 $P$ 后分解 $PCP$。其主特征向量给出论文 Eq. 8 的单位输入方向，最多保留 8 个数值有效的方向。输入方向固定，零初始化的输出因子可训练。任务结束后合并当前增量，再从同一标定数据估计 DualGPM 记忆。输入能量按 $\operatorname{tr}(C)$ 计算。Gram 累积和谱求解使用 FP64。紧凑地保存受保护空间或其正交补。第 $i$ 个阶段的阈值为 $0.95+0.05(i-1)/8$，开发前缀也沿用八任务日程。

这一实现采用论文的投影激活与迹能量定义。正交补模式按最大残余方向逐个缩减，直到剩余空间的能量低于总能量的 $(1-\epsilon_{th})$，用同一个覆盖率规则更新两种存储形式。发布代码对单侧投影后的 covariance 做 SVD，使用 covariance 奇异值的平方决定记忆秩，并把输入因子乘 $1/\sqrt{3}$。Ouro 上的适配目标为 Q/V，共享深度 4 和 2 的目标 token CE。训练状态保存低秩增量及 DualGPM 基底，加载或合并时先用 FP32 累加权重增量再转为底座精度。等秩条件下只训练输出因子，实际可训练参数和可用秩逐阶段记录。 [论文方法与附录](https://arxiv.org/html/2404.00228v3#S3.SS2.SSS2) · [发布版初始化](https://github.com/liangyanshuo/InfLoRA/blob/e08b00edd54f2f10cf2f9826eae7d44fdcb6354b/methods/inflora.py#L116-L158) · [正交补缩减](https://github.com/liangyanshuo/InfLoRA/blob/e08b00edd54f2f10cf2f9826eae7d44fdcb6354b/methods/inflora.py#L369-L396)

## 配置与验证

1. 用同一运行入口测试因子冻结、累积合并、旧空间约束、逐轮输入收集和检查点恢复。在实际 Ouro 上检查长输入、缓存生成和续训。
2. 在 C-STANCE → FOMC 上为每法运行两个五遍训练候选。O-LoRA 使用学习率 0.0003 与 0.001，InfLoRA 使用 0.0005 与 0.001。按深度 4 的即时均分和终点均分的平均值选择，平分时取较小学习率。开发评测沿用原开发划分、相同的深度和去重策略。
3. 锁定配方后，使用原顺序 1、种子 11 的八阶段评测矩阵。训练匹配 rank、样本、深度 4 CE 加 0.2 倍深度 2 CE、有效批 16、8,192 padded token 微批上限、2,048 最大长度和五遍训练。早期五方法比较用完整深度 4 测试，深度 2 使用既定配对面板。各方法共享同一冻结参考和测试样本。合并结果前核对数据及模型摘要、样本身份和每阶段实际训练计数。 [既有实验口径](protocol.md)

## 运行

在仓库根目录运行。环境、模型和数据准备见复现指南。使用独立的运行目录保存选参和正式阶段检查点。 [复现指南](../../guides/reproduce-spectral-looplora.md)

```bash
export CUDA_DEVICE_ORDER=PCI_BUS_ID OMP_NUM_THREADS=2 TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1
BASELINE_WORKSPACE=/path/to/baseline-workspace
FORMAL_ROOT=/path/to/checkpoint-root
python -m looplora.baseline_experiments dev --workspace "$BASELINE_WORKSPACE" \
  --manifest "$TRACE_MANIFEST" --cache-dir "$OURO_CACHE"
python -m looplora.sweep --config-dir "$BASELINE_WORKSPACE/configs/dev" --gpus 0,1,2,3
python -m looplora.baseline_experiments formal --workspace "$BASELINE_WORKSPACE" \
  --manifest "$TRACE_MANIFEST" --cache-dir "$OURO_CACHE" --formal-root "$FORMAL_ROOT"
python -m looplora.baseline_runner --config "$BASELINE_WORKSPACE"/configs/formal/*.json --gpus 0 1 2 3
```

正式入口按配置顺序分配训练卡，并用空闲卡评测已写出的检查点。训练或评测中断后，用相同源码和配置运行同一入口可继续。

## 实现核验

实现评审用 2,048 维协方差重现了数值秩截断问题。多个弱方向可共同贡献足够的激活能量，采用 FP64 累积、投影和分解后，测试中的 DualGPM 满足 0.99375 的覆盖阈值，同时保留八个有效输入方向。 [InfLoRA 数值回归](../../../tests/test_inflora.py)

两种方法在真实 Ouro 上完成了 C-STANCE 和包含 2,048 token 输入的 MeetingBank 短验证。双深度损失反传、缓存与无缓存的贪心生成、折叠后的检查点恢复均通过。O-LoRA 可训练参数为 1,572,864。InfLoRA 的 48 个投影均保留 rank 8，可训练参数为 786,432，两阶段的最低记忆覆盖率分别为 0.950002 和 0.956254。 [O-LoRA 长批核验](../../../experiments/trace-order1-seed11/logs/validation/o-lora-ouro-long.log) · [InfLoRA 长批核验](../../../experiments/trace-order1-seed11/logs/validation/inflora-ouro-long.log)

在新增基线使用的运行代码上重放了谱分段 LoopLoRA 和 SD-LoRA 的第一阶段深度 4 评测及最终阶段深度 2 评测，得分及评测样本均与相应归档一致。 [原两臂检查点核验](../../../experiments/trace-order1-seed11/logs/validation/baselines-old-checkpoint-replay.json)

两种方法的八阶段检查点均通过核验。每阶段的 48 个投影都保持 rank 8，续训中已归档的低秩因子逐位一致。InfLoRA 的新输入因子在历史受保护空间中的最大绝对分量约为 `6.35e-9`，末阶段标定后每个投影还余 54 至 284 个可用方向。 [正式检查点核验](../../../experiments/trace-order1-seed11/logs/validation/additional-baselines-checkpoints.json)

共用梯度裁剪上限为 1.0。O-LoRA 有 2,217 次更新触发裁剪，第二至第八阶段的全部更新均触发。InfLoRA 有 913 次更新触发裁剪。O-LoRA 在早期 TRACE 对照中的结果对应发布版正交强度 0.5 与这一裁剪设置。 [O-LoRA 训练日志](../../../experiments/trace-order1-seed11/reference/o-lora/training.json) · [InfLoRA 训练日志](../../../experiments/trace-order1-seed11/reference/inflora/training.json)

## 开发选择

四组候选均完成 C-STANCE 与 FOMC，每个任务 315 次更新。选择分为深度 4 即时均分与终点均分的算术平均，单位为百分制分数。

| 方法 | 学习率 | 即时均分 | 终点均分 | 选择分 |
|---|---:|---:|---:|---:|
| O-LoRA | **0.0003** | 58.79 | 58.20 | **58.50** |
| O-LoRA | 0.001 | 55.27 | 53.52 | 54.39 |
| InfLoRA | **0.0005** | 57.81 | 57.71 | **57.76** |
| InfLoRA | 0.001 | 53.32 | 53.03 | 53.17 |

两种方法均锁定表中学习率较小的候选。正式配置继承早期 TRACE 五方法实验的训练与评测协议。选参文件包含四组开发结果的摘要。 [开发归档](../../../experiments/trace-order1-seed11/development/baseline-selection.json) · [正式配置](../../../experiments/trace-order1-seed11/configs/)

正式运行从同一冻结底座独立训练。O-LoRA 前两阶段的适配器与选定开发运行一致。InfLoRA 的开发与正式首阶段位于不同物理卡，训练源码、数据计数和 48 组固定输入因子均一致。首两个 epoch 的损失相同，首次记录到训练数值差异是在第 140 次更新，最终输出因子和任务后的 DualGPM 记忆随训练轨迹分开。早期五方法对照使用正式检查点。 [InfLoRA 首阶段核验](../../../experiments/trace-order1-seed11/logs/validation/inflora-prefix-arithmetic-audit.json)

两种方法均完成八阶段正式训练和 65 个已训练阶段的得分单元。早期五方法对照覆盖深度 4 完整测试及深度 2 配对面板。 [早期结果和阶段矩阵](order-1.md) · [正式配对审计](../../../experiments/trace-order1-seed11/report/additional-baselines-audit.json)
