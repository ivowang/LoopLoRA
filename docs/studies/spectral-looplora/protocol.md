# TRACE 两顺序实验的数据与评测协议

早期五方法实验比较 Ouro-1.4B 上的谱分段 LoopLoRA、顺序 LoRA、O-LoRA、InfLoRA 和 SD-LoRA。五种方法使用 TRACE 作者的两条任务顺序，种子固定为 11。 [两顺序结果](README.md) · [两顺序 vLLM 复现](../../../experiments/trace-spectral-vllm-seed11/README.md) · [论文主实验协议](../../../experiments/trace-crg-seven-methods-seed11/README.md)

## 数据与开发选择

TRACE 使用 `LLM-CL-Benchmark_5000` 发行包。按官方提示模板构造样本，优先保留官方测试集。每任务从互斥训练池选择至多 1,000 条 SFT 数据和 128 条标定数据。FOMC 的官方开发与测试重叠，开发数据从训练源留出。开发评测进一步排除与测试提示经 Unicode NFKC 规范化与空白折叠后重复的条目。 [逐任务清单](../../../experiments/trace-order1-seed11/trace-manifest.json)

在 C-STANCE → FOMC 上按深度 4 的即时均分与第二阶段终点均分的算术平均选参。LoopLoRA 与 SD-LoRA 先各用方向学习率 0.0001 和 0.0003 训练三遍。C-STANCE 的训练损失在第三遍仍明显下降，两臂增加到五遍。随后 LoopLoRA 在方向学习率 0.0003 下比较奇异值学习率倍率 5 和 20，SD-LoRA 在共享幅度学习率 0.008 下比较方向学习率 0.0003 和 0.001。O-LoRA、InfLoRA 与顺序 LoRA 各用五遍预算评估两个学习率。 [原开发选择](../../../experiments/trace-order1-seed11/development/dev-selection.json) · [O-LoRA 与 InfLoRA 选择](../../../experiments/trace-order1-seed11/development/baseline-selection.json) · [顺序 LoRA 选择](../../../experiments/trace-order1-seed11/development/lora-selection.json)

| 方法 | 选定学习率 | 五遍配方的深度 4 开发选择分 |
|---|---|---:|
| 谱分段 LoopLoRA | 方向 0.0003，奇异值 0.0015 | 60.01 |
| 顺序 LoRA | 输入及输出 0.0003 | 58.69 |
| O-LoRA | 输入及输出 0.0003 | 58.50 |
| InfLoRA | 输出 0.0005 | 57.76 |
| SD-LoRA | 方向 0.001，共享幅度 0.008 | 56.93 |

五种方法在对应正式评分前锁定配方。共用冻结底座、48 个 Q/V 投影、每任务每投影 rank 8 的预算、四轮 CE 加 0.2 倍两轮 CE、有效批 16、微批最多 16 条且不超过 8,192 个 padded token、最长 2,048 token。顺序 LoRA 在所有阶段持续更新同组因子，总秩保持为 8。LoopLoRA 用 $\lambda=0.1$、宽度 8 的探针和秩 24 的 Fisher 摘要。O-LoRA 用发布版正交损失，InfLoRA 在每阶段训练前后用当前任务的标定切分估计 DualGPM 空间。 [基线移植细节](baselines.md) · [正式配置](../../../experiments/trace-order1-seed11/configs/)

## 工程验证与正式评测

顺序 2 逐方法沿用顺序 1 的设置，从冻结底座独立训练。其任务依次为 NumGLUE-cm、NumGLUE-ds、FOMC、20Minuten、C-STANCE、Py150、MeetingBank 和 ScienceQA。每法的更新数与监督 token 按任务匹配两顺序。现有阶段种子随任务位置变化，顺序 2 的批次填充量经 CPU 重构并单独验证。 [顺序 2 配方](../../../experiments/trace-order2-seed11/README.md) · [批次记录](../../../experiments/trace-order2-seed11/logs/validation/training-budgets.json) · [顺序 2 审计](../../../experiments/trace-order2-seed11/report/audit.json)

两顺序深度实验使用新训练的总秩 8 谱分段 LoopLoRA 和四个原始基线检查点。原始谱分段检查点也用同一冻结参考、同一 vLLM 和同一任务样本重放。每个训练阶段后都评测全部八项任务，覆盖深度 2 的 1,817 条配对子集和深度 4 的 7,794 条完整测试。深度 4 同时记录同一子集的得分。每条轨迹保留两个深度的完整阶段矩阵，以及最终、即时、净习得和 BWT。 [运行及汇总](../../../experiments/trace-spectral-vllm-seed11/README.md)

### 原训练和 Transformers 归档核验

- 五种方法均通过真实 Ouro 的 MeetingBank 长批验证，覆盖 2,048 token、双深度损失与反传，以及缓存和无缓存贪心生成。顺序 LoRA 的长批阶段接续了首阶段恢复的因子。谱分段检查还覆盖了深度 2 和 4 的标定，InfLoRA 检查覆盖了投影输入能量与有效秩。 [长批验证日志](../../../experiments/trace-order1-seed11/logs/)
- 顺序 1 的五臂逐阶段匹配实际训练计数，每臂共 2,220 次更新、2,199,155 个目标 token 和 18,438,000 个 padded token。原两臂、O-LoRA 与顺序 LoRA 的首两阶段适配器均匹配选定开发候选。InfLoRA 的首阶段固定输入因子匹配，其独立训练的数值轨迹有差异。 [原两臂审计](../../../experiments/trace-order1-seed11/report/audit.json) · [O-LoRA 与 InfLoRA 审计](../../../experiments/trace-order1-seed11/report/additional-baselines-audit.json) · [顺序 LoRA 审计](../../../experiments/trace-order1-seed11/report/lora-audit.json) · [InfLoRA 首阶段核验](../../../experiments/trace-order1-seed11/logs/validation/inflora-prefix-arithmetic-audit.json)
- 深度 4 用完整测试集。深度 2 使用按评测种子 3417 选出的同一配对面板，每任务至多 256 条。深度 4 同时记录面板分数。测试日志记录了评分输入的有序样本 ID 摘要、阶段检查点摘要和评测器身份。 [逐阶段日志](../../../experiments/trace-order1-seed11/reference/)
- 五种方法共享冻结 Ouro 阶段 0。深度 2 与深度 4 的样本 ID 摘要和计数均经过核对。原冻结评测器缺少源码指纹。历次正式评测各有源码指纹，模型快照和依赖摘要一致。原两臂检查点由 O-LoRA 与 InfLoRA 的评测器重放的 20 个单元均匹配原档。 [冻结参考](../../../experiments/trace-order1-seed11/frozen-reference.json) · [跨版本重放核验](../../../experiments/trace-order1-seed11/logs/validation/baselines-old-checkpoint-replay.json)
