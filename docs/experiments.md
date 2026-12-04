# TRACE 实验记录

本轮在 Ouro-1.4B 上运行谱分段 LoopLoRA 和 SD-LoRA。两方法使用官方顺序 1、种子 11。正式结果于 2026 年 12 月 4 日完成。 [结果](results/trace-order1-seed11.md) · [复现指南](reproduction.md)

## 数据与开发选择

TRACE 使用 `LLM-CL-Benchmark_5000` 发行包。按官方提示模板构造样本，优先保留官方测试集。每任务从互斥训练池选择至多 1,000 条 SFT 数据和 128 条 Fisher 标定数据。FOMC 的官方开发与测试重叠，开发数据从训练源留出。实际开发评测进一步排除与测试提示经 Unicode NFKC 规范化与空白折叠后重复的条目。 [逐任务清单](../experiments/trace-order1-seed11/trace-manifest.json)

在 C-STANCE → FOMC 上按深度 4 的即时均分与第二阶段终点均分的算术平均选参。两种方法先各用方向学习率 0.0001 和 0.0003 训练三遍。C-STANCE 的训练损失在第三遍仍明显下降，因此两臂都增加到五遍。随后 LoopLoRA 在方向学习率 0.0003 下比较奇异值学习率倍率 5 和 20，SD-LoRA 在共享幅度学习率 0.008 下比较方向学习率 0.0003 和 0.001。 [八个开发候选和完整审计](../experiments/trace-order1-seed11/development/)

| 方法 | 方向学习率 | 奇异值或幅度学习率 | 五遍选定配方的深度 4 开发选择分 |
|---|---:|---:|---:|
| 谱分段 LoopLoRA | 0.0003 | 0.0015 | 60.01 |
| SD-LoRA | 0.001 | 0.008 | 56.93 |

LoopLoRA 的 Fisher 强度为 0.1，探针宽度为 8，历史秩为 24。每任务各投影 rank 8，训练使用四轮 CE 加 0.2 倍两轮 CE、有效批 16、微批最多 16 条且不超过 8,192 个 padded token、最长 2,048 token。两项配方均在正式两臂评分前锁定。 [选参文件](../experiments/trace-order1-seed11/development/dev-selection.json) · [正式配置](../experiments/trace-order1-seed11/configs/)

## 工程验证与正式评测

- 两种方法都通过真实 Ouro 的 MeetingBank 长批验证，覆盖 2,048 token、双深度损失与反传，以及同批缓存和无缓存贪心生成。谱分段检查还覆盖了深度 2 和 4 的标定。 [长批验证日志](../experiments/trace-order1-seed11/logs/)
- 前两个正式阶段的适配器状态与各自选出的五遍开发候选逐位一致。全程两臂逐阶段更新数、目标 token 数与 padded token 数一致。 [正式审计](../experiments/trace-order1-seed11/report/audit.json)
- 深度 4 用完整测试集。深度 2 使用按评测种子 3417 选出的同一配对面板，每任务至多 256 条。深度 4 同时记录面板分数。测试日志记录了评分输入的有序样本 ID 摘要、阶段检查点摘要和评测器身份。 [逐阶段日志](../experiments/trace-order1-seed11/reference/)
- 两方法共享归档的冻结 Ouro 阶段 0。合并前校验了深度 2 与深度 4 的样本 ID 摘要。原冻结评测器的源码指纹缺失，依赖冻结参考的指标沿用该来源记录。两种训练方法的直接比较采用同一个带源码指纹的评测器。 [冻结参考](../experiments/trace-order1-seed11/frozen-reference.json) · [归档说明](../experiments/trace-order1-seed11/README.md)
