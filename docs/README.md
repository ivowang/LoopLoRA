# LoopLoRA 文档

## 常用入口

| 想查什么 | 入口 |
| --- | --- |
| 论文方法与五方法主表 | [论文方法](../paper.md#3-方法) · [两顺序主表](studies/spectral-looplora/README.md) |
| 从循环轨迹设计持续学习 | [读出响应方法](studies/loop-response/method.md) · [TRACE 八任务结果](studies/loop-response/results.md) · [顺序 1 · 8 × 8](studies/loop-response/order-1.md) · [顺序 2 · 8 × 8](studies/loop-response/order-2.md) |
| 逐轮残差 Ours 与静态 InfLoRA 的完整阶段表 | [顺序 1 · 8 × 8](studies/residual-inflora/order-1.md) · [顺序 2 · 8 × 8](studies/residual-inflora/order-2.md) |
| 为什么两种方法的四轮均分顺序差不同 | [顺序差分解与 NumGLUE-cm 检查点对照](studies/residual-inflora/order-sensitivity.md) |
| TRACE 样本、任务顺序和评分口径 | [官方任务顺序](../paper.md#42-锁定配置与评测) · [五方法实验协议](studies/spectral-looplora/protocol.md) · [vLLM 对照的样本数与指标](studies/residual-inflora/README.md#每任务样本与指标) |
| 训练、重放或补评 | [五方法复现](guides/reproduce-spectral-looplora.md) · [逐轮残差的 vLLM 运行](guides/ouro-vllm.md) · [从归档重建完整阶段表](../experiments/trace-inflora-residual-vllm-seed11/README.md#完整阶段矩阵) |

## 按研究线查阅

各研究线使用 Ouro-1.4B、TRACE 和种子 11。

| 研究线 | 训练范围 | 方法、结果与分析 |
| --- | --- | --- |
| 谱分段 LoopLoRA 与顺序 LoRA、O-LoRA、InfLoRA、SD-LoRA | 两顺序各八任务 | [主实验](studies/spectral-looplora/README.md) · [顺序 1](studies/spectral-looplora/order-1.md) · [顺序 2](studies/spectral-looplora/order-2.md) · [SD-LoRA 低分诊断](studies/spectral-looplora/sd-lora-audit.md) |
| 逐轮残差 InfLoRA 与静态 InfLoRA，vLLM | 两顺序各八任务 | [方法](studies/residual-inflora/method.md) · [对照总表](studies/residual-inflora/README.md) |
| 逐轮系数与历史读出响应的四组对照 | 两顺序各八任务 | [方法](studies/loop-response/method.md) · [实验协议](studies/loop-response/README.md) · [结果及机制诊断](studies/loop-response/results.md) |
| 谱分段 InfLoRA 与静态 InfLoRA | 两顺序各八任务 | [方法](studies/spectral-inflora/method.md) · [结果](studies/spectral-inflora/README.md) · [循环共享约束分析](studies/spectral-inflora/loop-analysis.md) |
| 可学习谱路由、全共享与逐轮整体增益 | 两顺序各八任务 | [方法](studies/learned-spectral-routing/method.md) · [结果与同范数干预](studies/learned-spectral-routing/README.md) |
| 部分共享谱路由与读出敏感的历史保护 | 两顺序各前两个任务 | [方法](studies/inflora-mechanisms/method.md) · [机制实验](studies/inflora-mechanisms/README.md) |

运行配置、原始分数、核验与日志通过各研究线结果页链接到 [实验归档](../experiments/)。
