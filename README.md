# LoopLoRA

**谱分段 LoopLoRA** 在冻结的 Ouro 循环核上学习每任务的秩 8 更新。按奇异值顺序将分量分配到四轮，每轮使用两个分量，用联合 Fisher 摘要约束后续任务的跨轮累计位移。 [论文方法](paper.md#3-方法) · [文档索引](docs/README.md)

## TRACE 主实验

在 Ouro-1.4B 上使用两条官方顺序和种子 11。每条顺序重新训练谱分段 LoopLoRA，重放历史谱分段和四个基线的检查点。统一用 vLLM 评测深度 2 和 4，逐阶段测试八项任务。 [主实验](docs/studies/spectral-looplora/README.md) · [配方与指标](docs/studies/spectral-looplora/protocol.md)

准备固定的 TRACE 数据、Ouro 快照和归档检查点后，通过同一入口完成预检、训练、评测与汇总。 [主实验复现](experiments/trace-spectral-vllm-seed11/README.md) · [vLLM 后端](docs/guides/ouro-vllm.md)

## 仓库结构

| 路径 | 内容 |
|---|---|
| [paper.md](paper.md) | 方法、主实验与局限 |
| [docs/](docs/README.md) | 文档索引与常用入口 |
| [docs/studies/](docs/studies/) | 各研究线的方法、结果与诊断 |
| [experiments/trace-spectral-vllm-seed11/](experiments/trace-spectral-vllm-seed11/README.md) | 主实验的 vLLM 入口与复现 |
| [docs/guides/](docs/guides/) | 模型、数据、后端和历史结果复现 |
| [experiments/trace-order1-seed11/](experiments/trace-order1-seed11/README.md) · [顺序 2](experiments/trace-order2-seed11/README.md) | 原训练配方、检查点索引和 Transformers 结果 |
| [looplora/](looplora/) | Ouro、适配器、训练、评测和复现入口 |
| [tests/](tests/) | 训练、评分、检查点和归档核验 |

训练入口是 `looplora.run`，阶段评测由 `looplora.deferred` 调用 `looplora.vllm_backend`。谱段和历史正则分别实现在 `looplora.spectral` 与 `looplora.spectral_fisher`。
