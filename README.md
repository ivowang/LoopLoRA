# LoopLoRA

**谱分段 LoopLoRA** 在冻结的 Ouro 循环核上学习每任务的低秩更新。方法按奇异值顺序将分量分配到四轮，用联合 Fisher 摘要约束跨轮累计位移。当前七方法对照使用总秩 32，每轮至多 8 个新增分量。 [论文方法](paper.md#3-方法) · [文档索引](docs/README.md)

## TRACE 与 CRG 七方法对照

在 Ouro-1.4B 上比较七种方法，完整覆盖 TRACE 官方顺序 1 的八项任务和 CRG Algorithmic 的十项任务。每个训练阶段结束后，用四轮 vLLM 评测全部测试任务。 [主表和计分](experiments/trace-crg-seven-methods-seed11/report/summary.md) · [TRACE 七张矩阵](experiments/trace-crg-seven-methods-seed11/report/trace-matrices.md) · [CRG 七张矩阵](experiments/trace-crg-seven-methods-seed11/report/crg-matrices.md) · [复现与日志](experiments/trace-crg-seven-methods-seed11/README.md)

## TRACE 两顺序深度实验

在 Ouro-1.4B 上使用两条官方顺序和种子 11。每条顺序重新训练谱分段 LoopLoRA，重放历史谱分段和四个基线的检查点。统一用 vLLM 评测深度 2 和 4，逐阶段测试八项任务。 [主实验](docs/studies/spectral-looplora/README.md) · [配方与指标](docs/studies/spectral-looplora/protocol.md)

准备固定的 TRACE 数据、Ouro 快照和归档检查点后，通过同一入口完成预检、训练、评测与汇总。 [主实验复现](experiments/trace-spectral-vllm-seed11/README.md) · [vLLM 后端](docs/guides/ouro-vllm.md)

## 仓库结构

| 路径 | 内容 |
|---|---|
| [paper.md](paper.md) | 方法、主实验与局限 |
| [docs/](docs/README.md) | 文档索引与常用入口 |
| [docs/studies/](docs/studies/) | 各研究线的方法、结果与诊断 |
| [experiments/trace-crg-seven-methods-seed11/](experiments/trace-crg-seven-methods-seed11/README.md) | 七方法主对照、14 张矩阵、复现和日志 |
| [experiments/trace-spectral-vllm-seed11/](experiments/trace-spectral-vllm-seed11/README.md) | TRACE 两顺序深度实验的 vLLM 入口与复现 |
| [docs/guides/](docs/guides/) | 模型、数据、后端和历史结果复现 |
| [experiments/trace-order1-seed11/](experiments/trace-order1-seed11/README.md) · [顺序 2](experiments/trace-order2-seed11/README.md) | 原训练配方、检查点索引和 Transformers 结果 |
| [looplora/](looplora/) | Ouro、适配器、训练、评测和复现入口 |
| [tests/](tests/) | 训练、评分、检查点和归档核验 |

LoRA 方法使用 `looplora.run` 训练，通过 `looplora.deferred` 调用 vLLM 评测。两个 prompt 方法的训练和 vLLM 评测入口是 `looplora.prompt_evaluation`。谱段和历史正则分别实现在 `looplora.spectral` 与 `looplora.spectral_fisher`。
