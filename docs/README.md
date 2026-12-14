# LoopLoRA 文档

[论文](../paper.md) · [共享 LoRA 与多深度 Fisher](studies/shared-fisher-lora/method.md) · [实验配方与复现](../experiments/trace-crg-shared-fisher-seed11/README.md)

## 论文主结果

每张表的行是训练阶段，列是全部测试任务。两档秩的 Ours 都用多深度 Fisher 和相同的四轮推理。 [主表与实验预算](../experiments/trace-crg-shared-fisher-seed11/report/main-summary.md) · [机器可读分数与溯源](../experiments/trace-crg-shared-fisher-seed11/report/summary.json)

| 方法 | TRACE 官方顺序 1 | CRG Algorithmic |
| --- | --- | --- |
| LoRA | [8×8](../experiments/trace-crg-shared-fisher-seed11/report/trace-matrices.md#lora) | [10×10](../experiments/trace-crg-shared-fisher-seed11/report/crg-matrices.md#lora) |
| O-LoRA | [8×8](../experiments/trace-crg-shared-fisher-seed11/report/trace-matrices.md#o-lora) | [10×10](../experiments/trace-crg-shared-fisher-seed11/report/crg-matrices.md#o-lora) |
| SD-LoRA | [8×8](../experiments/trace-crg-shared-fisher-seed11/report/trace-matrices.md#sd-lora) | [10×10](../experiments/trace-crg-shared-fisher-seed11/report/crg-matrices.md#sd-lora) |
| InfLoRA | [8×8](../experiments/trace-crg-shared-fisher-seed11/report/trace-matrices.md#inflora) | [10×10](../experiments/trace-crg-shared-fisher-seed11/report/crg-matrices.md#inflora) |
| HiDe-Prompt | [8×8](../experiments/trace-crg-shared-fisher-seed11/report/trace-matrices.md#hide-prompt) | [10×10](../experiments/trace-crg-shared-fisher-seed11/report/crg-matrices.md#hide-prompt) |
| CODA-Prompt | [8×8](../experiments/trace-crg-shared-fisher-seed11/report/trace-matrices.md#coda-prompt) | [10×10](../experiments/trace-crg-shared-fisher-seed11/report/crg-matrices.md#coda-prompt) |
| Ours，秩 8 | [8×8](../experiments/trace-crg-shared-fisher-seed11/report/trace-matrices.md#ours-rank-8) | [10×10](../experiments/trace-crg-shared-fisher-seed11/report/crg-matrices.md#ours-rank-8) |
| Ours，秩 32 | [8×8](../experiments/trace-crg-shared-fisher-seed11/report/trace-matrices.md#ours-rank-32) | [10×10](../experiments/trace-crg-shared-fisher-seed11/report/crg-matrices.md#ours-rank-32) |

[Inkling 2 Mini Base 主比较的实验配方与复现](../experiments/inkling-mini-trace-crg-seed11/README.md) · [真权重预检](../experiments/inkling-mini-trace-crg-seed11/report/preflight-receipt.json) · [SwanLab 轨迹](../experiments/inkling-mini-trace-crg-seed11/swanlab-runs.json)

## 机制消融

每套任务流使用同一秩 8 的共享 LoRA，比较跳过 Fisher、第四轮单读出、第二及第四轮双读出与 Ours 的三读出。 [消融汇总](../experiments/trace-crg-shared-fisher-seed11/report/ablation-summary.md) · [TRACE 矩阵](../experiments/trace-crg-shared-fisher-seed11/report/trace-ablations.md) · [CRG 矩阵](../experiments/trace-crg-shared-fisher-seed11/report/crg-ablations.md)

## 方法、复现与日志

| 内容 | 入口 |
| --- | --- |
| Ouro 的六个基线 | [论文说明](../paper.md#42-对比基线) · [配置与评测](../experiments/trace-crg-seven-methods-seed11/README.md) |
| 数据与计分 | [主实验设置](../paper.md#41-实验设置) · [TRACE 数据](studies/spectral-looplora/protocol.md) · [CRG 划分](../experiments/crg-algorithmic-seed11/README.md) |
| 原始日志与复现 | [共享 LoRA 实验](../experiments/trace-crg-shared-fisher-seed11/README.md) · [独立审查](../experiments/trace-crg-shared-fisher-seed11/review.md) · [基线审查](../experiments/trace-crg-seven-methods-seed11/review.md) |
| 评测后端与实验追踪 | [Ouro vLLM](guides/ouro-vllm.md) · [SwanLab](guides/swanlab.md) · [当前轨迹](../experiments/trace-crg-shared-fisher-seed11/swanlab-runs.json) |

## 补充实验与历史记录

| 研究线 | 训练范围 | 方法、结果与分析 |
| --- | --- | --- |
| 硬谱分段与联合 Fisher，秩 8 和 32 | TRACE 与 CRG | [历史主比较](../experiments/trace-crg-fisher234-seed11/README.md) · [历史消融](../experiments/trace-crg-fisher234-rank8-ablation-seed11/README.md) |
| TRACE 两顺序配对深度，总秩 8 | 两顺序各八任务 | [五方法结果](studies/spectral-looplora/README.md) · [顺序 1 矩阵](studies/spectral-looplora/vllm-order-1.md) · [顺序 2 矩阵](studies/spectral-looplora/vllm-order-2.md) · [复现](../experiments/trace-spectral-vllm-seed11/README.md) |
| 早期 CRG 四方法对照 | Algorithmic 十任务 | [结果与分析](../experiments/crg-algorithmic-seed11/results.md) · [四张矩阵](../experiments/crg-algorithmic-seed11/report/summary.md) · [数据与复现](../experiments/crg-algorithmic-seed11/README.md) |
| Benchmark 选型 | TRACE 与 CRG | [文献与选型记录](studies/benchmark-selection/2026-12-review.md) |
| 原谱分段 LoopLoRA 的 Transformers 评测 | 两顺序各八任务 | [两顺序汇总](studies/spectral-looplora/transformers-results.md) · [SD-LoRA 检查点诊断](studies/spectral-looplora/sd-lora-audit.md) · [原始评测复现](guides/reproduce-spectral-looplora.md) |
| 四轮增益 LoopLoRA | 两顺序各八任务 | [方法与四组对照](studies/depth-gain/method.md) · [结果与阶段矩阵](studies/depth-gain/results.md) · [复现](../experiments/trace-depth-gain-seed11/README.md) |
| 逐分量谱路由与整体增益，联合 Fisher | 两顺序各八任务 | [方法](studies/spectral-fisher-routing/method.md) · [结果与矩阵](studies/spectral-fisher-routing/README.md) |
| 每轮秩 8 的硬谱分段 | 两顺序各八任务 | [方法](studies/spectral-rank32/method.md) · [结果与矩阵](studies/spectral-rank32/README.md) · [实验配方](../experiments/trace-spectral-rank32-seed11/README.md) |
| 深度 2、3、4 的联合 Fisher，硬分段总秩 8 | 两顺序各八任务 | [方法](studies/spectral-fisher-depths/method.md) · [四深度结果、pass@1 与矩阵](studies/spectral-fisher-depths/README.md) · [实验配方](../experiments/trace-spectral-fisher-depths-seed11/README.md) |
| 四读出联合 Fisher 与静态 InfLoRA，硬分段总秩 8 | 两顺序各八任务 | [可视化分析](studies/spectral-fisher-all-depths/visual-analysis.md) · [方法与对照](studies/spectral-fisher-all-depths/method.md) · [四深度结果、pass@1 与矩阵](studies/spectral-fisher-all-depths/README.md) · [实验配方](../experiments/trace-spectral-fisher-all-depths-seed11/README.md) |
| Fisher(2,3,4) 与静态 InfLoRA，四轮训练后的深度外推 | 两顺序各八任务，均四轮重训 | [额外循环的权重设置](studies/eight-inference-depths/method.md) · [八轮推理结果和阶段矩阵](studies/eight-inference-depths/depth-8.md) · [实验配方与核验](../experiments/trace-eight-inference-depths-seed11/README.md) |
| 逐轮残差 InfLoRA 与静态 InfLoRA，vLLM | 两顺序各八任务 | [方法](studies/residual-inflora/method.md) · [结果与矩阵](studies/residual-inflora/README.md) · [顺序差分解](studies/residual-inflora/order-sensitivity.md) |
| 逐轮系数与历史读出响应的四组对照 | 两顺序各八任务 | [方法](studies/loop-response/method.md) · [实验协议](studies/loop-response/README.md) · [结果及机制诊断](studies/loop-response/results.md) |
| 谱分段 InfLoRA 与静态 InfLoRA | 两顺序各八任务 | [方法](studies/spectral-inflora/method.md) · [结果](studies/spectral-inflora/README.md) · [循环共享约束分析](studies/spectral-inflora/loop-analysis.md) |
| 可学习谱路由、全共享与逐轮整体增益 | 两顺序各八任务 | [方法](studies/learned-spectral-routing/method.md) · [结果与同范数干预](studies/learned-spectral-routing/README.md) |
| 部分共享谱路由与读出敏感的历史保护 | 两顺序各前两个任务 | [方法](studies/inflora-mechanisms/method.md) · [机制实验](studies/inflora-mechanisms/README.md) |

运行配置、原始分数、核验与日志通过各研究线结果页链接到 [实验归档](../experiments/)。
