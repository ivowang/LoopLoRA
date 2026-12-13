# 用 vLLM 评测 Ouro

论文主实验固定 `vllm==0.18.0` 和推理深度 4。每个评测进程使用一张 GPU，各轮有独立的 KV 缓存。同一 benchmark 的阶段评测共享模型快照、文本截断、生成上限和评分器。TRACE 配对深度补充实验分别初始化深度 2 和 4 的引擎。 [主实验复现](../../experiments/trace-crg-seven-methods-seed11/README.md#reproduction) · [TRACE 两顺序复现](../../experiments/trace-spectral-vllm-seed11/README.md)

## 检查点与逐轮投影

- 谱分段 LoopLoRA 把该轮的谱段沿低秩维拼接，在 Q/V 中进行两次低秩乘法。主实验总秩 32，每个阶段分支在每轮最多占 8 个方向。每轮每个投影的缓冲区按任务数设置，TRACE 为 64，CRG 为 80。TRACE 总秩 8 的补充实验对应 16。
- 顺序 LoRA、O-LoRA、InfLoRA 与 SD-LoRA 的已归档更新在加载阶段时合入共享 Q/V。每次切换阶段，从同一原始模型权重重建 Q/V。
- 两个 prompt 移植通过 vLLM 的输入嵌入接口在原文本前添加 32 个连续位置。HiDe-Prompt 在冻结词表头的 logits 上施加与训练相同的 FP32 低秩残差。 [Prompt 实验协议](../../experiments/trace-crg-seven-methods-seed11/README.md#prompt-methods-on-ouro)

评测关闭跨请求的前缀缓存。在 TRACE 配对深度实验中，深度 2 使用四轮训练轨迹的前两轮。

## 环境与验证

单卡引擎连续批处理上限为 128 条序列、8,192 个 token，默认显存预留比例为 0.85。LoRA 检查点由 `looplora.deferred` 调用 vLLM 评测，两个 prompt 方法由 `looplora.prompt_evaluation` 评测。 [固定模型与数据](../../experiments/trace-crg-seven-methods-seed11/README.md#evaluation-protocol)

Prompt 实卡预检核对输入嵌入、HiDe 词表残差、阶段切换和缓存生成。TRACE 配对深度预检用真实谱分段检查点核对目标 token 的对数概率以及后两轮谱段的作用。 [Prompt 实卡预检](../../experiments/trace-crg-seven-methods-seed11/prompt-vllm-preflight.json) · [TRACE 谱分段复现核验](../../experiments/trace-spectral-vllm-seed11/review.md)
