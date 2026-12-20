# 用 vLLM 评测 Ouro

论文主实验固定 `vllm==0.18.0` 和推理深度 4。每个评测进程使用一张 GPU，各轮有独立的 KV 缓存。同一 benchmark 的阶段评测共享模型快照、文本截断、生成上限和评分器。TRACE 配对深度补充实验分别初始化深度 2 和 4 的引擎。 [TRACE 复现](../../experiments/trace-native-ce-seed11/README.md) · [CRG 复现](../../experiments/trace-crg-shared-fisher-seed11/README.md#复现) · [TRACE 两顺序复现](../../experiments/trace-spectral-vllm-seed11/README.md)

## 检查点与逐轮投影

- Final Fisher、Multi-depth Fisher、顺序 LoRA、O-LoRA、InfLoRA 与 SD-LoRA 的低秩更新在加载阶段时合入共享 Q/V。每次切换阶段，从同一原始模型权重重建 Q/V。两种 Fisher 基线的摘要用于训练期间的历史正则。
- 早期谱分段实验按轮加载低秩修正，通过两级低秩投影与共享底座更新计算每轮输出。 [历史实现与结果](../../experiments/trace-crg-fisher234-seed11/README.md)
- 两个 prompt 移植通过 vLLM 的输入嵌入接口在原文本前添加 32 个连续位置。HiDe-Prompt 在冻结词表头的 logits 上施加与训练相同的 FP32 低秩残差。 [Prompt 实验协议](../../experiments/trace-crg-seven-methods-seed11/README.md#prompt-methods-on-ouro)

评测关闭跨请求的前缀缓存。在 TRACE 配对深度实验中，深度 2 使用四轮训练轨迹的前两轮。

## 环境与验证

单卡引擎连续批处理上限为 128 条序列、8,192 个 token，默认显存预留比例为 0.85。LoRA 检查点由 `looplora.deferred` 调用 vLLM 评测，两个 prompt 方法由 `looplora.prompt_evaluation` 评测。 [固定模型与数据](../../experiments/trace-crg-seven-methods-seed11/README.md#evaluation-protocol)

共享 LoRA 的两档秩预检逐项核对 vLLM worker 的合并 Q/V 权重，并在相同提示上对照 Transformers BF16 math SDPA 的目标 token 对数概率。Prompt 实卡预检核对输入嵌入、HiDe 词表残差、阶段切换和缓存生成。 [共享 LoRA 实卡预检](../../experiments/trace-crg-shared-fisher-seed11/review.md) · [Prompt 实卡预检](../../experiments/trace-crg-seven-methods-seed11/prompt-vllm-preflight.json)
