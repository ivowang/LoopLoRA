# 用 vLLM 评测 Ouro

主实验固定 `vllm==0.18.0`。每个评测进程使用一张 GPU 和一个固定推理深度。深度 2 和 4 的进程分别初始化 Ouro，每轮具有自己的 KV 缓存。记录评测器和模型快照的摘要，用锁定的 prompt token ID、截断、生成上限及评分器比较所有阶段。 [主实验与运行](../../experiments/trace-spectral-vllm-seed11/README.md)

## 检查点与逐轮投影

- 谱分段 LoopLoRA 把该轮的谱段沿低秩维拼接，在 Q/V 中进行两次低秩乘法。秩 8 分成四段，每个阶段分支在每轮最多占 2 个方向。八个阶段各包含一个分支，单个投影的逐轮缓冲区容量为 16。
- 顺序 LoRA、O-LoRA、InfLoRA 与 SD-LoRA 的已归档更新在加载阶段时合入共享 Q/V。每次切换阶段，从同一原始模型权重重建 Q/V。
- 深度 2 使用训练轨迹的前两轮。评测入口关闭跨请求前缀缓存，每个检查点重新计算生成所需的 KV。

## 环境与验证

使用固定 Ouro 快照和 TRACE 种子 11 数据。单卡引擎连续批处理上限为 128 条序列、8,192 个 token，默认显存预留比例为 0.85。PyTorch 负责训练，阶段评分通过 `looplora.deferred` 调用 vLLM。 [输入准备](reproduce-spectral-looplora.md#环境与输入)

启动预检在真实谱分段检查点上核对两个后端的目标 token log probability、阶段切换和检查点回放。深度 2 与 4 分别验证关闭后两轮谱段时的读出响应。正式分数统一记录为 vLLM 结果，历史 Transformers 分数可用于观察评测器切换的影响。 [主实验复现](../../experiments/trace-spectral-vllm-seed11/README.md) · [逐轮残差的评测记录](../studies/residual-inflora/README.md)
