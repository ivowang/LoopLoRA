# 用 vLLM 评测 Ouro 的逐轮残差 InfLoRA

TRACE 阶段评测以 vLLM 0.18.0 的原生 Ouro 为基础。每个评测进程只使用一张卡，按固定的两轮或四轮初始化引擎。原生 Ouro 为每一轮维护独立的注意力缓存。输入沿用仓库的 prompt token ID、截断长度和每任务生成上限，输出沿用仓库的解码、面板和评分。 [文档索引](../README.md) · [逐轮残差对照结果](../studies/residual-inflora/README.md)

检查点加载时，静态适配器的更新合入共享 Q/V 权重。逐轮残差按原评测的低秩乘法和加法顺序处理，在 RoPE 和注意力写入 KV 前应用于 Q/V。K 权重、FFN 和其他 Ouro 权重共用。每轮系数使用训练时的定义。进程可用同一个固定深度引擎评测多个阶段，阶段切换时从原始模型权重重建共享投影。

同一份冻结参考和同一 vLLM 配方适用于两个官方顺序。两顺序的静态 InfLoRA 读入原归档检查点，和新方法一起生成两轮面板及四轮完整测试结果。新方法使用种子 11、每任务遍历五次、共享因子学习率 \(5\times10^{-4}\) 和原配方的 rank 8。逐轮修正使用每投影最多两个方向、20% 共享热身和预先固定的系数学习率 \(2.5\times10^{-3}\)。

## 运行

新阶段配方设置 `eval_backend: vllm` 和 `deferred_evaluation: true`。未指定后端的旧配置使用原评测实现。训练沿用 PyTorch。vLLM 每卡默认预留 85% 显存，连续批处理最多 128 条序列和每步 8192 个 token。进程共享基础权重与各轮的 KV 池配置，逐轮分开存放 K/V。跨请求前缀缓存关闭，使每个阶段从自己的模型状态计算 KV。

先用仓库固定 Python 环境。vLLM 评测额外依赖 `vllm==0.18.0`。Ouro 权重和数据准备沿用原配方。 [环境与数据复现](reproduce-spectral-looplora.md)

~~~bash
export PYTHONPATH="$PWD:/root/.cache/looplora/vendor"
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=2
runner=experiments/trace-inflora-residual-vllm-seed11/runner.py
output=/data0/ziyi/looplora/trace-inflora-residual-vllm-seed11
python "$runner" prepare --output "$output" \
  --manifest /root/.cache/looplora/data/trace-seed11/manifest.json \
  --cache-dir /root/.cache/looplora/hf/hub \
  --checkpoint-roots /data0/ziyi/looplora/spectral-20261203/formal \
    /data0/ziyi/looplora/trace-order2-seed11-20261205/formal
python "$runner" run --output "$output" --gpu-limit 4
~~~

准备阶段核验原始模型及静态 InfLoRA 的阶段文件 SHA-256。运行器生成两种深度的冻结参考，安排顺序训练和已完成阶段的评测，并汇总每组 `results.json`。评测记录 vLLM 版本、权重及源码摘要、样本 ID、生成 token 数和耗时。重启运行器时，已提交的阶段和完成的评测分片可继续复用。

GPU 对照用同一检查点和真实 TRACE 提示计算 HF 和 vLLM 的贪心序列及目标 log probability 差异。逐轮探针还检查同一 vLLM 引擎切换阶段后能复原输出。不同 attention、归一化和矩阵乘内核会带来 BF16 数值差异，正式比较统一使用 vLLM。

两条顺序各有一份阶段评测文档，覆盖两种方法和两个推理深度的全部阶段 × 任务组合。 [结果与阶段矩阵](../studies/residual-inflora/README.md) · [从归档重建或补评](../../experiments/trace-inflora-residual-vllm-seed11/README.md#完整阶段矩阵)
