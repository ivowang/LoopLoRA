# vLLM 接入核验

两位互相独立的审查者核对了循环模型、检查点还原和评测协议。重点包括 Q/V 修正在 RoPE 与 KV 写入前应用、按轮使用独立缓存、CUDA Graph 捕获后以原地址更新因子，以及按固定顺序保留输入 token、EOS、样本 ID 和配对面板。有关冻结参考来源和评测环境的发现已纳入实现。另一次独立审查核对了数字卡号修复、现存训练锁及四张卡预算。

## GPU 预检

在同一顺序 2 首阶段静态 InfLoRA 检查点上，每组对照使用来自五个真实任务的 40 条提示。残差组使用加在该检查点上的合成逐轮方向和系数，覆盖只有特定循环轮次应用的 Q/V 路径。生成上限为 12 token，预检同时包含达到 2048 token 总预算的长提示。强制续写使用同一组目标 token 和有效 position ID。

| 方法 | 深度 | HF 与 vLLM 首 token 相同 | 完整序列相同 | 目标 log probability 绝对差 P95 |
| --- | ---: | ---: | ---: | ---: |
| 静态 InfLoRA | 2 | 39/40 | 36/40 | 0.085 |
| 静态 InfLoRA | 4 | 39/40 | 35/40 | 0.070 |
| 合成逐轮残差 | 2 | 38/40 | 31/40 | 0.104 |
| 合成逐轮残差 | 4 | 38/40 | 35/40 | 0.077 |

四组均验证了 CUDA Graph 启用时的 A→B→A 阶段恢复。B 改变生成序列，第二次加载 A 逐条复现原 vLLM 序列。四轮合成残差的两个首 token 分歧出现在 FOMC，对应 HF 候选 logit 的差分别为 0.0625 与 0.125。各组使用 vLLM 的同一套生成和评分协议做正式比较。 [预检原始记录](preflight/)

顺序 2 的实际新方法第 3 阶段检查点也通过了 A→B→A 恢复。两轮以 64 token 为生成上限，四轮以 192 token 为上限。各 40 条提示的首 token 分别有 37 和 39 条一致，目标 log probability 绝对差 P95 分别为 0.071 和 0.075。 [实际两轮检查点对照](preflight/actual-order2-stage3-depth-2.json) · [实际四轮检查点对照](preflight/actual-order2-stage3-depth-4.json)

冻结模型的两轮和四轮评测与旧归档逐任务匹配样本数量和 ID。逐任务耗时之和从 334.75 秒降到 64.58 秒，以及从 2338.55 秒降到 432.50 秒。逐任务计时从 prompt 编码开始，包括评分和样本面板计算。冻结分数的单任务最大差分别为 0.32 和 0.09 个百分点。 [vLLM 冻结参考](frozen-reference.json) · [旧冻结参考](../trace-order1-seed11/frozen-reference.json)

## 正式结果复核

独立复核从原始测试 JSONL 重建了 324 个任务分数和 92 个嵌套面板的有序样本 ID，并核对 64 个评测分片。四组均完成 8 个阶段和 2,220 次更新。相同顺序下，两组的逐阶段训练目标 token、补齐后 token、每遍训练目标 token 和冻结参考均匹配。复核从原始分数重算两轮配对面板、四轮完整测试和四轮配对面板的最终均值、即时习得及 BWT。 [正式结果](../../docs/results/trace-inflora-residual-vllm-seed11/README.md)

## 完整阶段表与顺序诊断

独立审查对照阶段分片、补评日志、检查点和逐任务样本摘要，核对了八张表中的 260 个原评分、252 个补评分数以及 64 个当期任务的加粗位置。阶段表按顺序分别保存。全部补评进程正常退出。 [顺序 1](../../docs/results/trace-inflora-residual-vllm-seed11/order-1-stage-task-matrices.md) · [顺序 2](../../docs/results/trace-inflora-residual-vllm-seed11/order-2-stage-task-matrices.md)

另一位审查员从原始正式分数、回放答对样本 ID 和阶段检查点复算了顺序差分解、按题重抽样区间与共享更新几何。顺序 2 首任务还在同一原生引擎中对照了两组共享更新，独立核验对照的样本身份、正确数和 NLL。 [顺序诊断](../../docs/results/trace-inflora-residual-vllm-seed11/order-sensitivity.md)
