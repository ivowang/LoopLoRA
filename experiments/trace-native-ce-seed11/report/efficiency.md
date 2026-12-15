# 训练与 vLLM 评测耗时

下表来自已完成的原生末轮监督轨迹。训练时间从训练进程启动计至训练产物落盘。评测时间为各阶段 vLLM 进程的用时之和，含模型加载、生成、计分和落盘。训练与跨阶段评测可并行。GPU 时间占比使用进程运行时间和占用的显卡数量计算。

| 底座与任务流 | 方法 | 训练占卡 | 优化器循环 | Fisher | 训练总计 | 单卡评测总计 | 训练占 GPU 时间 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Ouro TRACE | LoRA | 1 | 114.7 分 | — | 115.2 分 | 47.9 分 | 70.6% |
| Ouro TRACE | InfLoRA | 1 | 112.5 分 | — | 117.6 分 | 41.0 分 | 74.1% |
| Ouro TRACE | Ours，秩 8 | 1 | 116.8 分 | 29.7 分 | 147.1 分 | 47.5 分 | 75.6% |
| Ouro TRACE | Ours，秩 32 | 1 | 117.2 分 | 30.0 分 | 147.8 分 | 44.4 分 | 76.9% |
| Inkling TRACE | LoRA | 2 | 457.3 分 | — | 461.0 分 | 97.4 分 | 90.4% |
| Inkling CRG | Ours，秩 8 | 2 | 182.8 分 | 208.6 分 | 395.2 分 | 52.4 分 | 93.8% |

Inkling TRACE LoRA 的 MeetingBank、20Minuten 和 Py150 合计占优化器循环约 77%。按已锁定的数据顺序、批量和 token 上限复算，TRACE 的真实张量填充率约 0.85%。MeetingBank 的 3,550 个微批里有 2,830 个单样本批。使用更大的微批涉及显存限额和梯度累积的复核。Inkling CRG 的秩 8 Ours 中，Fisher 占优化器与标定总时长约 53%。 [批处理和训练循环](../../../looplora/training.py) · [多读出标定](../../../looplora/shared_fisher.py)

## GPU 利用率

2026 年 12 月 15 日 10:26 起，在两个 Inkling 训练任务并行时，每卡采样 55 次 `nvidia-smi utilization.gpu`。此指标表示采样周期内 GPU 有内核运行的时间比例。GPU 0、1 运行 TRACE 秩 8 Ours，GPU 2、3 运行 CRG InfLoRA。循环核部署在每对卡的第一张，其余解码层部署在第二张。 [Inkling 训练放置](../../../looplora/inkling.py)

| GPU | 平均内核活跃率 | 利用率为零的采样比例 |
| --- | ---: | ---: |
| 0 | 53.9% | 0% |
| 1 | 9.5% | 58% |
| 2 | 50.8% | 0% |
| 3 | 16.0% | 44% |

原始采样保存在数据盘的 `trace-native-ce-seed11/gpu-samples-20261215.csv`。

## 引擎复用与训练对照

Ouro 使用 vLLM 0.18.0 和 CUDA Graph，Inkling 使用 vLLM 0.35.0 的 eager 模式。各阶段评测均使用单卡。已完成的单阶段任务中，进程启动至引擎就绪的中位数分别为 Ouro TRACE 45 秒、Inkling TRACE 59 秒、Inkling CRG 60 秒。同一引擎连续读取两个已提交的检查点，可省去第二次启动。实际端到端节省还取决于评测的并行度。 [Ouro 后端](../../../looplora/vllm_backend.py) · [Inkling 后端](../../../looplora/inkling_vllm.py) · [vLLM 调优文档](https://docs.vllm.ai/en/stable/configuration/optimization/)

引擎复用对照在独立目录重评两个完整阶段，逐任务核对原始生成文件的摘要和得分，记录一次启动及总耗时。训练对照使用同一检查点、同一样本和微批次，比较 Inkling 跨卡复用相对位置与 mask 的开销，以及 Ouro 每四个解码层在一个层上保留激活时的显存与用时。对照记录梯度和更新后参数的摘要，Inkling Fisher 对照还核对标定统计和摘要张量。 [vLLM 实卡对照入口](../vllm_stage_reuse.py) · [训练实卡对照入口](../training_efficiency.py)

Inkling 每次向引擎提交至多 64 条请求，引擎允许同时调度至多 128 条序列。复用实卡对照通过后，使用同一个已热身的引擎和 `string_manipulation` 的完整测试行，比较提交批量 64 和 128 的耗时及逐条生成匹配情况。 [Inkling 请求批处理](../../../looplora/inkling_vllm.py)
