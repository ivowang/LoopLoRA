# 训练与 vLLM 评测耗时

Inkling 的单卡训练已通过两套基准的 32 个开发检查点比对。直接索引相对位置并关闭冻结嵌入输出梯度后，三种整模型训练微批的耗时分别缩短 19.4%、5.7% 和 5.8%。下表的双卡计时保留原始观测值。 [单卡训练与实测条件](../inkling-storage.md#实卡计时) · [逐项回执](../preflight/inkling-relative-receipt.json)

下表来自已完成的原生末轮监督轨迹。训练时间从训练进程启动计至训练产物落盘。评测时间为各阶段 vLLM 进程的用时之和，含模型加载、生成、计分和落盘。训练与跨阶段评测可并行。GPU 时间占比使用进程运行时间和占用的显卡数量计算。

| 底座与任务流 | 方法 | 训练占卡 | 优化器循环 | Fisher | 训练总计 | 单卡评测总计 | 训练占 GPU 时间 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Ouro TRACE | LoRA | 1 | 114.7 分 | — | 115.2 分 | 47.9 分 | 70.6% |
| Ouro TRACE | InfLoRA | 1 | 112.5 分 | — | 117.6 分 | 41.0 分 | 74.1% |
| Ouro TRACE | Multi-depth Fisher，秩 8 | 1 | 116.8 分 | 29.7 分 | 147.1 分 | 47.5 分 | 75.6% |
| Ouro TRACE | Multi-depth Fisher，秩 32 | 1 | 117.2 分 | 30.0 分 | 147.8 分 | 44.4 分 | 76.9% |
| Inkling TRACE | LoRA | 2 | 457.3 分 | — | 461.0 分 | 97.4 分 | 90.4% |
| Inkling CRG | Multi-depth Fisher，秩 8 | 2 | 182.8 分 | 208.6 分 | 395.2 分 | 52.4 分 | 93.8% |

Inkling TRACE LoRA 的 MeetingBank、20Minuten 和 Py150 合计占优化器循环约 77%。按已锁定的数据顺序、批量和 token 上限复算，TRACE 的真实张量填充率约 0.85%。MeetingBank 的 3,550 个微批里有 2,830 个单样本批。使用更大的微批涉及显存限额和梯度累积的复核。Inkling CRG 的秩 8 Multi-depth Fisher 中，Fisher 占优化器与标定总时长约 53%。 [批处理和训练循环](../../../looplora/training.py) · [多读出标定](../../../looplora/shared_fisher.py)

## Inkling 首批 16 条轨迹的训练开销

下表覆盖六种非 Fisher 基线与两档 Multi-depth Fisher。另行归档的 [Final Fisher 与额外读出对照](../../inkling-fisher-ablation-seed11/README.md)未计入本表。

16 条训练轨迹共占用 134.15 GPU 小时，其中 TRACE 84.66，CRG 49.48。按各次运行的实际占卡数乘以从启动日志到 `training.json` 写入的时间计算，排除排队、开发预检和 vLLM 评测。两列总用时均含模型加载、标定、保存和方法特有的统计计算。优化列只累计监督训练循环。不同运行使用的卡数与优化实现见[单卡训练说明](../inkling-storage.md)，因此应结合实际占卡解读这些时间。

| 方法 | TRACE 卡数 | 优化（分） | 总用时（分） | GPU 小时 | CRG 卡数 | 优化（分） | 总用时（分） | GPU 小时 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| LoRA | 2 | 457.3 | 461.0 | 15.37 | 1 | 163.6 | 165.4 | 2.76 |
| O-LoRA | 1 | 424.9 | 427.1 | 7.12 | 1 | 172.1 | 174.0 | 2.90 |
| SD-LoRA | 1 | 436.5 | 438.6 | 7.31 | 1 | 177.4 | 179.3 | 2.99 |
| InfLoRA | 1 | 412.2 | 433.4 | 7.22 | 2 | 172.6 | 196.1 | 6.54 |
| HiDe-Prompt | 1 | 459.9 | 474.3 | 7.90 | 1 | 220.8 | 234.3 | 3.91 |
| CODA-Prompt | 1 | 463.1 | 486.9 | 8.12 | 1 | 227.2 | 242.1 | 4.04 |
| Multi-depth Fisher，秩 8 | 2 | 470.2 | 649.7 | 21.66 | 2 | 182.8 | 395.2 | 13.17 |
| Multi-depth Fisher，秩 32 | 1 | 422.1 | 598.1 | 9.97 | 2 | 184.5 | 395.7 | 13.19 |

TRACE 每条轨迹均为 2,220 次主监督更新、2,049,440 个监督 token。CRG 每条均为 3,000 次主监督更新、859,530 个监督 token。HiDe-Prompt 的[回放校准更新](../README.md#hide-prompt-校准更新)另计，耗时包含在总用时内。秩 8 和秩 32 Multi-depth Fisher 在 CRG 上的标定分别用了 208.6、207.4 分钟，均超过各自的优化器循环时间。 [原始计时、设备和训练记录摘要](efficiency/inkling-training-times.json)

## Inkling TRACE 的两种秩与训练耗时

两个版本的配置文件仅有秩和输出目录不同。秩 8 每阶段更新 835,584 个参数，秩 32 更新 3,342,336 个参数。两者共用样本顺序、任务监督和 Fisher 预算。秩 8 在双卡上训练了 649.7 分钟，秩 32 使用优化后的单卡实现，耗时 598.1 分钟，均含加载和落盘。设备放置与训练实现也发生了变化，这两次运行无法单独估计秩对耗时的影响。

| 阶段任务 | 更新步数 | 训练目标 token | 秩 8 优化（分） | 秩 32 优化（分） | 秩 8 标定（分） | 秩 32 标定（分） | 秩 8 训练 CE | 秩 32 训练 CE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| C-STANCE | 315 | 10,000 | 23.3 | 21.7 | 21.4 | 20.9 | 0.3009 | 0.2534 |
| FOMC | 315 | 10,000 | 23.0 | 21.3 | 20.5 | 20.5 | 0.3111 | 0.2836 |
| MeetingBank | 315 | 475,820 | 180.7 | 160.3 | 28.0 | 26.9 | 1.1635 | 1.0895 |
| Py150 | 315 | 70,620 | 87.8 | 76.6 | 22.5 | 22.2 | 0.6452 | 0.5696 |
| ScienceQA | 315 | 1,126,935 | 40.0 | 37.3 | 21.2 | 20.8 | 0.7504 | 0.6416 |
| NumGLUE-cm | 50 | 1,760 | 3.7 | 3.2 | 19.6 | 20.4 | 1.1379 | 0.7671 |
| NumGLUE-ds | 280 | 10,610 | 20.3 | 18.3 | 19.5 | 19.9 | 0.6964 | 0.6253 |
| 20Minuten | 315 | 343,695 | 91.5 | 83.4 | 22.9 | 21.9 | 1.1696 | 1.1516 |
| 合计 | 2,220 | 2,049,440 | 470.2 | 422.1 | 175.6 | 173.6 | — | — |

ScienceQA 的监督 token 最多，MeetingBank 的优化器循环用时最长。训练还会处理提示词，并受每个微批的最长序列限制。表中 CE 为五个 epoch 内按目标 token 加权的阶段均值。秩 32 的阶段平均训练 CE 在八个任务上都更低。泛化和遗忘分别由评测矩阵的对角线和后续各行衡量。

标定样本另含 53,038 个目标位置，每个位置在第 2、3 轮分别采样三次。每阶段检查 24 个投影的历史因子和 Fisher 摘要，核对旧状态保持逐位不变，并按样本清单复核每轮训练和标定的目标 token 数。 [秩 8 逐阶段统计](efficiency/inkling-trace-ours-rank8-training.json) · [秩 32 逐阶段统计](efficiency/inkling-trace-ours-rank32-training.json) · [检查点核验](../../trace-crg-shared-fisher-seed11/report.py)

## GPU 利用率

2026 年 12 月 15 日 10:26 起，在两个 Inkling 训练任务并行时，每卡采样 55 次 `nvidia-smi utilization.gpu`。此指标表示采样周期内 GPU 有内核运行的时间比例。GPU 0、1 运行 TRACE 秩 8 Multi-depth Fisher，GPU 2、3 运行 CRG InfLoRA。循环核部署在每对卡的第一张，其余解码层部署在第二张。 [Inkling 训练放置](../../../looplora/inkling.py)

| GPU | 平均内核活跃率 | 利用率为零的采样比例 |
| --- | ---: | ---: |
| 0 | 53.9% | 0% |
| 1 | 9.5% | 58% |
| 2 | 50.8% | 0% |
| 3 | 16.0% | 44% |

原始采样保存在数据盘的 `trace-native-ce-seed11/gpu-samples-20261215.csv`。

2026 年 12 月 15 日 21:32 至 21:35，单卡等价性预检期间每秒采样一次，共 181 次。下表用于定位低活跃时段。各卡承担的模型、任务和计算阶段不同，不能用活跃率之比估算训练加速比。

| GPU | 采样期间的任务 | 平均内核活跃率 | 零活跃采样 | 平均功率 |
| --- | --- | ---: | ---: | ---: |
| 0 | Inkling 两阶段开发集训练重放，多种方法 | 70.0% | 9/181 | 213.6 W |
| 1 | Ouro TRACE，CODA-Prompt，MeetingBank | 97.9% | 0/181 | 346.3 W |
| 2 | Inkling CRG，秩 32 Multi-depth Fisher，jugs 标定，循环核 | 28.5% | 0/181 | 81.0 W |
| 3 | 同一 jugs 标定，首尾解码层 | 7.6% | 98/181 | 65.8 W |

单卡方案保持原有权重值、激活检查点、训练批次和算子，减少跨设备等待，并允许其他训练或评测独立占用空出的卡。原始观测保存在数据盘的 `trace-native-ce-seed11/performance/inkling-single-canary.csv`。 [单卡微批计时与逐位核验](../inkling-storage.md#原尺寸模型上的实测)

15:02 起的另一组 60 次采样中，GPU 0、1 分别承担 Inkling TRACE 的 MeetingBank Fisher 标定中的循环核和其他解码层，平均内核活跃率为 52.1% 和 10.0%。同时训练 Ouro SD-LoRA 与 HiDe-Prompt 的 GPU 2、3 分别为 96.8% 和 98.2%。该组采样保存在 `trace-native-ce-seed11/performance/gpu-samples-20261215-inkling-trace-fisher.csv`。

### 单卡训练接入正式队列

2026 年 12 月 15 日晚，GPU 0 完成 HiDe-Prompt 评测后接入 Inkling TRACE 的单卡 InfLoRA 训练。GPU 1 在训练 Ouro CODA-Prompt 的 20Minuten，GPU 2 和 3 仍在执行 Inkling CRG 秩 32 Multi-depth Fisher 的 `string_manipulation` 标定。下表按上海时间记录两个观测窗口。每张卡每秒采一次，共 100 次，零活跃次数指 `utilization.gpu` 报告 0% 的采样数。

| 采样开始 | GPU | 工作 | 平均内核活跃率 | 零活跃次数 | 平均功率 |
| --- | ---: | --- | ---: | ---: | ---: |
| 22:52:53 | 0 | Ouro HiDe-Prompt 第 7 阶段 vLLM 评测 | 96.2% | 2 | 367.6 W |
| 22:52:53 | 1 | Ouro CODA-Prompt 训练 | 95.0% | 1 | 347.0 W |
| 22:52:53 | 2 | Inkling 双卡标定，循环核 | 29.5% | 1 | 107.8 W |
| 22:52:53 | 3 | Inkling 双卡标定，首尾解码层 | 8.8% | 50 | 67.3 W |
| 23:04:31 | 0 | Inkling InfLoRA 在 C-STANCE 上单卡训练 | 70.1% | 1 | 216.5 W |
| 23:04:31 | 1 | Ouro CODA-Prompt 训练 | 98.2% | 0 | 355.8 W |
| 23:04:31 | 2 | Inkling 双卡标定，循环核 | 31.4% | 1 | 110.4 W |
| 23:04:31 | 3 | Inkling 双卡标定，首尾解码层 | 8.3% | 53 | 70.6 W |

两个窗口中 GPU 3 的零活跃采样均占一半以上，GPU 0 上的 vLLM 在第一个窗口中持续活跃。训练与标定的输入长度、算子和反传次数不同，表中的百分数只用于定位等待时段。真实训练吞吐量以完成的优化步和耗时衡量。 [评测期间原始采样](efficiency/gpu-samples-20261215-ouro-inkling-under-load.csv) · [单卡训练期间原始采样](efficiency/gpu-samples-20261215-inkling-inflora-stance.csv)

### 四个训练任务并行

12 月 15 日 23:51，Inkling CRG 秩 32 Multi-depth Fisher 在最后一个任务 `ab` 上做双卡标定。标定与训练完成后，原来的两张卡各自启动一个 Inkling TRACE 训练。12 月 16 日 00:01 起，四张卡各有 100 次采样，均未观察到整次采样的利用率为零。GPU 2 的第二个窗口包含冻结查询计算和提示训练。

| 采样开始 | GPU | 工作 | 平均内核活跃率 | 零活跃次数 | 平均功率 |
| --- | ---: | --- | ---: | ---: | ---: |
| 23:51:31 | 0 | Inkling InfLoRA，MeetingBank | 93.6% | 0 | 278.4 W |
| 23:51:31 | 1 | Ouro 无 Fisher，MeetingBank | 97.5% | 0 | 370.8 W |
| 23:51:31 | 2 | Inkling 双卡标定，循环核 | 30.5% | 1 | 100.6 W |
| 23:51:31 | 3 | Inkling 双卡标定，首尾解码层 | 8.0% | 58 | 69.1 W |
| 00:01:41 | 0 | Inkling InfLoRA，MeetingBank | 90.7% | 0 | 266.9 W |
| 00:01:41 | 1 | Ouro 无 Fisher，MeetingBank | 97.3% | 0 | 358.3 W |
| 00:01:41 | 2 | Inkling CODA-Prompt，C-STANCE | 84.5% | 0 | 216.8 W |
| 00:01:41 | 3 | Inkling 秩 32 Multi-depth Fisher，C-STANCE | 71.6% | 0 | 202.4 W |

Inkling TRACE 的单卡 InfLoRA 在 C-STANCE、FOMC 的优化器循环分别用时 21.49 和 20.22 分钟，各 315 次更新。双卡 LoRA 的相应计时为 23.82 和 22.04 分钟，双卡秩 8 Multi-depth Fisher 为 23.26 和 23.01 分钟。方法之间的额外计算不同，且表内后两张卡经历了从标定到训练的切换。这里分别报告训练吞吐和采样窗口内的空闲情况，无法据此估算同一方法的加速比。 [切换前 100 次采样](efficiency/gpu-samples-20261215-inkling-inflora-meetingbank.csv) · [切换后 100 次采样](efficiency/gpu-samples-20261216-first-independent.csv)

12 月 16 日 01:26:14 起，四张卡同时运行独立的 Inkling 训练。GPU 0、2、3 分别在 MeetingBank 上训练 InfLoRA、CODA-Prompt 和秩 32 Multi-depth Fisher，GPU 1 在 CRG 的 `base_conversion` 上训练 LoRA。连续 100 次采样中，GPU 0 至 3 的平均活跃率依次为 95.9%、72.1%、85.5%、91.9%，零活跃次数依次为 0、1、2、0。[四路单卡训练的原始采样](efficiency/gpu-samples-20261216-four-inkling.csv)

### 单卡 Fisher 仍有空闲时段

Inkling TRACE 秩 32 Multi-depth Fisher 在 GPU 3 上完成 C-STANCE 的 315 次优化器更新，用时 21.69 分钟。随后在 128 条留出样本上标定第 2 和第 3 轮，两个读出各观察 768 个目标位置，用时 20.94 分钟。单卡训练节省了原先占用的另一张卡，标定仍然耗时。

| 上海时间，12 月 16 日 | GPU 0 | GPU 1 | GPU 2 | GPU 3 | GPU 3 零活跃采样 |
| --- | ---: | ---: | ---: | ---: | ---: |
| [00:23:06，C-STANCE 标定](efficiency/gpu-samples-20261216-inkling-trace-fisher.csv) | 90.5% | 93.5% | 80.5% | 39.5% | 1 / 100 |
| [01:05:17，FOMC 标定](efficiency/gpu-samples-20261216-inkling-trace-fomc-fisher.csv) | 95.2% | 98.7% | 89.3% | 36.6% | 0 / 100 |

两次窗口中 GPU 0 训练 Inkling InfLoRA，GPU 1 训练 Ouro 无 Fisher，GPU 2 训练 Inkling CODA-Prompt。GPU 3 在第二个窗口的全部 100 次采样中都观测到计算，平均活跃率只有 36.6%。因此只看零活跃次数会低估等待。短窗口无法代表整个训练阶段。

Ouro TRACE 的秩 8 Multi-depth Fisher 与无 Fisher 对照都完成了 2,220 次更新，覆盖 2,199,155 个监督 token 和 18,438,000 个填充后位置。两条轨迹的优化器循环分别用时 116.80、115.00 分钟。Multi-depth Fisher还用 29.74 分钟标定，约占优化器循环与标定合计时间的 20%。计时不包括 vLLM 评测。

## 引擎复用与训练对照

Ouro 使用 vLLM 0.18.0 和 CUDA Graph，Inkling 使用 vLLM 0.35.0 的 eager 模式。各阶段评测均使用单卡。已完成的单阶段任务中，进程启动至引擎就绪的中位数分别为 Ouro TRACE 45 秒、Inkling TRACE 59 秒、Inkling CRG 60 秒。同一引擎连续读取两个已提交的检查点，可省去第二次启动。实际端到端节省还取决于评测的并行度。 [Ouro 后端](../../../looplora/vllm_backend.py) · [Inkling 后端](../../../looplora/inkling_vllm.py) · [vLLM 调优文档](https://docs.vllm.ai/en/stable/configuration/optimization/)

引擎复用对照在独立目录重评两个完整阶段，逐任务核对原始生成文件的摘要和得分，记录一次启动及总耗时。训练对照使用同一检查点、同一样本和微批次，比较 Inkling 跨卡复用相对位置与 mask 的开销，以及 Ouro 每四个解码层在一个层上保留激活时的显存与用时。对照记录梯度和更新后参数的摘要，Inkling Fisher 对照还核对标定统计和摘要张量。 [vLLM 实卡对照入口](../vllm_stage_reuse.py) · [训练实卡对照入口](../training_efficiency.py)

Inkling 每次向引擎提交至多 64 条请求，引擎允许同时调度至多 128 条序列。复用实卡对照通过后，使用同一个已热身的引擎和 `string_manipulation` 的完整测试行，比较提交批量 64 和 128 的耗时及逐条生成匹配情况。 [Inkling 请求批处理](../../../looplora/inkling_vllm.py)

## 已完成的训练提速对照

两边各热身一次，再按 A/B/B/A 测量。每次从同一已提交的检查点和同一阶段种子开始。下表时间为每个设定在热身结束后两次测量的中位数。

| 对照 | 实卡测量 | 逐位核验 |
| --- | --- | --- |
| Inkling CRG `cryptarithm`，跨卡复用 mask 和相对位置 | 16 条训练样本的更新用时 4.35 → 4.48 秒，两条样本的 Fisher 标定用时 20.88 → 18.96 秒 | 梯度、更新后参数与 Fisher 摘要全部一致 |
| Ouro TRACE `MeetingBank`，6 个共享解码层保留激活 | 16 条 2,048 token 样本的更新用时 10.54 → 9.85 秒，GPU 峰值分配 6.93 → 21.53 GiB | 两个设定内各自的重复运行都出现不同的梯度和参数摘要。损失、token 数和更新步数一致 |

Inkling 的标定样本量为两条，速度结果只覆盖该对照。Ouro 在同一张卡复测，使用最后一次原设定为参照。另一次原设定与它的梯度相对 L2 差为 1.00%，两次保留激活的对照与它分别相差 0.85%、0.90%。同批更新的中位用时为 10.42 → 9.75 秒。一次更新的对照只能衡量这组样本的数值波动和用时。完整训练目前使用封存配方。 [Inkling 实卡回执](efficiency/inkling-train.json) · [Ouro 初测](efficiency/ouro-train.json) · [Ouro 同卡复测](efficiency/ouro-train-repeat.json)

## 已完成的 vLLM 提速对照

Inkling CRG 的秩 8 Multi-depth Fisher 在一个引擎上重评第 7、8 阶段，全部 8,000 条生成与原始归档逐条一致，得分一致。引擎初始化一次，用时 39.57 秒，两阶段的复用评测用时 382.55 秒。历史的独立进程在同一张卡上合计用时 473.39 秒，计时包含各进程启动和退出。两次统计的起止点及服务器负载不同，回执记录实际时间与初始化次数。 [Inkling vLLM 实卡回执](efficiency/inkling-reuse.json)

Ouro TRACE 的秩 8 Multi-depth Fisher 同样复用引擎重评第 7、8 阶段，15,588 条生成与原始归档逐条一致，得分一致。初始化一次，用时 46.28 秒，两阶段共用时 592.28 秒。历史独立进程在 GPU 3 合计用时 634.8 秒，复用实测在 GPU 2。 [Ouro vLLM 实卡回执](efficiency/ouro-reuse.json)

Inkling TRACE 的顺序 LoRA 在 GPU 3 上共用一个引擎重评第 3、4 阶段。两行各含 7,794 个样本，全部 15,588 条生成和 16 个任务分数均与独立评测一致。引擎初始化耗时 34.25 秒，两阶段合计耗时 1,329.41 秒。此前在 GPU 2 上分别启动两个进程，从各自启动到最后一项分数写入合计 1,372.60 秒。两轮实测的显卡与计时范围不同。 [Inkling TRACE 一致性回执](efficiency/inkling-trace-reuse.json)

在 `string_manipulation` 的 400 条测试请求上，提交批量 64 的中位时间为 12.05 秒，两次复测均逐条匹配原始生成。批量 128 的中位时间为 10.55 秒，每次有 344 条匹配原始生成，另有 56 条的生成文本或结束原因不同。正式评测的提交批量为 64。 [批量与匹配计数](efficiency/inkling-reuse.json)

TRACE 的两条完整轨迹显示，评测的逐任务耗时主要花在生成请求上。Ouro O-LoRA 的生成请求耗时为 35.65 / 38.39 分钟，Inkling 顺序 LoRA 为 87.29 / 89.15 分钟。分母包括 token 化、解码、计分和逐条预测写入，引擎启动单独计时。MeetingBank 和 Py150 合计约占两个运行生成时间的 74% 和 81%。 [逐任务耗时及日志摘要](efficiency/trace-vllm-timing.json)

Fisher 对照还提供冻结前置层复用选项。同一批输入上的多组读出探针共享前置层输出，各组按原配方计算循环核、采样得分梯度和更新摘要。在 GPU 2、3 上使用正式 Inkling 权重及四条 FOMC 标定样本，热身后的标定中位时间由 36.00 降至 34.44 秒，降幅 4.31%。每次复用命中 120 个前置层调用，梯度、更新后的适配器与 Fisher 摘要均通过逐张量一致性核验。 [前置层复用对照入口](../training_efficiency.py) · [双卡实测回执](efficiency/inkling-fisher-prelude.json)

同一读出的多个 Fisher 探针可以共享一次前向。各探针使用各自的输出投影和采样序列，分别计算梯度后按原顺序更新摘要。GPU 2、3 使用 MeetingBank 的正式 Inkling 检查点和四条标定样本，输入长度为 911、2,048、336 和 1,380 个 token。热身后各测两次，标定中位耗时由 46.94 降至 36.38 秒，降幅 22.51%。主卡峰值分配由 32.23 升至 33.25 GiB。两种实现的 24 次探针观测及其采样 token、梯度、随机状态和 Fisher 摘要完全一致。正式训练使用封存配方。 [同读出前向复用入口](../fisher_forward_efficiency.py) · [双卡实测回执](efficiency/inkling-fisher-forward.json)

## 正式评测中的引擎复用

表中每个链接对应一次引擎启动，标明评测的阶段范围、物理 GPU 编号和分钟数。合计仅覆盖共用引擎的阶段，其余阶段各自启动一次。点击方法名可查看经逐条核验的完整矩阵。原始的阶段记录与预测文件均按任务分别归档。

| 任务流 | 方法 | 各组回执（阶段 · 卡号 · 分钟） | 复用组耗时（分） | 单独评测的阶段 |
| --- | --- | --- | ---: | --- |
| Ouro TRACE | [O-LoRA](ouro-trace/o-lora.md) | [1–3 · GPU 2 · 17.84](efficiency/ouro-o-lora-grouped-1-3.json) / [4–7 · GPU 2 · 17.72](efficiency/ouro-o-lora-grouped-4-7.json) | 35.56 | 8 |
| Ouro TRACE | [SD-LoRA](ouro-trace/sd-lora.md) | [1–2 · GPU 3 · 13.61](efficiency/ouro-sd-lora-grouped-1-2.json) / [3–6 · GPU 2 · 19.24](efficiency/ouro-sd-lora-grouped-3-6.json) / [7–8 · GPU 2 · 10.19](efficiency/ouro-sd-lora-grouped-7-8.json) | 43.04 | — |
| Ouro TRACE | [HiDe-Prompt](ouro-trace/hide-prompt.md) | [3–6 · GPU 0 · 22.58](efficiency/ouro-trace-hide-prompt-grouped-3-6.json) / [7–8 · GPU 0 · 12.09](efficiency/ouro-trace-hide-prompt-grouped-7-8.json) | 34.68 | 1、2 |
| Ouro TRACE | [CODA-Prompt](ouro-trace/coda-prompt.md) | [1–4 · GPU 0 · 21.89](efficiency/ouro-trace-coda-prompt-grouped-1-4.json) / [5–8 · GPU 0 · 24.50](efficiency/ouro-trace-coda-prompt-grouped-5-8.json) | 46.39 | — |
| Ouro TRACE | [无 Fisher](ouro-trace/without-fisher.md) | [3–5 · GPU 1 · 15.13](efficiency/ouro-trace-without-fisher-grouped-3-5.json) / [6–8 · GPU 1 · 13.97](efficiency/ouro-trace-without-fisher-grouped-6-8.json) | 29.10 | 1、2 |
| Ouro TRACE | [Final Fisher（4）](ouro-trace/final-fisher.md) | [2–5 · GPU 1 · 21.87](efficiency/ouro-trace-final-fisher-grouped-2-5.json) / [7–8 · GPU 1 · 9.79](efficiency/ouro-trace-final-fisher-grouped-7-8.json) | 31.65 | 1、6 |
| Ouro TRACE | [Fisher(2,4)](ouro-trace/fisher24.md) | [3–6 · GPU 0 · 20.07](efficiency/ouro-trace-fisher24-grouped-3-6.json) | 20.07 | 1、2、7、8 |
| Inkling TRACE | [O-LoRA](inkling-trace/o-lora.md) | [6–8 · GPU 2 · 34.20](efficiency/inkling-trace-o-lora-grouped-6-8.json) | 34.20 | 1、2、3、4、5 |
| Inkling TRACE | [SD-LoRA](inkling-trace/sd-lora.md) | [2–5 · GPU 2 · 46.76](efficiency/inkling-trace-sd-lora-grouped-2-5.json) / [6–8 · GPU 2 · 35.31](efficiency/inkling-trace-sd-lora-grouped-6-8.json) | 82.07 | 1 |
| Inkling TRACE | [InfLoRA](inkling-trace/inflora.md) | [2–5 · GPU 1 · 44.48](efficiency/inkling-trace-inflora-grouped-2-5.json) / [6–8 · GPU 1 · 31.10](efficiency/inkling-trace-inflora-grouped-6-8.json) | 75.58 | 1 |
| Inkling TRACE | [HiDe-Prompt](inkling-trace/hide-prompt.md) | [1–4 · GPU 1 · 49.19](efficiency/inkling-trace-hide-prompt-grouped-1-4.json) | 49.19 | 5、6、7、8 |
| Inkling TRACE | [CODA-Prompt](inkling-trace/coda-prompt.md) | [1–4 · GPU 2 · 52.38](efficiency/inkling-trace-coda-prompt-grouped-1-4.json) / [7–8 · GPU 3 · 29.22](efficiency/inkling-trace-coda-prompt-grouped-7-8.json) | 81.60 | 5、6 |
| Inkling TRACE | [Multi-depth Fisher，秩 8](inkling-trace/ours-rank8.md) | [4–6 · GPU 1 · 31.75](efficiency/inkling-trace-ours-rank8-grouped-4-6.json) / [7–8 · GPU 1 · 21.18](efficiency/inkling-trace-ours-rank8-grouped-7-8.json) | 52.93 | 1、2、3 |
| Inkling TRACE | [Multi-depth Fisher，秩 32](inkling-trace/ours-rank32.md) | [1–4 · GPU 1 · 45.43](efficiency/inkling-trace-ours-rank32-grouped-1-4.json) / [5–8 · GPU 1 · 42.78](efficiency/inkling-trace-ours-rank32-grouped-5-8.json) | 88.21 | — |
| Inkling CRG | [LoRA](inkling-crg/lora.md) | [4–7 · GPU 3 · 21.00](efficiency/inkling-crg-lora-grouped-4-7.json) / [8–10 · GPU 3 · 16.21](efficiency/inkling-crg-lora-grouped-8-10.json) | 37.21 | 1、2、3 |
| Inkling CRG | [O-LoRA](inkling-crg/o-lora.md) | [2–5 · GPU 3 · 23.56](efficiency/inkling-crg-o-lora-grouped-2-5.json) / [6–8 · GPU 3 · 12.43](efficiency/inkling-crg-o-lora-grouped-6-8.json) | 35.99 | 1、9、10 |
| Inkling CRG | [SD-LoRA](inkling-crg/sd-lora.md) | [1–4 · GPU 0 · 28.58](efficiency/inkling-crg-sd-lora-grouped-1-4.json) / [6–8 · GPU 0 · 14.87](efficiency/inkling-crg-sd-lora-grouped-6-8.json) / [9–10 · GPU 0 · 12.35](efficiency/inkling-crg-sd-lora-grouped-9-10.json) | 55.80 | 5 |
| Inkling CRG | [InfLoRA](inkling-crg/inflora.md) | [1–2 · GPU 2 · 12.96](efficiency/inkling-crg-inflora-grouped-1-2.json) / [3–6 · GPU 2 · 22.20](efficiency/inkling-crg-inflora-grouped-3-6.json) / [7–10 · GPU 2 · 15.86](efficiency/inkling-crg-inflora-grouped-7-10.json) | 51.02 | — |
| Inkling CRG | [HiDe-Prompt](inkling-crg/hide-prompt.md) | [1–4 · GPU 3 · 33.75](efficiency/inkling-crg-hide-prompt-grouped-1-4.json) / [5–7 · GPU 3 · 23.89](efficiency/inkling-crg-hide-prompt-grouped-5-7.json) / [8–10 · GPU 3 · 16.50](efficiency/inkling-crg-hide-prompt-grouped-8-10.json) | 74.14 | — |
| Inkling CRG | [CODA-Prompt](inkling-crg/coda-prompt.md) | [1–3 · GPU 1 · 28.90](efficiency/inkling-crg-coda-prompt-grouped-1-3.json) / [5–6 · GPU 1 · 15.21](efficiency/inkling-crg-coda-prompt-grouped-5-6.json) / [7–8 · GPU 0 · 14.10](efficiency/inkling-crg-coda-prompt-grouped-7-8.json) / [9–10 · GPU 2 · 13.24](efficiency/inkling-crg-coda-prompt-grouped-9-10.json) | 71.45 | 4 |
| Inkling CRG | [Multi-depth Fisher，秩 32](inkling-crg/ours-rank32.md) | [1–4 · GPU 0 · 20.95](efficiency/inkling-crg-ours-rank32-grouped-1-4.json) / [5–7 · GPU 0 · 14.88](efficiency/inkling-crg-ours-rank32-grouped-5-7.json) / [8–10 · GPU 1 · 9.47](efficiency/inkling-crg-ours-rank32-grouped-8-10.json) | 45.30 | — |
