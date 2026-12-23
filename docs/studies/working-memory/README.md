# Working Memory 实验协议

[方法与投影推导](method.md) · [预检与跨引擎数值对照](../../../experiments/working_memory/report/preflight.md) · [复现入口](../../../experiments/working_memory/README.md) · [上一轮基线矩阵](../../README.md#主结果与阶段矩阵) · [论文](../../../paper.md)

## 固定比较

在 Ouro-1.4B 与 Inkling 2 Mini Base 上分别跑 Ours、Ours + LoRA、Ours + InfLoRA。每组完整经历 TRACE 顺序 1 和 CRG Algorithmic，训练种子 11。每条轨迹从原始底座和零控制器开始。组合组不复用已经训好的基线权重。原有 LoRA、InfLoRA、Final Fisher 和 Multi-depth Fisher 的相同种子结果用于比较。

| 设定 | TRACE | CRG Algorithmic |
| --- | ---: | ---: |
| 任务数 | 8 | 10 |
| 训练样本合计 | 7,047 | 16,000 |
| 每任务轮数 | 5 | 3 |
| 每条轨迹的样本使用次数 | 35,235 | 48,000 |
| 优化步数 | 2,220 | 3,000 |
| 每阶段测试样本数 | 7,794 | 4,000 |
| 每条轨迹的生成与计分数 | 62,352 | 40,000 |
| 每条轨迹的矩阵 | 8 × 8 | 10 × 10 |

TRACE 依次训练 C-STANCE、FOMC、MeetingBank、Py150、ScienceQA、NumGLUE-cm、NumGLUE-ds、20Minuten。CRG 依次训练 base_conversion、binary_alternation、binary_matrix、caesar_cipher、cryptarithm、isomorphic_strings、jugs、rotate_matrix、string_manipulation、ab。数据清单、每任务样本上限、分批与评分器分别继承[末轮监督实验](../../../experiments/trace-native-ce-seed11/README.md)和[Ouro CRG](../../../experiments/crg-algorithmic-seed11/README.md)。

## 训练与资源

| 底座 | $D$ | $h$ | $p$ | 仅控制器 | 加秩 8 LoRA | 加秩 8 InfLoRA 的上限 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Ouro | 4 | 2,048 | 256 | 1,572,864 | 3,145,728 | 2,359,296 |
| Inkling | 3 | 2,304 | 120 | 829,440 | 1,665,024 | 1,222,656 |

上表为每阶段训练参数。键维度取使控制器不超过秩 8 LoRA 参数量的最大整数。历史统计量和固定随机投影另计。三组都需要一次冻结提示特征提取，其结果可按原始提示复用。

- 全长上限 2,048，有效批 16，按有效批答案 token 数归一化。Ouro 微批最多 16 条、8,192 个填充后 token。Inkling 在 TRACE 最多 8 条、CRG 最多 16 条，均不超过 2,080 个填充后 token。
- BF16 底座，控制器 FP32，AdamW 零权重衰减，所有可训练参数一起裁剪至梯度范数 1，任务边界重建优化器。控制器和 LoRA 的学习率为 $3\times10^{-4}$，InfLoRA 为 $5\times10^{-4}$。三组共享累计预算 $\epsilon=0.02$，不利用测试分数调整。
- 两基准只在原生末轮监督。InfLoRA 复用基线每任务至多 128 条标定样本及能量阈值调度。训练仅访问当前任务的训练及相应标定分片。独立冻结特征预计算不拟合模型，不做跨样本中心化。
- 推理使用单卡 vLLM、贪心解码，禁用前缀缓存。3417 是原协议用于抽取评测子集的种子，正式测试用全集。两套底座使用 eager 模式，便于逐步分配控制量。原 Inkling 已使用 eager，Ouro 基线使用 vLLM 默认图执行设置。按请求和实际 token 位置设置控制量，提示末位置和生成位置生效。每次更换检查点重新装入适配器并生成当前控制量。阶段结束后评测全部任务，含尚未学习的任务。
- 限本机 GPU 0–3。Inkling 使用已核验的单卡无损存储路径。SwanLab 项目为 `loora`。大文件保存在数据盘，主分支保留方法、配置、训练摘要、计分记录与检查点哈希。

## 核验与汇报

启动前独立审查方法、训练实现与 vLLM 路径。先用开发样本核实零初始化恒等、监督位置、梯度、约束、恢复、不同长度请求的条件与两种引擎的跨轮注入。正式结果不纳入开发记录。每个正式阶段核对样本 ID 摘要、条数、训练步数、监督 token 数和检查点绑定。最终共 12 张矩阵，108 个训练阶段，31,320 次优化，614,112 条末轮生成。

令 $A_{ij}$ 为学完任务 $i$ 后在任务 $j$ 上的百分制分数，$T$ 为任务数。汇报末行宏平均 $F=\sum_j A_{Tj}/T$、即时分 $I=\sum_j A_{jj}/T$、旧任务后向迁移 $\mathrm{BWT}=\sum_{j<T}(A_{Tj}-A_{jj})/(T-1)$。三者满足 $F=I+(T-1)\mathrm{BWT}/T$。TRACE 使用既有严格 OP，各任务沿用原始指标。CRG 使用逐题校验的 pass@1。每组使用固定预算最后一步，单种子结果不作多种子显著性结论。

## 各底座的实际预算

下表按单条轨迹统计。相同底座和任务流的三组训练共享全部监督样本和答案 token 预算。填充后 token 用于核对有效批、微批划分和截断。最后一列仅适用于 Ours + InfLoRA，按所有原生循环调用统计，每项任务前后各采集一次。

| 底座 | 基准 | 监督 token | 填充后 token | 单次遍历的标定激活数 |
| --- | --- | ---: | ---: | ---: |
| Ouro | TRACE | 2,199,155 | 18,438,000 | 1,834,400 |
| Ouro | CRG | 865,647 | 7,338,480 | 772,844 |
| Inkling | TRACE | 2,049,440 | 15,650,624 | 1,196,244 |
| Inkling | CRG | 859,530 | 7,053,569 | 559,929 |

三组、两底座和两个基准合计 17,921,316 个监督 token。冻结提示前向与预检不计入监督量。沿用各自底座 tokenizer，提示截断规则和任务顺序相同，实际 token 数随底座变化。
