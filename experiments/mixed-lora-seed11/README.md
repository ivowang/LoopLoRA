# LoRA + mixed training

该离线联合训练基线从第一步起同时访问一个基准内的全部任务。TRACE 和 CRG 分开训练。每套底座和基准各有一组从冻结底座初始化的普通 LoRA。顺序 LoRA 的对照配置来自 [Ouro TRACE、Inkling TRACE 和 Inkling CRG](../trace-native-ce-seed11/report/) 及 [Ouro CRG](../trace-crg-shared-fisher-seed11/report/summary.json)。[配置与分批](protocol.py) 读取对应的 LoRA 配方，仅更改输出目录。训练、优化器生命周期和检查点逻辑见 [worker.py](worker.py)。

## 结果与复核入口

| 底座 | TRACE 的 8 × 8 矩阵 | CRG 的 10 × 10 矩阵 |
| --- | --- | --- |
| Ouro-1.4B | [各步 OP](report/ouro-trace.md) | [各步 pass@1](report/ouro-crg.md) |
| Inkling 2 Mini Base | [各步 OP](report/inkling-trace.md) | [各步 pass@1](report/inkling-crg.md) |

[同等步数对比](#相同优化步数下的对比) · [最后一步的逐任务分差](report/comparison.md) · [样本数和损失权重](report/supervision.md) · [重复生成](#最后一步的重复生成) · [论文主表](../../paper.md#表-1-两个底座上的最终表现)

四组训练均从提交 `7251743` 启动，分批和训练程序的源码摘要见每组结果中的 `meta.mixed_source`。合计 166,470 条次样本、5,973,772 个监督 token、10,440 次优化更新。主评测包含 36 个检查点、328 个逐任务分数，合计 204,704 条生成记录。重复生成另计。

## 训练预算

| 数据 | 任务数 | 每轮样本 | 轮数 | 样本使用次数 | 优化步 | Ouro 监督 token | Inkling 监督 token |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| TRACE | 8 | 7,047 | 5 | 35,235 | 2,220 | 2,199,155 | 2,049,440 |
| CRG | 10 | 16,000 | 3 | 48,000 | 3,000 | 865,647 | 859,530 |

- 固定种子 11。冻结底座，每个 Q/V 投影使用一对共享的秩 8 因子，缩放系数为 1，无 dropout。Ouro 仅监督第 4 轮，Inkling 仅监督第 3 轮。最大长度 2,048，沿用原编码和截断方式。无额外校准、正则项或任务路由。
- 每轮在各任务内独立洗牌、无放回取样。按顺序 LoRA 每轮各任务的满批和尾批容量构造有效 batch。TRACE 六项任务各 1,000 条，NumGLUE-cm 有 154 条，NumGLUE-ds 有 893 条。每轮 436 个 16 条批、6 个 8 条批、各 1 个 10 和 13 条批。先为七个大任务在每个满批各放两条、每个尾批各放一条。CRG 每轮 1,000 个满批，各任务 1,600 条，每批先给每个任务一条。
- 依剩余样本数从多到少分配各任务的额外样本。优先填剩余容量最大的批，同一任务每批至多额外放一条，平局随机打破。最后随机打乱批次及批内顺序。TRACE 每轮有 290 批覆盖七项、154 批覆盖八项。CRG 每批覆盖十项，每项一至两条。两个底座共享相同的样本分组。
- 仅在已确定的有效 batch 内按编码长度排序、拆分微批。Ouro 微批上限为 16 条和 8,192 个含填充 token，Inkling 为 TRACE 8 条、CRG 16 条和 2,080 个含填充 token。微批可为单任务。每个优化步将全批答案 token 的交叉熵求和后除以全批监督 token 数，较长答案在混合批内占更大权重。
- 与顺序 LoRA 相同，AdamW 学习率恒为 0.0003，权重衰减 0，梯度范数上限 1。联合训练使用一个连续优化器，顺序训练在任务切换时重建优化器。联合训练的检查点仅记录进度，不重置参数或优化器状态。
- TRACE 按累计步数 315、630、945、1,260、1,575、1,625、1,905、2,220 保存检查点。CRG 每 300 步一次直到 3,000 步。检查点与顺序训练按步数配对，阶段内的任务、样本和 token 分布可以不同。每个检查点都在原生深度用 vLLM 评测全部任务，TRACE 每次 7,794 条，CRG 每次 4,000 条。以最后一步的任务宏平均为最终分数，报告各任务的完整曲线。联合训练没有新任务首次到达的时间点，因此不定义即时表现、净习得、BWT、FWT。

## 运行

使用[主实验环境和数据](../trace-native-ce-seed11/README.md)，包括 Inkling 已校验的单卡冻结专家缓存与相对位置偏置实现。训练检查训练与测试文件摘要、样本数、原编码监督 token、参数数、冻结参考和有效批分组。每 50 步及每个非末尾检查点保存包含 AdamW 动量和随机数状态的训练快照。相同训练命令可恢复。最后一段在运行校验通过后才发布，若在发布前中断，将从前一份快照重放。运行目录为 `/data0/ziyi/looplora/mixed-lora-seed11/<model>/<bench>/lora-mixed`。原实验数据与检查点保持独立。

在仓库根目录运行以下命令。每张卡同一时间只用一个进程。评测可以在已有完整检查点后用空闲卡指定 `--first` 和 `--last` 评测闭区间，编号从 1 开始，省略则覆盖该组合全部检查点。

~~~bash
job=experiments/mixed-lora-seed11/launch.sh
set -e
for action in train evaluate; do
    jobs=()
    "$job" 0 "$action" inkling trace & jobs+=($!)
    "$job" 1 "$action" inkling crg & jobs+=($!)
    "$job" 2 "$action" ouro trace & jobs+=($!)
    "$job" 3 "$action" ouro crg & jobs+=($!)
    for pid in "${jobs[@]}"; do wait "$pid"; done
done
~~~

## SwanLab

使用项目 `loora` 记录四组训练和评测。训练和评测曲线的横轴为累计优化步数，`final/*` 单点的横轴为推理深度。训练曲线读取已提交的训练状态，评测曲线依次发布全任务评测完成的检查点。冻结参考位于第 0 步。

| 底座 | TRACE | CRG |
| --- | --- | --- |
| Ouro-1.4B | [TRACE](https://swanlab.cn/@ziyiwang/loora/runs/looplora_017f72649877104a39a7) | [CRG](https://swanlab.cn/@ziyiwang/loora/runs/looplora_2d05fb2f584fe4c1dbbd) |
| Inkling 2 Mini Base | [TRACE](https://swanlab.cn/@ziyiwang/loora/runs/looplora_e606a11c6cb936372e2b) | [CRG](https://swanlab.cn/@ziyiwang/loora/runs/looplora_2520ecd841244a341868) |

训练启动写入 `config.json` 和 `started.json` 后，在仓库根目录为每组运行一次追踪器。以下命令使用本机的 SwanLab 环境。

~~~bash
/root/.cache/looplora/swanlab-venv/bin/python -m experiments.mixed-lora-seed11.tracking inkling trace
~~~

仓库中的 CSV 包含每一步的训练记录，在线曲线展示第 1 步、每 10 步及每个检查点。运行结束后，在有原始日志和 SwanLab 访问权限的机器上给上述命令追加 `--check`，即可只读核对每条曲线的步数与标量值。相对容差为 $2\times10^{-6}$，绝对容差为 $10^{-7}$。

## 计分和复核

用各底座的原环境在 CPU 上运行以下命令，参数为底座和基准。加上 `--progress-only` 可在训练期间检查最近一次提交的更新和检查点，不发布分数。

~~~bash
CUDA_VISIBLE_DEVICES="" python -m experiments.mixed-lora-seed11.audit ouro trace
~~~

[核验程序](audit.py) 从原始数据重新编码训练样本，逐步重建批内样本数、任务数、监督长度和填充长度。逐个检查 Q/V 因子的形状、数值和摘要，并验证检查点与 vLLM 日志的对应关系。按测试样本 ID 核对预测顺序，再用主实验的评分器从生成文本复算每项得分。Ouro CRG 的顺序 LoRA 来自较早的代码版本，归档中保留了源码摘要差异。核对范围包括权重、分词器、引擎设置、依赖、样本和计分规则。

核验通过后，`logs/<model>-<bench>.csv` 记录每个优化步，`report/<model>-<bench>.json` 保存精确分数和检查点摘要，同名 Markdown 提供可读矩阵。逐条文本和模型权重保留在数据盘。[仓库内复核](report.py) 可独立从逐步日志、批次计划和精确分数重算各项预算及四张表。

`logs/lengths/<model>-<bench>.json` 依照任务顺序和原训练集行序记录每条样本的序列长度和监督长度，不含文本。[任务权重核算](supervision.py) 先比对长度摘要，再用样本分组重建每个优化步的监督 token 数。每步将各任务在该步的监督 token 数除以总监督 token 数，再对所有步取平均。

~~~bash
python -m experiments.mixed-lora-seed11.report
python -m experiments.mixed-lora-seed11.supervision
~~~

## 相同优化步数下的对比

![顺序 LoRA、混合 LoRA 和两种 Fisher 基线的全测试集分数随优化步数的变化](report/performance-by-step.svg)

[绘图程序](curves.py) 对各检查点的全体测试任务取等权平均。顺序 LoRA、秩 8 的 Final Fisher、秩 8 和秩 32 的 Multi-depth Fisher 也纳入尚未训练的任务。起点使用各自的冻结参考。横坐标保留真实优化步数，包括 TRACE 上相距 50 步的两个检查点。对齐优化步数时，顺序方法和联合训练已经接触的任务集合和监督 token 组成可以不同。以下命令使用 Matplotlib 3.10.9 在 CPU 上从四组核验结果生成论文插图和最后一步的逐任务对比表。

~~~bash
python -m experiments.mixed-lora-seed11.curves
~~~

## 最后一步的重复生成

主结果只取 `evaluate` 在固定末步的首次全量生成。Inkling 的末步主评测与复测在不同 GPU 上并行启动，两者分别写入主实验目录与独立复测目录。为核对实际加载的权重和生成波动，另起一个 vLLM 进程，直接加载最后一步，连续生成同一测试集两次。重复生成单独归档，不参与模型选择或主表计分。[核验代码](replay.py) 从 vLLM 的实际融合投影中读取每个 Q/V 切片，与从冻结权重和检查点独立计算的 $W_0+BA$ 逐张量比较。随后加载倒数第二个检查点再切回最后一步，检查切换前后的 Q/V 摘要。以下以 Ouro CRG 为例。

~~~bash
experiments/mixed-lora-seed11/launch.sh 3 repeat ouro crg
CUDA_VISIBLE_DEVICES="" python -m experiments.mixed-lora-seed11.replay ouro crg --compare
CUDA_VISIBLE_DEVICES="" python -m experiments.mixed-lora-seed11.repeats --publish ouro crg
~~~

四组独立生成均核验后，可在 CPU 上用 `python -m experiments.mixed-lora-seed11.repeats` 从仓库中保存的[逐任务摘要](report/repeats/)重建论文的重复生成表。各项复测沿用同一训练检查点，未增加训练种子。

Ouro CRG 另做两项检查。第一项用主实验的 `vllm_stage_reuse --probe-output` 在一个新引擎上依次生成步骤 2,700 和 3,000 的完整测试集。[该次检查](report/repeats/ouro-crg-pair.json)的逐条一致性判定为失败。两步分别答对 1,907 和 1,870 题，首次评测为 1,907 和 1,869 题。该工具保留各任务摘要和预测哈希，临时生成文本随检查结束清理。第二项使用 `repeat ouro crg --switch`，先在新的引擎上生成两次最后一步的结果，再用倒数第二个检查点做一次完整生成，最后切回末步重新生成。比较脚本与发布脚本均加 `--switch`。所有诊断都保持原始训练与评测文件不变。

[Ouro CRG 末步全量重复生成](report/repeats/ouro-crg.json)在新进程 A 中答对 1,870 题，两次生成文本相同。[第二个新进程 B](report/repeats/ouro-crg-switch.json)答对 1,873 题，B 内两次连续生成和切换回末步后的生成文本全部相同。A 与 B 的末步 Q/V 权重摘要一致，文本不同 400 条，11 题从对变错、14 题从错变对。以上各次生成使用同一训练种子和同一套检查点。

Ouro TRACE 首次在 GPU 2 上评测第 2,220 步，OP 为 57.12。[新进程 A](report/repeats/ouro-trace.json) 在 GPU 3 上两次得到 56.89。[新进程 B](report/repeats/ouro-trace-switch.json) 回到 GPU 2，使用 `--switch` 两次得到 56.78。B 在评测第 1,905 步后切回第 2,220 步，7,794 条文本与 B 首次生成完全一致。B 与主结果有 583 条文本不同，A 与 B 有 573 条不同。A 与 B 的 48 个 Q/V 权重摘要一致。独立进程之间的差异未定位到具体算子。

[Inkling CRG](report/repeats/inkling-crg.json) 首次评测与独立新进程的两次生成均答对 1,880 题。三次的 4,000 条输出文本和停止原因逐条相同。新进程在两次生成前后以及切换到第 2,700 步再切回后，对第 3,000 步的 24 个 Q/V 投影进行核验，权重均与独立计算结果相同。

[Inkling TRACE](report/repeats/inkling-trace.json) 的主评与独立新进程的两次生成均得到 64.07 OP。三次的 7,794 条输出文本和停止原因逐条相同。新进程在两次生成前后、切到第 1,905 步再切回后，第 2,220 步的 24 个 Q/V 投影均与从底座和检查点计算的权重一致。
