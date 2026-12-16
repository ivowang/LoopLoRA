# LoRA + mixed training

该离线联合训练基线从第一步起同时访问一个基准内的全部任务。TRACE 和 CRG 分开训练。每套底座和基准各有一组从冻结底座初始化的普通 LoRA。顺序 LoRA 的对照配置来自 [Ouro TRACE、Inkling TRACE 和 Inkling CRG](../trace-native-ce-seed11/report/) 及 [Ouro CRG](../trace-crg-shared-fisher-seed11/report/summary.json)。[配置与分批](protocol.py) 读取对应的 LoRA 配方，仅更改输出目录。训练、优化器生命周期和检查点逻辑见 [worker.py](worker.py)。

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

使用项目 `loora` 记录四组训练和评测。横轴为累计优化步数。训练曲线读取已提交的训练状态，评测曲线依次发布全任务评测完成的检查点。冻结参考位于第 0 步。

| 底座 | TRACE | CRG |
| --- | --- | --- |
| Ouro-1.4B | [TRACE](https://swanlab.cn/@ziyiwang/loora/runs/looplora_017f72649877104a39a7) | [CRG](https://swanlab.cn/@ziyiwang/loora/runs/looplora_2d05fb2f584fe4c1dbbd) |
| Inkling 2 Mini Base | [TRACE](https://swanlab.cn/@ziyiwang/loora/runs/looplora_e606a11c6cb936372e2b) | [CRG](https://swanlab.cn/@ziyiwang/loora/runs/looplora_2520ecd841244a341868) |

训练启动写入 `config.json` 和 `started.json` 后，在仓库根目录为每组运行一次追踪器。以下命令使用本机的 SwanLab 环境。

~~~bash
/root/.cache/looplora/swanlab-venv/bin/python -m experiments.mixed-lora-seed11.tracking inkling trace
~~~

## 计分和复核

用各底座的原环境在 CPU 上运行以下命令，参数为底座和基准。加上 `--progress-only` 可在训练期间检查最近一次提交的更新和检查点，不发布分数。

~~~bash
CUDA_VISIBLE_DEVICES="" python -m experiments.mixed-lora-seed11.audit ouro trace
~~~

[核验程序](audit.py) 从原始数据重新编码训练样本，逐步重建批内样本数、任务数、监督长度和填充长度。逐个检查 Q/V 因子的形状、数值和摘要，并验证检查点与 vLLM 日志的对应关系。按测试样本 ID 核对预测顺序，再用主实验的评分器从生成文本复算每项得分。Ouro CRG 的顺序 LoRA 来自较早的代码版本，归档中保留了源码摘要差异。核对范围包括权重、分词器、引擎设置、依赖、样本和计分规则。

核验通过后，`logs/<model>-<bench>.csv` 记录每个优化步，`report/<model>-<bench>.json` 保存精确分数和检查点摘要，同名 Markdown 提供可读矩阵。逐条文本和模型权重保留在数据盘。[仓库内复核](report.py) 可独立从逐步日志、批次计划和精确分数重算各项预算及四张表。

~~~bash
python -m experiments.mixed-lora-seed11.report
~~~

## 相同优化步数下的对比

[绘图程序](curves.py) 对各检查点的全体测试任务取等权平均。顺序 LoRA、秩 8 和秩 32 的 LoopLoRA 也纳入尚未训练的任务。起点使用各自的冻结参考。横坐标保留真实优化步数，包括 TRACE 上相距 50 步的两个检查点。对齐优化步数时，顺序方法和联合训练已经接触的任务集合和监督 token 组成可以不同。以下命令使用 Matplotlib 3.10.9 在 CPU 上从四组核验结果生成论文插图。

~~~bash
python -m experiments.mixed-lora-seed11.curves
~~~
