# Inkling 单卡训练的等价性检查

Inkling 的三轮读出、任务顺序、损失、适配器、Fisher、优化器和微批划分沿用本目录的[末轮监督配方](README.md#inkling-trace-与-crg)。本页说明冻结专家怎样存放，以及如何在同一张 40 GiB A800 上验证训练。vLLM 使用原始模型快照和原有推理入口。

## 冻结权重

官方加载器将文本模型实例化为 693 个张量，合计 48.60 GiB。前 20 个解码层各有两个 NVFP4 专家投影。保留发布快照里的编码和块缩放值，把每个专家的码值与缩放值组合预先转换为 BF16 查找表。查表遵循原加载器的取整顺序，并保留带符号的零。每次访问投影时在 GPU 上恢复原始 BF16 值，送入 Transformers 的 `grouped_mm`。其余 653 个张量按原始 dtype 加载，含 281 个 FP32 张量。模型常驻张量共 21.35 GiB，训练峰值还包括展开的投影、激活、梯度和优化器状态。

每次启动都核验官方快照文件和 693 个张量的名称、形状、dtype、长度与 SHA-256。40 个投影的摘要由 GPU 还原后的张量计算。所有解码层启用非重入激活检查点，以便反向时重新展开投影。 [加载器与校验](inkling_storage.py) · [逐位解码](packed_experts.py)

## 为什么还需要核对梯度

双卡实现把前六层和末六层放在副卡，把循环核与最终读出放在主卡。不同层使用残差历史时，原本会各自获得跨设备副本。该层的多路梯度先汇入副本，再汇回原张量。如果一张卡上的所有层直接引用同一个张量，BF16 加法的分组就可能改变。即使前向损失完全相同，更新结果仍可能不同。

单卡实现保留上述反向路径，在原跨卡边界创建同设备副本。一个极小的回归测试用 $-256x+256x+x$ 展示这种取整差异。 [边界处理](inkling_storage.py) · [回归测试](../../tests/test_inkling_storage.py)

## 原尺寸模型上的实测

两个版本都从同一份秩 8 检查点出发。省略边界复制时，cryptarithm 和 FOMC 的损失完全相同，但梯度和更新后的参数均发生变化。cryptarithm 上，两条标定样本的 Fisher 总迹从双卡的 2,547.94 变为 2,662.64。恢复边界复制后，两个任务各三次独立更新都匹配双卡的梯度和参数哈希，最后一次更新后的 Fisher 统计与摘要也全部匹配。

| 样本和操作 | 双卡用时（秒） | 单卡用时（秒） | 单卡峰值分配（GiB） |
| --- | ---: | ---: | ---: |
| CRG cryptarithm，16 条训练样本的一次更新 | 4.35 | 4.51 | 29.38 |
| TRACE FOMC，16 条训练样本的一次更新 | 4.76 | 5.05 | 29.32 |
| TRACE MeetingBank，4 条标定样本的六探针 Fisher | 46.94 | 50.89 | 30.40 |

表中用时为墙钟时间。训练计时取热身后两次更新的中位数。前两行显存为三次试验的峰值，第三次含标定。MeetingBank 的双卡用时取两次热身后测量的中位数，单卡计时为一次测量。四条样本的序列长度依次为 911、2,048、336、1,380。抽样结果、随机数状态、梯度和压缩摘要逐位一致。单个更新的耗时无法直接推算整个任务流的加速比。

[无边界复制的失败记录](report/efficiency/inkling-single-no-copies.json) · [保留边界复制的记录](report/efficiency/inkling-single-with-copies.json) · [双卡 cryptarithm](report/efficiency/inkling-train.json) · [双卡 FOMC](report/efficiency/inkling-fisher-prelude.json) · [双卡 MeetingBank](report/efficiency/inkling-fisher-forward.json)

## 开发集重放结果

首批预检中两套任务流各有八个配置。每个配置的两个阶段均通过了训练状态比对，共 32 个检查点。回执中的 `reference` 与 `replay` 是两个文件各自的字节摘要，`content` 是排除运行目录、计时和显存字段后，两侧独立计算并核对一致的内容摘要。控制实验覆盖开发集和上表所列样本。完整任务流的结果另行执行全量评测和计分审计。 [单卡重放回执](preflight/inkling-single-receipt.json) · [原 TRACE 预检](preflight/inkling-receipt.json) · [原 CRG 预检](../inkling-mini-trace-crg-seed11/report/preflight-receipt.json)

| 显存压力检查 | 监督位置数 | 单卡峰值分配 |
| --- | ---: | ---: |
| MeetingBank，2,048 个文本位置及加提示后的 2,080 个位置 | 460 | 30.87 GiB |
| ScienceQA，秩 32 Multi-depth Fisher，4 条样本 | 1,781 | 31.41 GiB |
| ScienceQA，HiDe-Prompt，3 条样本 | 1,707 | 31.15 GiB |

## 如何复核

先准备两套正式配置与双卡开发集预检记录，按[复现步骤](README.md#inkling-trace-与-crg)设置 Inkling 环境变量。下列命令使用同一个计算节点上的两个原始输出目录。首次准备缓存需要在 CPU 内存中实例化官方文本模型。重复使用已验证的缓存可跳过第一条 Python 命令。

~~~bash
study=experiments.trace-native-ce-seed11
cache=/data0/ziyi/looplora/trace-native-ce-seed11/performance/inkling-single
proof="$cache/replay-01"
snapshot=/data0/ziyi/looplora/models/inkling-2-mini-base
CUDA_VISIBLE_DEVICES="" "$inkling_python" -m "$study.inkling_storage" \
  --cache "$cache" --snapshot "$snapshot"
"$inkling_python" -m "$study.packed_training" preflight \
  --cache "$cache" --work "$proof" --gpus 0 1 2 3
~~~

预检目录须为新路径。该过程只占一张卡，按顺序执行以下检查。

1. 在 MeetingBank 上复现 2,048 个文本 token、460 个目标位置的反传和六次 Fisher 观测，另测带 32 个连续提示的 2,080 个位置。原始长序列记录提供 Fisher 汇总，单卡记录另存损失、梯度及每个摘要的哈希。
2. 按训练种子重建 ScienceQA 的微批，选择监督位置最多的批次。普通输入的微批包含 1,781 个目标位置，带提示的微批包含 1,707 个。这里只测反传和峰值显存。
3. 从冻结快照分别重放两套数据上的每个方法。每个配置使用原两阶段开发预检的 32 条训练样本上限、一个 epoch 和两条标定样本上限。核验 32 个检查点中的全部适配器、历史状态和训练统计。比较时去掉运行目录、计时与显存字段。所有检查通过后，才可用下列入口启动尚未开始的正式训练。

~~~bash
"$inkling_python" -m "$study.packed_training" train \
  --cache "$cache" --work "$proof" --bench trace --arm inflora --gpus 0 1 2 3
~~~

可选 `trace` 和 `crg`，方法名与同目录的配置文件夹一致。调度器与原作业使用相同的物理 GPU 锁、训练锁、日志、检查点和 SwanLab 轨迹。单卡启动器额外写入 `frozen-storage.json`，其中包含预检、配置、加载结果和所有训练产物的摘要。若任务中断，须检查这份记录和训练日志，区分完整单卡训练与双卡续训。 [预检实现](storage_preflight.py) · [训练入口](packed_training.py)

## 同一任务流内的调度与核验

[单卡队列](packed_queue.py)按任务流接管后续训练，保留该研究的配置、vLLM 评测任务、每阶段日志、SwanLab 跟踪、最终合并和审计。每个训练进程独占一张物理卡。候选池沿用原调度器的接口，至少给出两张不同的候选卡。可先在没有空卡时做只读检查。

~~~bash
"$inkling_python" -m "$study.packed_queue" --bench trace --cache "$cache" \
  --work "$proof" --priority inflora ours-rank32 --gpus 0 1 2 3 --check
~~~

在该任务流的原训练全部退出、旧调度器释放监督锁后，去掉 `--check` 启动。CRG 使用 `--bench crg`。可用 `--priority` 把指定训练排在待评测任务之前，其余训练在可执行的评测之后。优先级只影响物理卡分配顺序。队列每次启动都在 CPU 校验 653 个缓存张量，每个训练进程再次核验全部 693 个模型张量。

切换时将既有双卡训练的配置、训练记录与每个检查点的 SHA-256 固定在输出根目录的 `two-card-trajectories.json`。已完成的训练从可执行队列移除。发现不完整训练、原训练仍持锁、单卡回执丢失或历史产物变化时停止切换。单卡训练结束时再次逐文件检查回执，最后才由对应的研究入口生成正式矩阵。 [队列回归测试](../../tests/test_inkling_packed_queue.py)

## 长序列的相对位置计算对照

仅在无 KV 缓存的训练前向中，长度为 $L$ 的查询与键使用相同坐标。设模型给每个查询位置 $q$ 生成相对距离表 $T_{q,d}$，表宽为 1,024。位置偏置满足

$$
B_{q,k}=\begin{cases}
T_{q,q-k} & 0\le q-k<1024,\\
0 & \text{其他位置}.
\end{cases}
$$

固定 $q$ 后，每个有效距离 $d$ 最多对应一个 $k=q-d$。反向可以直接读出该位置的梯度，越界填零。对照保留相同的表投影、矩阵乘、掩码与 softmax，检查直接索引和原始 `gather`、`masked_fill` 的输出以及梯度，并分别计时。第二个对照关闭模型在冻结嵌入输出上强制开启梯度的钩子。软提示参数仍通过拼接输入参与求导，全部解码层仍做非重入激活检查点。推理后端保持 vLLM。

[单卡对照入口](relative_probe.py)先测六种长度和批量，其中长度 1,024 的输入覆盖全部 65,280 个有限 BF16 位型。随后按训练采样器选取 MeetingBank 和 FOMC 微批，用非零 LoRA 上投影比较终端 logits、损失、梯度和随机状态。预热后的计时包含两次前后向。两阶段开发集重放使用各方法原始初始化，分别核对 32 个训练检查点，以及长序列、Fisher 和 ScienceQA 的诊断摘要。计时用的临时参数不写入正式轨迹。 [直接索引实现](inkling_relative_bias.py) · [测试](../../tests/test_inkling_relative_bias.py)

### 实卡计时

GPU 0 上保持同一个 Inkling 实例、相同输入和上投影参数，依次热身原始实现、直接索引、直接索引并关闭冻结嵌入输出梯度三种配置。表中秒数取热身后各两次整模型前向和反向的中位数。微批来自种子 11 的首个 epoch，损失按所在有效批的监督 token 总数归一化。每次计时重新清空梯度。三个热身配置均逐位匹配监督位置的终端 logits，所有测量的损失、48 个低秩因子的梯度和 CUDA 随机状态均匹配。

| 输入 | 单卡原始实现 | 直接索引 | 两项同时使用 | 合并后的耗时降幅 |
| --- | ---: | ---: | ---: | ---: |
| MeetingBank，1 × 2,048 | 3.519 | 3.233 | 2.835 | 19.4% |
| MeetingBank，2 × 933 | 2.774 | 2.760 | 2.616 | 5.7% |
| FOMC，8 × 154 | 2.197 | 2.167 | 2.069 | 5.8% |

长度 2,048 的独立索引测试中，偏置计算及反传用时从 6.87 毫秒降到 0.96 毫秒。上述整模型微批包含注意力、专家和词表计算。它们的降幅只适用于所列样本，不能直接外推为完整训练的加速比。软提示在词嵌入后参与计算，前六层仍需向提示参数传回梯度。

### 在正式训练中使用

[实卡回执](preflight/inkling-relative-receipt.json)覆盖 TRACE 与 CRG 各八个配置，两个开发阶段共 32 个检查点全部匹配。长序列、ScienceQA、Fisher 和开发集重放期间记录 19,608 次直接索引，回退 0 次。正式训练只对尚未启动的整条轨迹启用这一实现。已经完成或训练中的双卡轨迹沿用原配置。

在独占一张空闲 GPU 的条件下，可按以下命令重新测量。使用新的空目录保存输出，`$proof` 指向上文所述的普通单卡重放。

~~~bash
CUDA_VISIBLE_DEVICES=0 "$inkling_python" -m "$study.relative_probe" \
  --cache "$cache" --reference "$proof/receipt.json" --work "$cache/relative-check"
~~~

本机已核验的加速目录是 `$cache/relative-01`。调度时把上文 `packed_queue` 的参数改为 `--work "$cache/relative-01"`。程序同时核对仓库中的实卡回执、数据盘上的重放检查点和实现文件。新测量的计时和文件摘要会不同，在其他机器上可用本地 `replay-01` 走普通单卡实现复现训练。每条单卡轨迹在 `frozen-storage.json` 中保留所用回执的文件摘要，加速轨迹还记录实际调用数和回退数。发布时逐个检查计分所用的检查点与训练记录是否一致。 [运行时校验](relative_runtime.py) · [训练绑定测试](../../tests/test_inkling_relative_runtime.py)

## CRG 低秩基线的显存诊断

[容量检查](crg_capacity.py)只在训练划分上工作。CPU 入口按正式种子重建 LoRA、O-LoRA、SD-LoRA 共用的 10 个任务、每个任务 3 个 epoch 的有效批及微批。每阶段核对样本清单的文件摘要、监督 token 数和已完成的 InfLoRA 使用的填充后位置数。全程有 3,000 个有效批、4,499 个微批、859,530 个监督 token 和 7,053,569 个填充后位置。 [逐任务批次形状](report/efficiency/inkling-crg-batches.json) · [回归测试](../../tests/test_native_crg_capacity.py)

~~~bash
CUDA_VISIBLE_DEVICES="" "$inkling_python" -m experiments.trace-native-ce-seed11.crg_capacity
~~~

| 微批筛选条件 | 任务 | 样本数 × 长度 | 监督位置 |
| --- | --- | ---: | ---: |
| 填充后位置最多，同长度优先监督位置多的批次 | cryptarithm | 16 × 130 | 520 |
| 监督位置最多 | rotate_matrix | 10 × 203 | 720 |
| 样本数乘以长度平方最大 | string_manipulation | 6 × 346 | 35 |

显存实测另需通过原物理卡租约启动子进程，传入 `--gpu`、`--cache` 和 `--work`。子进程检查锁文件描述符、PCI 顺序和单卡回执。每阶段依次使用第一个有效批及上述三种微批所在的完整有效批，沿用相同的拆批、AdamW、历史分支和末轮监督。保留重复入选的批次，使首轮分配优化器状态后仍会执行压力测试。每个方法共做 40 次更新，来自 25 个不同的有效批。测试只输出诊断日志，参数不会进入正式训练或评测。

记录独立的模型装载峰值。每个方法的阶段日志给出到该阶段为止的显存峰值与阶段结束时的空闲显存，第一种方法保留装载缓存，方法之间清空闲置缓存。实际环境还需观察整卡空闲量和进程占用。短测使用缩短的训练历史，无法保证正式训练中的显存上限。

### GPU 1 实测

12 月 16 日，GPU 1 在上一条训练退出后仍显示 5,901 MiB 占用。持有物理卡锁后连续 60 秒确认无计算和图形进程、利用率为零且空闲量稳定，使用上述短测检查余量。模型和三种方法在一次独立进程中顺序加载及运行。 [逐阶段显存和采样摘要](report/efficiency/inkling-crg-capacity.json)

| 方法 | 优化步 | PyTorch 分配峰值（MiB） | PyTorch 预留峰值（MiB） |
| --- | ---: | ---: | ---: |
| LoRA | 40 | 29,900.3 | 30,312 |
| SD-LoRA | 40 | 29,953.1 | 30,376 |
| O-LoRA | 40 | 29,955.6 | 30,454 |

按约 0.1 秒间隔记录 NVML，共 5,438 次。整卡空闲量从 34,540 MiB 降至最低 3,559 MiB，进程最高占用 30,976 MiB。诊断日志与原始序列保存在数据盘 `trace-native-ce-seed11/performance/inkling-crg-capacity-01.{log,csv}`。此结果仅覆盖这三条 CRG 训练路径，不能外推到连续提示、TRACE 或 vLLM。正式任务另起新进程，采用原配置、全部 3,000 步和原始的单卡重放回执。

### 正式训练核对

随后在 GPU 1 完成了 Inkling CRG 顺序 LoRA 的 3,000 步。十个阶段的监督位置数和填充后位置数逐项符合训练清单，优化器循环共 163.62 分钟。正式训练的 PyTorch 分配峰值为 29,900.3 MiB，与 LoRA 短测一致。12 月 16 日 01:23:02 至 04:07:50 的 9,876 次采样中，进程最高占用 30,834 MiB，整卡空闲量最低为 3,701 MiB，平均内核活跃率为 81.43%。03:24:16 起，原先约 5,900 MiB 的额外占用消失，后续空闲量最低为 9,598 MiB。[分阶段峰值和采样摘要](report/efficiency/inkling-crg-lora-memory.json)

## CRG 连续提示的批次与显存

在训练输入前加上 32 个提示位置后，HiDe-Prompt 和 CODA-Prompt 每次更新仍使用 16 个样本，但每个微批的 2,080 个位置包含提示。用相同的样本顺序重放三个 epoch，逐任务核对原始提示训练拆批函数。两种方法的训练标签总数与低秩基线一致，前向和反向的微批总数增加约 26%。[逐任务形状](report/efficiency/inkling-crg-prompt-batches.json) · [低秩基线](report/efficiency/inkling-crg-batches.json)

| 训练输入 | 有效批 | 微批 | 监督位置 | 含填充的总位置 |
| --- | ---: | ---: | ---: | ---: |
| 低秩适配器 | 3,000 | 4,499 | 859,530 | 7,053,569 |
| 32 位置连续提示 | 3,000 | 5,665 | 859,530 | 8,577,674 |

在 Inkling 环境中可用下列命令复核形状。CPU 检查根据冻结配置、分词器、训练集和样本清单重建批次。

~~~bash
CUDA_VISIBLE_DEVICES="" "$inkling_python" -m experiments.trace-native-ce-seed11.crg_prompt_capacity
~~~

[显存诊断](crg_prompt_capacity.py)另需继承物理卡租约并传入 `--gpu`、`--cache` 和 `--work`。每个任务选取首个有效批和三个资源需求最高的微批所在的有效批，筛选条件与低秩基线相同。入选的 40 个有效批覆盖 396 个不同样本。

CODA-Prompt 保留包含这些样本的完整冻结查询批，另加入每个任务的填充位置数和样本数乘以长度平方最大的查询批。合计 287 个批次、3,851 条输入。以 `string_manipulation` 为例，注意力规模最大的查询批为 6 条、每条填充后 345 个位置。HiDe-Prompt 使用每个任务的完整标定集。两者都在内存里累积十个阶段的提示，使用缩短的优化过程。

用 `--arms coda-prompt` 和 `--arms hide-prompt` 可分别测量包含装载的峰值。共用进程时只有首个方法的峰值包含装载，两个方法之间清空闲置缓存。GPU 入口在启动前读取测试文件核对摘要和样本 ID。测试样本不参与训练、查询、标定或计分。诊断不写训练检查点，也不能保证正式训练的显存峰值。[隔离与预算测试](../../tests/test_native_crg_prompt_capacity.py)
