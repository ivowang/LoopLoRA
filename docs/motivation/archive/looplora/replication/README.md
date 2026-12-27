# 跨模型与基准的 PEFT 数据量实验

[动机实验](../../../README.md) › [历史实验](../../README.md)

[三组对照与预算](study.md)给出固定数据、任务次序和三份机器可读清单。程序只读原有实验的模型配方和数据。原始训练与评测产物写到独立的 `REP_ROOT`，汇总表、图和核验摘要另存到本实验目录。运行状态与最终复核结果分开记录。

## 正式训练与实现对照

Ouro × TRACE 正式曲线使用 [ouro_native.py](../../../../../experiments/peft_replication/ouro_native.py)。1 条混合轨迹和 10 次独立串行训练均已从底座跑完，统一使用原生补齐 SDPA。两组共 96,903 次更新，[正式十档](report/ouro-trace/README.md)的 33,660 条主评与同量重放回答逐题 token 相同。此前采用自定义融合算子的[完整十档](report/ouro-trace-packed/README.md)只作实现对照。其[跨模型表](report/comparison-trace-packed/README.md)保留切换时的四档记录。

两种路径各自使用一个 `REP_ROOT`。原生入口在新目录创建 `native-ouro.json`，拒绝复用已有训练、评测或预检。核算会检查训练清单中的源码摘要、预检和每步微批数。正式报告写入 `report/ouro-trace`，实现对照写入 `report/ouro-trace-packed`。两套评分表的 `training_path` 分别为 `native-sdpa` 和 `packed`。跨模型报告和离线页只读前一套。

## 输入与环境

使用 Python 3.11，PyTorch 2.14.0+cu130，Triton 3.8.0。Ouro 使用 Transformers 4.57.6，Inkling 使用 5.25.1 与 Accelerate 1.13.0。评分使用 rouge 1.0.1 和 sacrebleu 2.6.0。各自加载仓库固定版本的本地快照。每个工作进程只向 CUDA 暴露一张分配到的物理卡。

```bash
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUBLAS_WORKSPACE_CONFIG=:4096:8
export PYTORCH_ALLOC_CONF=expandable_segments:True HF_HUB_OFFLINE=1
export OMP_NUM_THREADS=3 MKL_NUM_THREADS=3
# REP_DATA 下含 crg/ 和 extension/trace/。REP_ROOT 单独存放本次的训练和评测。
# LOOPLORA_OURO_SNAPSHOT、INKLING_SNAPSHOT 与 REP_CACHE 由本地环境提供。
study=experiments.peft_replication
python -m "$study.protocol"
# 在原生 Ouro 专用的 REP_ROOT 中执行。机器之间重跑时使用空目录。
python -m "$study.ouro_native" prepare
CUDA_VISIBLE_DEVICES=5 python -m "$study.ouro_native" pilot-mixed
CUDA_VISIBLE_DEVICES=6 python -m "$study.ouro_native" pilot-cl
python -m "$study.ouro_native" freeze
CUDA_VISIBLE_DEVICES=5 python -m "$study.ouro_native" mixed
for arm in cl001 cl002 cl004 cl008 cl016 cl032 cl064 cl128 cl256 cl512
do
  CUDA_VISIBLE_DEVICES=6 python -m "$study.ouro_native" "$arm"
done
```

预检独立验证初始化、历史冻结、优化器恢复和合并推理，使用的权重全部丢弃。正式训练的混合轨迹取十个点，串行运行编号依次为 `cl001 cl002 cl004 cl008 cl016 cl032 cl064 cl128 cl256 cl512`，各自从底座开始。只读开发集选择规则与原实验一致。每个运行在任务末尾、目标档位和每 128 步保存恢复状态及记录，原子更新最新位置。中断后使用同一命令恢复。

也可按空闲卡把串行档位拆成有限列表。下例在原生目录内完成 1k 和 2k，逐档启动独立进程训练、主评、重放。混合模型尚未就绪时只生成已完成的串行端点，之后再执行 `native_decode --budget 1000 2000 --arm mixed --mode both` 补齐。最后用 `report ouro-trace --final` 和 `ledger ouro-trace --final` 检查两种方法的十档是否全部齐全。

```bash
CUDA_VISIBLE_DEVICES=6 python -m "$study.serial" ouro-trace --budget 1000 2000 --evaluate available
```

## 逐样本核算

在对应的分词环境中分别核算 `ouro-trace`、`inkling-crg`、`inkling-trace`。以第一组为例。

```bash
tag=ouro-trace
python -m "$study.exposure" "$tag" --out "$REP_ROOT/diagnostics/$tag"
base=experiments/peft_replication/diagnostics
cmp "$REP_ROOT/diagnostics/$tag/inputs.csv" "$base/$tag/inputs.csv"
variant=$tag
if [[ $tag == ouro-trace && -f "$REP_ROOT/native-ouro.json" ]]; then variant=ouro-trace-native; fi
cmp "$REP_ROOT/diagnostics/$tag/cost.csv" "$base/$variant/cost.csv"
```

对每个样本核验截断只涉及提示，训练保留完整回答与 EOS，输入长度逐条复核。每行 `inputs_sha256` 是按文件顺序对各题的 ID、实际提示 token、监督 token 三元组先逐行计算摘要，再对摘要列表计算 SHA-256。开发集的监督列为空列表。

[原生 Ouro × TRACE](../../../../../experiments/peft_replication/diagnostics/ouro-trace-native/cost.csv)、[Inkling × CRG](../../../../../experiments/peft_replication/diagnostics/inkling-crg/cost.csv)、[Inkling × TRACE](../../../../../experiments/peft_replication/diagnostics/inkling-trace/cost.csv)各有 20 行计划量。混合组为同一轨迹的累计前缀，计算总量只取 512k 一行。串行组逐档相加。三个正式实验的前向位置均计补齐长度。[去补齐实现对照](../../../../../experiments/peft_replication/diagnostics/ouro-trace/cost.csv)按每条真实输入长度减一计。两套 Ouro 的输入摘要相同，原生版的 `cost.csv` 请与 `diagnostics/ouro-trace-native/cost.csv` 比较。标定微批依次在六个读出上计算，另列次数。

## Ouro 的原生训练

官方快照的 `modeling_ouro.py` 提供 24 个解码块。每次加载后检查实际执行的模型、注意力层和解码层源码，确认使用 SDPA 和非重入激活重算。保持训练库的右侧补齐、因果掩码、原生投影、归一化、旋转位置编码和激活函数。监督更新每微批不超过 16 行、8,192 个补齐位置。直接调用仓库 `readout_losses` 对第四轮计算完整目标和 EOS 的交叉熵。沿用共享 Fisher 和原生隐藏状态，每四条标定一次，读出顺序为 2、2、3、3、4、4。推理和重放均使用原生模型。

按原日程重建，正式版共 251,039 个监督微批，标定另计 15,018 对前向与反向。原生 512k 串行训练第 20,981 步的同一微批包含 4,559 个监督 token。所有预算逐项对照有效批、样本、监督 token 与标定索引，微批数与补齐位置随训练路径变化。

### 原生预检

| 预检 | 首批监督 token | 首批微批行数 | 首批交叉熵 | 预检峰值 MiB |
| --- | ---: | --- | ---: | ---: |
| [混合 LoRA](../../../../../experiments/peft_replication/preflight/ouro-trace-native/mixed.json) | 788 | 5、4、4、3 | 2.022464 | 7,171 |
| [两阶段串行 LoopLoRA](../../../../../experiments/peft_replication/preflight/ouro-trace-native/cl.json) | 32 | 16 | 5.227171 | 8,724 |

两条原生路径的初始因子均与此前[单独测量的补齐基准](../../../../../experiments/peft_replication/preflight/ouro-trace/precision.json)所用初始化对齐。混合首批交叉熵的未舍入值为 2.0224643456，独立测量值为 2.0224642754。前者先汇总微批的损失之和再除以整批监督量，后者逐微批除以同一分母再累加日志值。两种情况下均按整批监督量归一后反传。串行首批两次均为 5.2271709442。

预检恢复优化器和随机状态后，下一步的损失、惩罚、梯度与因子逐位一致。串行试跑在第二项更新后核验首项冻结及惩罚。两种合并方式给出的权重和试生成 token 均一致。正式训练独立加载底座。[版本与摘要](../../../../../experiments/peft_replication/preflight/ouro-trace-native/dependencies.json)包括官方模型源码、SDPA、掩码、激活重算和生成依赖。独立复现执行 `freeze` 固定本地预检，原机核查已归档结果时加 `--archived`。

如原生某一阶段记录了 Fisher 特征分解回退，使用 `python -m experiments.peft_replication.native_calibration <运行编号> <阶段号>` 在空闲卡上只读复算。该入口调用与正式训练相同的原生模型和适配器，按原标定索引核对全部 48 份历史矩阵。原生与去补齐复算分别绑定自己的入口及训练记录。

### 原生 Ouro 串行 256k 的 NumGLUE-ds 标定

第 13,870 步完成第七个任务。在 GPU 7 压缩 Fisher 摘要时，批内索引 42 的 72 × 2,048 矩阵特征分解未收敛。固定的[异常处理](../../../../../experiments/ouro_peft_scaling/stable.py)对这一项使用 CPU FP64 SVD，保留秩 24，其余项按原批大小在 GPU 求解。保存该步的完整恢复件，GPU 6 从这个状态按原种子 101923、128 条输入、432 个监督 token 和 32 个微批重做标定。33 次求解中的第 15 次复现了同一异常。两张卡得到的 48 份 2,048 × 24 历史矩阵逐位一致，七个分支的权重摘要未变。[跨卡重算记录](../../../../../experiments/peft_replication/diagnostics/ouro-trace-native/cl256-07-replay.json)

**CPU 线程数影响中间结果的逐位复现。** 对重放时捕获的输入矩阵，在独立进程中复算 SVD。正式配置固定 3 个 CPU 线程，输出与捕获的 FP32 矩阵逐位相同。改用 1 或 2 线程时，49,152 个元素中仅零起始位置 `[8, 2018]` 变为相邻 FP32 值，绝对差约 1.86 × 10⁻⁹，矩阵相对 Frobenius 误差约 3.39 × 10⁻¹²。这两个线程配置均未通过逐位相等检查。正式训练、跨卡重放和核算始终使用 3 线程，未放宽检查。原训练只保存异常摘要和最终历史，无法逐位核对当时的中间输入。[线程诊断](../../../../../experiments/peft_replication/diagnostics/ouro-trace-native/cl256-07-threads.json)

第一条命令在原生的 `REP_ROOT` 中做跨卡重放，每次写入独立目录。第二条命令需要本机恢复件，并按已发布的 `replay.json` 的 SHA-256 选择对应的中间矩阵。再次重放时，恢复步数或设备变化会改变摘要，须保留最初归档对应的捕获目录。[诊断程序](../../../../../experiments/peft_replication/fallback_threads.py)先执行正式核验，再用独立进程比较三个线程配置，仅读取文件。

```bash
CUDA_VISIBLE_DEVICES=6 python -m experiments.peft_replication.native_calibration cl256 7 --archived
CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=3 MKL_NUM_THREADS=3 python -m experiments.peft_replication.fallback_threads ouro-trace cl256 7
```

## PackedOuro 实现对照

下列路径与数值诊断仅适用于已归档的去补齐版本。复核旧记录时使用相应的独立目录。其训练入口是 `train`，预检入口是 `preflight` 和 `precision`。

固定四轮、24 层循环核、秩 8。对长短差异大的 TRACE 样本，训练使用 Torch 的变长因果 FlashAttention。每条序列独立设置位置和注意力边界，去掉末端没有下一个预测目标的输入位置，完整保留 EOS 损失。共享 Fisher 仍使用原评分梯度、采样、读出和压缩逻辑，按完整序列和原标定微批计算。序列较长时启用激活重算。

监督更新遵守 16 行和 8,192 补齐位置的微批上限，并在同一微批内进一步限制真实激活长度至 3,840。维持样本顺序，整批只做一次归一化后的梯度累积、一次历史惩罚和一次裁剪更新。两种方法共用同一条确定性计算路径。与原始补齐实现存在浮点归约、注意力内核和微批拆分差异，单独保留数值对照，不能声称两条路径逐位一致。

## 分词和截短后的训练集与开发集

[独立输入检查](../../../../../experiments/peft_replication/separation.py)直接读取每个底座的 `tokenizer.json`，按任务分别核对有序 ID、实际保留的提示 token 和完整监督目标。然后把同一个基准的任务合在一起检查跨切分重叠。每组的三个交集分别按行号 ID、NFKC 规范化并折叠空白的提示、去除补齐和答案后可见的提示 token 序列计算。以下数量均为不同内容的个数，未按样本重复暴露加权。

| 核验摘要 | 训练行数 | 开发行数 | 开发集不同可见提示 | 训练与开发交集（ID / 规范化 / 可见） |
| --- | ---: | ---: | ---: | ---: |
| [Ouro × TRACE](../../../../../experiments/peft_replication/diagnostics/ouro-trace/separation.json) | 7,047 | 1,683 | 1,681 | 0 / 0 / 0 |
| [Inkling × CRG](../../../../../experiments/peft_replication/diagnostics/inkling-crg/separation.json) | 16,000 | 2,560 | 2,560 | 0 / 0 / 0 |
| [Inkling × TRACE](../../../../../experiments/peft_replication/diagnostics/inkling-trace/separation.json) | 7,047 | 1,683 | 1,681 | 0 / 0 / 0 |

三个训练集内部的可见提示均唯一。TRACE 的两对重复开发提示没有答案冲突。该检查只覆盖完全相同的 ID、规范化文本或实际输入序列，无法排除语义相近的提示。命令 `python -m experiments.peft_replication.separation "$tag"` 在本次实验的本地诊断目录中重建对应记录。

## 评测与证据

原生目录只运行 `native_decode`。旧入口 `decode` 仅用于原来的去补齐目录，在新目录中误用会留下无法通过原生审计的回执。以下命令适用于新复现。核对本次归档时，`ouro_native` 的正式训练、`serial`、`native_check`、`native_decode` 和 `ledger` 各加 `--archived`，以锁定本次预检和依赖摘要。

```bash
python -m experiments.peft_replication.ouro_native freeze
python -m pytest -q experiments/peft_replication
# 在一张空卡上验证官方生成及长批次。下面假设两组均已提交 1k 和 2k。
python -m experiments.peft_replication.native_check cpu
CUDA_VISIBLE_DEVICES=4 python -m experiments.peft_replication.native_check cuda
CUDA_VISIBLE_DEVICES=4 python -m experiments.peft_replication.native_decode --budget 1000 2000 --arm both --mode both
python -m experiments.peft_replication.report ouro-trace
python -m experiments.peft_replication.ledger ouro-trace
# 有两个以上已完成档位后生成原生曲线
python -m experiments.peft_replication.figure ouro-trace
```

评测只读取 `latest.json` 已确认的记录。每次查看一档时核对当前提交链、批次、监督 token、历史分支和评测模型哈希。仍在写入的档位在下次执行时补齐。主评经 AdapterBank 合并，用同一批 1,683 道开发题，按长度稳定排序，在 64 行和 24,576 个位置的约束内分批。重放重新载入冻结底座，在每个目标上独立计算 FP32 的 B@A 并加回原权重，经 `generate_batched` 重做原生四轮贪心解码。两条路径均逐题保存题号、截至首个 EOS 的 token ID 和原文，逐批保存输入与掩码的哈希、生成步数及 KV 长度。恢复时重核已有凭证、文本、分数和主评一致性。报告只收录重放逐题 token、终止原因及文本全部一致的模型。

### 原生生成与缓存核验

[主评和独立重放](../../../../../experiments/peft_replication/native_decode.py)均通过[同一官方接口](../../../../../experiments/peft_replication/native_generation.py)运行 `model.generate(do_sample=False, exit_at_step=3, use_cache=True, cache_implementation="dynamic_full", ...)`。Transformers 4.57.6 负责创建和更新标准 `DynamicCache`，没有外部传入的 KV 实现。每批检查每个生成 token 对应恰好四轮前向，动态缓存包含 4 × 24 个层槽，每槽长度均为提示宽度加上已生成步数减一。末次选出的 token 还未输入下一步。固定[生成源码及版本摘要](../../../../../experiments/peft_replication/preflight/ouro-trace-native/generation.json)独立于训练检查点。

选择这一官方配置的原因是左补齐。固定快照的 `UniversalTransformerCache` 用单独列表存储键和值，继承的 `Cache.get_mask_sizes` 读取空的 `layers`。增量解码时默认路径只报告一个键位置。短行开头是补齐符时，该位置的屏蔽值会广播至整个前缀。原评测分成 59 批，其中 47 批包含不等长提示，1,461 行有左补齐。这一行数只描述输入形状，不能推算答错题数。

[无评分的缓存对照](../../../../../experiments/peft_replication/native_check.py)在同一未微调底座上核对首层首轮在第一次增量解码时的最后一行注意力掩码，以及前两步的全词表分数。[CPU 实测](../../../../../experiments/peft_replication/preflight/ouro-trace-native/cache-cpu.json)的两条合成提示长 3 和 5，增量首步的短行掩码应为 `[0,0,1,1,1,1]`。关闭缓存及 `dynamic_full` 均得到这一结果，默认缓存得到 `[0]`。FP32 下，`dynamic_full` 与关闭缓存前两步的最大分数偏差为 7.63 × 10⁻⁶。默认缓存与 `dynamic_full` 偏差最大为 13.272。三个真实 NumGLUE-ds 提示长 21、22、24，BF16 下两条短行的第二个 token 也随默认缓存改变。仓库 `AppendOnlyCache` 与 `dynamic_full` 在上述 CPU 批次的前两步分数逐位一致。这些局部检查无法证明整套评测逐题相同。

[同一底座的 CUDA 检查](../../../../../experiments/peft_replication/preflight/ouro-trace-native/cache-cuda.json)中，默认缓存的三个负对照均在增量步产生一位掩码，SDPA 报 `(*bias): last dimension must be contiguous`。首次诊断在此中止。诊断程序随后只在默认缓存、第二步、上述掩码形状及错误消息均精确匹配时记录失败。正式解码、关闭缓存和仓库缓存均不容许跳过错误。重跑 CPU 记录，除诊断程序摘要外其他字段保持一致。CUDA 上 `dynamic_full` 与关闭缓存的前两步 token 相同，合成 FP32 的最大分数偏差为 9.54 × 10⁻⁶。三个对照中，仓库缓存与 `dynamic_full` 的分数逐位相同。

三个不等长的正式分批在未训练底座上按各任务上限完成压力测试。这些检查不计入任何模型成绩。

| 任务 | 批次（从 1 计） | 行数 | 提示宽度 | 生成步数 / 上限 | 峰值显存 GiB |
| --- | ---: | ---: | ---: | ---: | ---: |
| Py150 | 9 | 12 | 1,984 | 64 / 64 | 21.58 |
| MeetingBank | 9 | 12 | 1,856 | 192 / 192 | 20.79 |
| C-STANCE | 5 | 19 | 549 | 12 / 12 | 10.96 |

原生训练和标定全程关闭缓存。训练预检另有单条提示的四步合并检查，复用已有的仓库缓存，不计入评测。此前的 PackedOuro 实现对照和独立的 Ouro × CRG 曲线使用官方生成循环及仓库缓存。仅运行本次正式 Ouro × TRACE 评测时使用 `native_decode`，保留原来的 `decode` 命令供实现对照复核。

### 复核 Ouro 在 CRG 上的生成缓存

**20 份权重、51,200 条主评、51,200 条独立重放全部完成。** 在官方 `dynamic_full` 路径下，两次合并分别运行 1,200 个生成批次，所有批次的输入摘要和输出 token 序列逐一相同。与原先使用仓库缓存的结果相比，回答文本、生成长度、终止原因、格式有效性和正误五项各有 **0 条变化**。十档的所有任务分数与宏平均保持不变。该检查只替换推理缓存，无法检验 TRACE 上两种训练实现的差异。

[汇总和源码摘要](../../../../../experiments/peft_replication/diagnostics/ouro-crg-dynamic/summary.json) · [逐检查点、逐任务的 200 行对照](../../../../../experiments/peft_replication/diagnostics/ouro-crg-dynamic/comparison.csv) · [两次生成的原始 token 与凭证](../../../../../experiments/peft_replication/diagnostics/ouro-crg-dynamic/receipts.zip)

[独立复评](../../../../../experiments/peft_replication/crg_native_replay.py)只读取 [Ouro × CRG](../ouro-crg/README.md) 的原始记录、权重和开发题。先对照原审计摘要，核算两种方案共 95,930 步的训练。再用已发布的 [records.zip](../ouro-crg/report/records.zip) 逐一核对 20 份评测权重的训练记录和 51,200 条原始主评回答。归档的 SHA-256 和权重文件的 SHA-256 均须吻合。两个合并路径分别使用相同的 `dynamic_full` 官方生成配置，沿用每批最多 50 行的原有分组。每个模型每条路径 60 批，两条合计 120 批。各模型先在新路径下核对逐题 token，再与旧记录比对回答文本、生成长度、终止原因、格式及正误。原始记录未保存回答的完整 token 序列，因此历史结果只对照这些可观察量。

使用原始运行的 `SCALE_RUN`、`SCALE_STORE` 与 `E1_INPUT_ROOT`。复评需要 `$SCALE_STORE/factors` 下的 20 份原始 `.pt` 文件，发布的 `records.zip` 只含记录和摘要。所有新增文件写入 `$REP_ROOT/diagnostics/ouro-crg-dynamic`。

```bash
python -m experiments.peft_replication.crg_native_replay inputs
CUDA_VISIBLE_DEVICES=4 python -m experiments.peft_replication.crg_native_replay evaluate
python -m experiments.peft_replication.crg_native_replay audit
python -m experiments.peft_replication.crg_receipts pack
```

可用 `evaluate --budget 1000 2000` 等拆分评测。最终 `audit` 要求十档全部完成，独立重算每项差异并输出 `comparison.csv` 和 `summary.json`。`pack` 将 400 对原始生成块与凭证写入 `receipts.zip` 并重新判分。历史曲线保持原归档。

仓库内的[核验程序](../../../../../experiments/peft_replication/crg_receipts.py)可在 CPU 上运行。第一条命令只读仓库，按原训练摘要检查权重身份、原回答摘要、两次生成的逐批一致性和对照表的汇总。第二条另需 `E1_INPUT_ROOT` 的开发题和 `LOOPLORA_OURO_SNAPSHOT` 的分词器，用它们恢复分批与原题顺序，重新判分并核验全部五项差异。两条命令都无需训练目录、原适配器或 GPU。

```bash
python -m experiments.peft_replication.crg_receipts verify
python -m experiments.peft_replication.crg_receipts verify --rescore
```

### 初始数值核对

去补齐实现对照的[两阶段预检](../../../../../experiments/peft_replication/preflight/ouro-trace/cl.json)与[混合预检](../../../../../experiments/peft_replication/preflight/ouro-trace/mixed.json)均验证了同一初始化、恢复后的下一步梯度与参数、独立合并及生成。[环境与依赖](../../../../../experiments/peft_replication/preflight/ouro-trace/dependencies.json)记录了固定快照和源代码摘要。

比较[同一初始化的四个真实批次](../../../../../experiments/peft_replication/preflight/ouro-trace/precision.json)。序号均指相应的完整 512k 训练日程。两种实现都监督完整答案和 EOS。下表中的分数为更新前的 token 平均交叉熵，仅用于数值核验。

| 批次 | 原生补齐 | 原生同微批 | PackedOuro | 两实现梯度余弦 | 去补齐重复梯度余弦 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 串行 1 | 5.227171 | 5.227171 | 5.238684 | 0.9985 | 1 |
| 串行 20,981 | 1.447028 | 1.447028 | 1.447320 | 0.8704 | 1 |
| 混合 1 | 2.022464 | 2.022464 | 2.023396 | 0.6019 | 1 |
| 混合 16,144 | 1.173810 | 1.174421 | 1.173850 | 0.9070 | 1 |

混合第 1 步的原生和去补齐实现均拆为 5、4、4、3 行。即便交叉熵相近，梯度也可能明显不同，单靠拆批无法解释差异。两次 PackedOuro 路径的损失和梯度逐位相同。互换两个样本的前后次序以及仅改写前一条输入，后一条隐藏状态逐位不变。两个独立样例的第 4 轮随机评分探针相对原生路径的梯度余弦为 0.9974 和 0.9819。以上数值限于检查点所列的输入，不能用来保证整条训练轨迹不受实现影响。

### 首个混合批次的逐项复核

在同一初始化下，把 16 行按去补齐版本的 5、4、4、3 分组。只反传，不更新。下表每一行沿用上一行的改动，全部用原批的监督 token 数作分母。[程序](../../../../../experiments/peft_replication/precision_layers.py)与[逐微批结果](../../../../../experiments/peft_replication/diagnostics/ouro-trace/mixed-1.json)列出所有两两对照。

| 实现 | 平均交叉熵 | 对原生梯度余弦 | 对 PackedOuro 梯度余弦 |
| --- | ---: | ---: | ---: |
| 原生补齐 SDPA | 2.022464 | 1 | 0.6019 |
| 仅注意力改用独立变长序列，忽略无后继的末尾位置 | 2.022223 | 0.6118 | 0.9829 |
| 所有层均去补齐，保留原生 HF 块 | 2.021934 | 0.5939 | 0.9841 |
| 合并投影并用自定义旋转和门控，保留原生 RMSNorm 公式 | 2.021934 | 0.5945 | 0.9843 |
| PackedOuro 路径，含融合 RMSNorm | 2.023396 | 0.6019 | 1 |

保留原生块、仅改变注意力时，四个微批相对原生梯度余弦依次为 0.8845、0.2875、0.9972、0.9548。第二个微批的梯度范数从 0.277 变为 0.089。差异在换注意力这一步已经出现。此处同时涉及不同的掩码表示、有效长度、计算内核和 BF16 舍入，未单独分解这几项原因。两臂均固定使用相同的训练实现，推理仍使用原生后端。结果只支持当前实现下的对照。

```bash
CUDA_VISIBLE_DEVICES=4 python -m "$study.precision_layers"
```

## 调度和版本核验

最先使用 GPU 4–7。在增加空闲 GPU 0–3 的许可后，三个组合可以并行。长轨迹与独立终点调度到不同卡上。每次只选择空闲卡，一个进程使用一张卡。同一组内按预算并行不同的串行训练和只读评测。单条混合轨迹上的后续更新始终依赖上一步。

[初始环境](../../../../../experiments/peft_replication/preflight/ouro-trace/dependencies-initial.json)和[扩充设备后的环境](../../../../../experiments/peft_replication/preflight/ouro-trace/dependencies.json)相差一个文件。[训练引擎](../../../../../experiments/peft_replication/engine.py)只扩大设备号检查和对应提示。对先前的运行，[审计器](../../../../../experiments/peft_replication/evidence.py)还原这两处文本并核验原文件完整 SHA-256，同时保留物理设备 4–7 的约束。新任务按新摘要核对。继续旧运行使用[原始代码版本](https://github.com/ivowang/LoopLoRA/tree/65f935b/experiments/peft_replication)和原训练目录，避免改写运行清单。

### PackedOuro 的中断恢复

训练进程收到两轮终止信号。每次在原设备上核对提交链、当前快照、优化器和各分支后，从最近一次完整提交继续。GPU 4 的评测也有一次中断，逐任务重新检查已落盘回答后续跑。只计算正式提交的更新。未提交部分的重复计算不计入样本预算。

| 恢复轮次 | 混合恢复步 | 串行恢复步 | 可比日志点 |
| --- | ---: | --- | ---: |
| 第一次 | 6,528 | 32k 组 1,920 步，512k 组 10,368 步 | 11 |
| 第二次 | 7,808 | 64k 组 1,280 步，512k 组 10,752 步 | 7 |

[重跑检查](../../../../../experiments/peft_replication/restart_check.py)把[全部 18 个重叠日志点](../../../../../experiments/peft_replication/diagnostics/ouro-trace/restart.json)的暴露量、阶段号及保留六位小数的交叉熵逐个与恢复后的日志、训练日程和正式记录对齐。未打印的中间步骤无法据此逐位核对。

另取 16k、32k、64k、128k、256k、512k 六次独立串行训练的首个共同保存点。这些训练分布在 GPU 0、1、6、7，第 128 步均看过 2,032 条样本和 4,064 个监督 token。128 步逐步更新记录和 LoRA 参数的 SHA-256 分别完全一致。上述记录只核对共同前缀，未用一条训练的权重初始化其他串行训练。

### PackedOuro 串行 512k 的 FOMC 标定

第 9,159 步后，第二项 FOMC 的 Fisher 压缩遇到一次 GPU 批量特征分解不收敛。原训练使用已固定的[异常处理](../../../../../experiments/ouro_peft_scaling/stable.py)。只有批内索引 5 的 72 × 2,048 矩阵改用 CPU FP64 SVD，保留秩 24。其他矩阵按原批大小在 GPU 求解。该次保留能量为 5,273,781.699276058，与独立 FP64 特征值计算的最优值 5,273,781.699276064 相差约 6 × 10⁻⁹。混合训练没有这项标定。

[只读重算](../../../../../experiments/peft_replication/calibration_replay.py)从第 11,264 步的恢复件提取前两项冻结分支与历史，核对它们和第 9,159 步提交的分支摘要。在另一张卡上按原 128 条输入、256 个监督 token、相同读出、种子和探针顺序重算第二项。33 次求解中的第 31 次复现了相同异常。重算后 48 份 2,048 × 24 历史矩阵与恢复件逐位相同。[重算记录](../../../../../experiments/peft_replication/diagnostics/ouro-trace/cl512-02-replay.json)保留阶段提交、恢复件、矩阵及脚本的校验值。

原始训练只保存了回退摘要。原始输入矩阵没有单独落盘。本地 `REP_ROOT/diagnostics/ouro-trace/calibration/cl512/02/` 下的矩阵来自这次重算。对其再次运行 CPU SVD，输出逐位相同。每次重算写入独立目录。归档核算时将记录与串行终点的冻结历史再次比对，检查 `calibration.csv` 中的重算摘要。

```bash
CUDA_VISIBLE_DEVICES=4 python -m experiments.peft_replication.calibration_replay cl512 2
```

## Inkling 的正式执行路径

**正式实验采用 Transformers 原生前向和反传。** [使用门控查表的试跑](diagnostics/inkling/lookup/README.md)已隔离，两个基准都从冻结的官方底座重新开始。每一组需单独通过初始化、历史保护、恢复、合并、长序列和生成检查。预检权重全部丢弃。

命令中的目录均由环境变量指定。Inkling 在独立 Python 环境中运行。先将通过 SHA-256 校验的原始快照放在 `INKLING_SNAPSHOT`，在空的 `REP_CACHE` 构建一次冻结权重索引。使用本仓库的[单卡存储核验](../../../../../experiments/trace-native-ce-seed11/inkling-storage.md)。每次启动重新核对 693 个文本张量。保留官方 BF16 和 FP32 张量、原生输出软截断、循环之间的消息传递和跨设备残差复制语义。视觉部分不参与。

```bash
study=experiments.peft_replication
CUDA_VISIBLE_DEVICES='' python -m experiments.trace-native-ce-seed11.inkling_storage \
  --snapshot "$INKLING_SNAPSHOT" --cache "$REP_CACHE"
tag=inkling-crg  # C 组使用 inkling-trace
python -m "$study.inkling_inputs" "$tag" --cpu
CUDA_VISIBLE_DEVICES=4 python -m "$study.inkling_softcap_check"
CUDA_VISIBLE_DEVICES=4 python -m "$study.inkling_inputs" "$tag"
CUDA_VISIBLE_DEVICES=4 python -m "$study.inkling" "$tag" mixed --pilot
CUDA_VISIBLE_DEVICES=4 python -m "$study.inkling" "$tag" cl512 --pilot
python -m "$study.dependencies" "$tag"
```

单卡加载器直接构造文本子模型。其默认生成配置会把 `<|content_model_end_sampling|>`（200006）作为结束符。预检和正式评测在本实验的局部上下文里加载发布快照的 `generation_config.json`，使用与分词器和监督标签一致的 `<|endoftext|>`（199999）作为 EOS，补齐 ID 为 199998，关闭采样。未改动上游加载器。

### 计算与显存

1. 使用 Transformers 的 Inkling 模型、原生相对位置偏置、注意力、路由、门控、专家矩阵乘法、输出软截断和三轮贪心生成。正式程序不导入实验性专家、门控或并行探针。适配器由仓库 AdapterBank 管理。按原版共享 Fisher 的 2、2、2、3、3、3 顺序逐条采样和标定。
2. 为在单卡容纳冻结模型，复用原仓库的压缩存储。前 20 层在调用分组乘法前按官方权重逐项还原 BF16，末 4 层直接保存 BF16。原生分组乘法贯穿训练与生成，关闭自动切换到逐 token 复制专家权重的 `batched_mm` 启发式选择。冻结的词嵌入不需要输入梯度。
3. TRACE 原生相对位置索引的反传在长序列上额外需要临时空间。训练入口用 Accelerate 将冻结的词嵌入和输出头保存在主机，调用前调回 GPU。超过 1,024 个监督 token 的微批在软截断时用 `save_on_cpu` 暂存反传所需的 FP32 张量。前向、反传和交叉熵仍在 GPU 完成。[固定随机 BF16 输入检查](../../../../../experiments/peft_replication/inkling_softcap_check.py)中，1,682 × 200,058 个位置的[软截断输出、交叉熵与输入梯度](../../../../../experiments/peft_replication/diagnostics/inkling/softcap.json)在暂存前后逐位一致，峰值减少 1,345,990,656 字节。
4. [生成](../../../../../experiments/peft_replication/inkling_decode.py)使用原生 `prefill_chunk_size`，逐批保存题号和截到首个 EOS 的 token ID。主评和重新加载后的独立合并使用相同分块。[CPU 审计](../../../../../experiments/peft_replication/inkling_evidence.py)重建输入、核验结束原因并重算分数。这个检查能检验重放一致性，未比较其他分块方式。

### 正式配置的单卡预检记录

各组在一张 RTX 5090 上分别跑通了混合更新、两阶段串行训练、恢复和合并生成。两组各取五个覆盖不同形状边界的实际生成批次完整解码，不计开发分。下表均为 PyTorch 实际分配显存的峰值，单位 MiB，四舍五入到整数。

| 依赖和实现摘要 | 混合预检 | 两阶段串行预检 | 生成压力检查 | 全开发集批数 |
| --- | ---: | ---: | ---: | ---: |
| [Inkling × CRG](../../../../../experiments/peft_replication/preflight/inkling-crg/dependencies.json) | [29,974](../../../../../experiments/peft_replication/preflight/inkling-crg/mixed.json) | [29,819](../../../../../experiments/peft_replication/preflight/inkling-crg/cl.json) | [29,799](../../../../../experiments/peft_replication/preflight/inkling-crg/prefill.json) | 28 |
| [Inkling × TRACE](../../../../../experiments/peft_replication/preflight/inkling-trace/dependencies.json) | [29,993](../../../../../experiments/peft_replication/preflight/inkling-trace/mixed.json) | [30,040](../../../../../experiments/peft_replication/preflight/inkling-trace/cl.json) | [28,969](../../../../../experiments/peft_replication/preflight/inkling-trace/prefill.json) | 41 |

两组均在中途保存优化器和随机状态，下一步的梯度、训练统计和更新后因子逐位一致。串行另核对旧分支冻结、历史惩罚、长样本标定。训练预检的总时间可包含预加载主机张量后等待前一进程释放设备的时间，不能据此估计训练吞吐。

TRACE 使用原生相对位置偏置后，直接常驻全部词表权重的试跑在长序列反传时显存不足。用 Accelerate 管理两块冻结权重后通过。训练预检末尾的小样生成会触发 Transformers 对首个参数暂存在 meta 设备的告警。实际执行层按钩子调回 CUDA，两种合并结果及生成 token 相同。初次生成压力检查和 CRG 评测均让词表权重常驻显存。TRACE 正式评测沿用训练时的词表暂存。两组的短卷积均使用当前 Transformers 自带的 PyTorch 回退实现。

### 用两张卡展开官方 Inkling 权重

[对照程序](../../../../../experiments/peft_replication/inkling_reference.py)在独立进程中调用仓库的[双卡加载器](../../../../../looplora/inkling.py)。Transformers 的 `Inkling2LoopForCausalLM.from_pretrained` 直接读取发布快照。两张卡合计存放 48.60 GiB 的完整文本权重，保留各张量原始 BF16 与 FP32 类型。先对 693 个张量逐个计算摘要，再与单卡程序使用的官方权重清单核对。此路径不调用单卡的专家投影展开或残差复制函数。

训练对照从底座在内存中重做 1k 档。单卡和双卡分别与正式记录逐步核对批次、监督量、激活分支、交叉熵、正则项、梯度范数和微批数，在每个提交点核对任务内优化器步数与分支权重。串行组还核对每项标定记录和最终保存的全部 Fisher 历史。原混合轨迹的早期 AdamW 动量未长期保留。

两次重做另外记录每步裁剪前的完整梯度、更新后的可训练参数和 AdamW 状态的 SHA-256。[独立核对程序](../../../../../experiments/peft_replication/inkling_reference_check.py)比较两个进程每一步的三个摘要，排除两份回执各自通过日志检查、但中间张量不同的情形。逐步张量的比较限于这两次重做。

生成对照从正式适配器独立合并 Q、V 权重。每次按正式批次重新生成，核对每道题的 token ID，包含出现的第一个 EOS。两种存储方式使用相同的 Transformers 版本、原生算子、分批和生成配置。单卡与双卡回执分别写入 `REP_ROOT/diagnostics/<组合>/compact/` 和 `expanded/`，不修改正式检查点、回答或成绩。以下命令以 TRACE 1k 为例。若双卡显存不足，可加 `--stage-vocab` 在主机暂存词嵌入与输出头，回执会记录该设置。

```bash
study=experiments.peft_replication
for arm in mixed cl; do
  CUDA_VISIBLE_DEVICES=4 python -m "$study.inkling_reference" inkling-trace train "$arm" --budget 1000 --compact
  CUDA_VISIBLE_DEVICES=4,5 python -m "$study.inkling_reference" inkling-trace train "$arm" --budget 1000
  CUDA_VISIBLE_DEVICES=4,5 python -m "$study.inkling_reference" inkling-trace generate "$arm" --budget 1000
done
CUDA_VISIBLE_DEVICES="" python -m "$study.inkling_reference_check" inkling-trace --live --train --budget 1000
```

### 仅保留的数值诊断

[直接读取压缩码的专家乘法](../../../../../experiments/peft_replication/inkling_gemm.py)与[在同一行的副本上并行做三个探针](../../../../../experiments/peft_replication/inkling_probes.py)只用于数值诊断。四个训练批次均从首阶段同一初始化进行一次更新。批次名称仅标记日程来源。两个对照都采用仓库的相对位置偏置优化。以下比较同时更换专家乘法与门控的联合原型和原生 `grouped_mm` 与原生门控。梯度余弦差异无法单独归因于某一项替换。

| 批次 | [默认精度](../../../../../experiments/peft_replication/diagnostics/inkling/default.json) | [关闭 BF16 降精度累加](../../../../../experiments/peft_replication/diagnostics/inkling/strict.json) |
| --- | ---: | ---: |
| CRG 混合 1 | 0.8375 | 0.9217 |
| CRG 串行 24,309 | 0.9112 | 0.9577 |
| TRACE 混合 1 | 0.5488 | 0.2432 |
| TRACE 串行 21,428 | 0.7890 | 0.7065 |

在第 12、23 层用单位向量核对乘法和反向的权重列，包含空专家和跨块行数，抽检的值完全一致。整模训练中仍观察到上述梯度差异。对单条 CRG 样本的六个探针，随机状态和抽样 token 一致，并行与逐次计算的梯度余弦最低约 0.486。正式运行舍弃这两项加速。另一条关闭 split-K 的试验因当前 cuBLAS 后端不支持而退出，没有用于正式运行。预检未参考开发集分数选取配置。

复现这批旧诊断可运行下面的命令。诊断会显式调用实验性模块，产物只进 `diagnostics`。

```bash
CUDA_VISIBLE_DEVICES=4 python -m "$study.inkling_precision"
CUDA_VISIBLE_DEVICES=4 python -m "$study.inkling_precision" --no-reduced-precision
```

### 正式训练和评测

Inkling 使用专用入口。`inkling_recipe.py` 将两种正式预检与模型实现、软件源码及运行入口绑定，主程序和后续审计都会校验。旧预检或通过通用训练入口得到的 Inkling 清单无法通过审计。每组单独核对生成压力检查和软截断检查的摘要。以下以 B 组首档为例。混合轨迹的 `--stop` 在指定步保存恢复点并退出。如果这一步恰好是评测档位，还会同时导出适配器。省略时按连续日程运行到 512k。临时停止后用同一命令去掉 `--stop` 恢复。续训前用 [evidence.chain](../../../../../experiments/peft_replication/evidence.py) 的 `recovery=True, tensors=True` 核对提交链、优化器状态和评测权重。C 组首档对应 64 步。

```bash
CUDA_VISIBLE_DEVICES=4 python -m "$study.inkling" inkling-crg mixed --stop 60
CUDA_VISIBLE_DEVICES=4 python -m "$study.inkling" inkling-crg cl001
CUDA_VISIBLE_DEVICES=4 python -m "$study.inkling_decode" inkling-crg --budget 1000
python -m "$study.report" inkling-crg
python -m "$study.ledger" inkling-crg
```

同卡连续运行几档独立串行训练时可用 [serial.py](../../../../../experiments/peft_replication/serial.py)。每一档使用独立的训练进程和目录，检查空闲卡、依赖、预检与恢复件。训练结束后核对权重和 Fisher 历史，再把主评与重放放到两个独立进程中执行。设备锁由子进程继承，仅协调同一 `REP_ROOT` 下的 `serial` 命令。每次启动还检查物理显存与占卡进程。传入的列表只规定卡上执行次序。不同预算不传递学习状态。

```bash
CUDA_VISIBLE_DEVICES=6 python -m experiments.peft_replication.serial inkling-crg --budget 1000 2000
```

默认 `--evaluate both` 要求评测时已有相应混合检查点。只训练可用 `--evaluate none`，只评测串行终点可用 `--evaluate cl`。选用 `--evaluate available` 时，如果混合轨迹尚未达到该档，先对串行终点做主评与重放，并记录 `mixed_pending`。混合模型就绪后用同一档的 `serial --evaluate both` 补评，程序会复用已经完成的串行训练和评测。CRG 也可以单独运行 `inkling_decode --arm mixed`。TRACE 由 `serial` 调用 `trace_decode`，在续跑和补评时保持相同入口，使分段日志完整。任一方法未完成的档位都不进入配对报告。正式原机核验可加 `--archived`。

**混合检查点先到时。** 可在另一张空闲卡上提前执行 Inkling 混合组的主评和重放。此时 `serial --evaluate mixed` 只读取已提交的混合检查点，不启动串行训练，也不读取仍在更新的串行恢复件。下面以 TRACE 256k 为例。

```bash
CUDA_VISIBLE_DEVICES=4 python -m experiments.peft_replication.serial inkling-trace --budget 256000 --evaluate mixed --archived
```

主评和重放仍由两个独立进程调用同一个解码入口。每个预算的生成日志在子进程执行期间加锁，避免多段加载及生成事件交错。若串行训练使用早期版本的调度程序，须在它开始评测前结束提前评测。随后 `--evaluate available` 或 `--evaluate both` 会核验已完成任务的来源、代码和文件摘要，复用混合结果并生成串行回答。只有两组各自通过重放及逐批审计后才纳入曲线。

### Inkling 在 TRACE 上的跨卡续训

调整可用设备时，三条轨迹在任务内部暂停。每条轨迹单独保留最后一次完整提交的训练记录、恢复件和暂停前的日志。恢复件包含适配器参数、已经冻结的 Fisher 历史、当前任务的 AdamW 状态和 CPU、CUDA 随机数状态。混合组沿用同一个优化器。每次只从提交步的下一步开始，尚未提交的计算重做后只记一次。表内的步数是已完成的更新数。

| 轨迹 | 恢复步 | 已暴露样本 | 监督 token | 当时的优化器步 | 恢复后的首个完整区间 |
| --- | ---: | ---: | ---: | ---: | --- |
| 混合 | 17,152 | 271,695 | 15,803,749 | 17,152 | 17,153–17,280 |
| 串行 128k | 7,040 | 111,340 | 6,299,180 | 96 | 7,041–7,168 |
| 串行 512k | 15,744 | 249,749 | 7,653,352 | 2,005 | 15,745–15,872 |

[日志检查](../../../../../experiments/peft_replication/restart_check.py)对比暂停前后重复出现的步数、暴露量、任务阶段和保留六位小数的交叉熵。暂停前未提交的步骤只有部分日志，未保存逐步权重。[独立复算](../../../../../experiments/peft_replication/resume_audit.py)另从保存的恢复件出发，在不同于正式续训的设备上用同一原生训练入口复算表中的 128 步。复算使用独立临时目录，不会向正式轨迹写入训练记录或评测权重。逐步检查批次、监督量、交叉熵、正则项和梯度范数，在区间末尾逐位核对参数、Fisher 历史、优化器及随机数状态。复算工作量另计。

原机在 `REP_ROOT/diagnostics/inkling-trace/reallocation-20261221/` 中保留每条轨迹区间两端的恢复件，文件名为 `<轨迹>-<六位步数>.pt`。正式训练每次提交都会轮换恢复件。下面以混合轨迹为例，第一条命令在第 17,280 步提交后、下一次提交前保存区间末尾的恢复件。第二条和第三条分别核对正式记录和复算区间。

```bash
python -m experiments.peft_replication.resume_audit retain mixed
python -m experiments.peft_replication.resume_audit inspect mixed
CUDA_VISIBLE_DEVICES=4 python -m experiments.peft_replication.resume_audit replay mixed
```

三条轨迹在迁移前后均可比的七个日志点全部吻合。其中[混合组的独立复算](../../../../../experiments/peft_replication/diagnostics/inkling-trace/mixed-restart.json)覆盖第 17,153–17,280 步，2,032 次样本暴露、118,516 个监督 token。GPU 4 与 GPU 6 的逐步记录相同，区间末尾的适配器、AdamW 和随机数状态逐位一致。

[512k 串行复算](../../../../../experiments/peft_replication/diagnostics/inkling-trace/cl512-restart.json)覆盖第四项的第 15,745–15,872 步，2,032 次样本暴露、29,061 个监督 token。任务内的 AdamW 从第 2,005 步走到第 2,133 步。GPU 4 复算与 GPU 7 正式续训的 128 步记录完全相同，末尾的适配器、前三项 Fisher 历史、优化器及随机数状态逐位一致。

### TRACE 的词表暂存与评测复核

1k 混合模型首次在 C-STANCE 第二批（118 行，补齐到 230 个 token，预填充分块 32）显存不足。换用 CUDA 异步分配器后在同一批仍然失败。两次都没有生成该任务的完整结果。将第一批唯一的完整记录移至独立检查目录，保留训练、分批、原生前向和生成参数。此后所有 Inkling × TRACE 主评和重放都从同一个[专用入口](../../../../../experiments/peft_replication/trace_decode.py)启动。Accelerate 将冻结的输入词嵌入和输出头暂存于主机，使用时加载至 CUDA，程序仍调用原生模型计算。

在相同 1k 混合权重上[测试五个批次](../../../../../experiments/peft_replication/diagnostics/inkling-trace/placement.json)。C-STANCE 首批 128 题在常驻和暂存下的全部 token 逐题相同，分配峰值从 28,761 降至 26,998 MiB。原本失败的第二批通过，峰值 28,648 MiB。随后从首批重新评测，隔离记录和额外测试都不参与计分。首批只验证该输入上的等价性，其他批次的复核来自正式主评与独立重放。

[逐批审计](../../../../../experiments/peft_replication/trace_provenance.py)在生成成绩表和运行 `ledger --archived` 时均检查日志。程序按加载事件分段，将每批的任务、批号、大小、补齐宽度、预填充分块、耗时与显存峰值对齐至暂存凭证之后的生成日志。每次加载都必须重新确认 693 个权重张量和暂存配置。同一预算的主评和重放每个模型各有 41 批，共 1,683 题。原机补评也走 `serial`，以便保留同一份日志。原始训练与生成程序的固定校验和不变，新增入口另存 SHA-256。

### Inkling × TRACE 串行 512k 的 C-STANCE 标定

首项第 4,579 步后，压缩 Fisher 摘要时，批内索引 17 的 72 × 2,304 矩阵在 GPU 上特征分解未收敛。已固定的[回退函数](../../../../../experiments/ouro_peft_scaling/stable.py)仅对它使用 CPU FP64 SVD。保留秩 24 后，保留能量为 272,373.88152275805，独立求得的最优值为 272,373.88152275846。其他投影继续用原批大小在 GPU 计算。

[在另一张卡上复算](../../../../../experiments/peft_replication/inkling_calibration.py)时，从第 9,472 步的恢复件只读取已冻结的首项分支，重新加载原生 Inkling 和相同的词表暂存。按原来的 128 条输入、256 个监督 token、六次读出和种子 101917 重做标定，不做参数更新。129 次求解中的第 56 次在同一投影复现该异常。24 份 2,304 × 24 历史矩阵和第 4,579 步独立留存的原始恢复件逐位相同，也与后续阶段的冻结历史匹配。[复算记录和摘要](../../../../../experiments/peft_replication/diagnostics/inkling-trace/cl512-01-replay.json)

原训练只保存异常摘要与最终历史矩阵。复算另存了发生异常时的中间矩阵，无法逐位比对当时未保存的中间输入。用 1、2、3 个 CPU 线程对复算矩阵分别重做 SVD，所得 FP32 矩阵均逐位一致。核算对 FP64 能量归约使用相对和绝对容差 10⁻¹²，输入和保留矩阵仍按字节校验。

```bash
CUDA_VISIBLE_DEVICES=1 python -m experiments.peft_replication.inkling_calibration inkling-trace cl512 1
```

### Inkling × CRG 串行 128k 的 Isomorphic Strings 标定

第六个任务结束时，第 4,800 步的 72 × 2,304 矩阵在零起始索引 11 处触发一次相同的 SVD 回退。另存这一时刻的完整恢复件。在另一张卡上从第 7,808 步恢复的冻结前六项分支重做标定，使用相同的 128 条输入、256 个监督 token 和种子 101922。第 116/129 次求解复现回退。24 份历史矩阵与第 4,800 步留存值逐位一致。1、2、3 个 CPU 线程各自重做中间矩阵 SVD 的核验也通过。[复算摘要](../../../../../experiments/peft_replication/diagnostics/inkling-crg/cl128-06-replay.json)

```bash
CUDA_VISIBLE_DEVICES=5 python -m experiments.peft_replication.inkling_calibration inkling-crg cl128 6
```

### Inkling × CRG 串行 256k 的 Rotate Matrix 标定

第 12,800 步完成第八个任务。Fisher 标定中，批内索引 22 的 72 × 2,304 矩阵触发一次 SVD 回退。保存该步的完整恢复件后，在 GPU 3 从第 15,232 步的冻结前八项分支重算第八项标定。128 条输入、4,450 个监督 token 和种子 101924 均与 GPU 6 原训练相同。第 36/129 次求解在同一索引复现回退。24 份历史矩阵与第 12,800 步保存值逐位一致。1、2、3 个 CPU 线程对重放捕获矩阵的独立 SVD 复算均通过。[复算摘要](../../../../../experiments/peft_replication/diagnostics/inkling-crg/cl256-08-replay.json)

```bash
CUDA_VISIBLE_DEVICES=3 python -m experiments.peft_replication.inkling_calibration inkling-crg cl256 8
```

### Inkling × CRG 串行 512k 的 Isomorphic Strings 标定

第 19,200 步完成第六个任务。Fisher 标定中，批内索引 17 的 72 × 2,304 矩阵触发一次 SVD 回退。保存该步的完整恢复件后，在 GPU 5 从第 19,328 步的冻结前六项分支重算第六项标定。128 条输入、256 个监督 token 和种子 101922 均与 GPU 4 原训练相同。第 86/129 次求解在同一索引复现回退。所得 24 份历史矩阵与第 19,200 步保存值逐位一致。用 1、2、3 个 CPU 线程分别对重放捕获的中间矩阵做 SVD，三次保留的秩 24 矩阵逐位一致。[复算摘要](../../../../../experiments/peft_replication/diagnostics/inkling-crg/cl512-06-replay.json)

```bash
CUDA_VISIBLE_DEVICES=5 python -m experiments.peft_replication.inkling_calibration inkling-crg cl512 6
```

### Inkling × TRACE 串行 32k 的 NumGLUE-ds 标定

第七项在第 1,742 步后压缩 Fisher 摘要。批内索引 14 的 72 × 2,304 矩阵触发一次 SVD 回退。另存本步恢复件。训练完成后，另一张卡从第 2,030 步的冻结历史重放前七项分支，按相同的 128 条输入、305 个监督 token 和种子 101923 重算第七项标定。第 74/129 次求解复现回退，24 份历史矩阵与训练时留存的矩阵逐位一致。1、2、3 个 CPU 线程对捕获矩阵的独立复算均通过。[复算摘要](../../../../../experiments/peft_replication/diagnostics/inkling-trace/cl032-07-replay.json)

```bash
CUDA_VISIBLE_DEVICES=6 python -m experiments.peft_replication.inkling_calibration inkling-trace cl032 7
```

### Inkling × TRACE 串行 128k 的 NumGLUE-cm 标定

第 5,921 步完成第六项。GPU 3 在批内索引 1 的 72 × 2,304 矩阵触发一次 SVD 回退。另存阶段恢复件，在 GPU 6 从该步的六个冻结分支重算 128 条输入、294 个监督 token，种子 101922。第 21/129 次求解复现相同回退。24 份历史矩阵与第 5,921 步留存的原件及第 6,144 步的冻结历史逐位一致。[复算摘要](../../../../../experiments/peft_replication/diagnostics/inkling-trace/cl128-06-replay.json)

```bash
CUDA_VISIBLE_DEVICES=6 python -m experiments.peft_replication.inkling_calibration inkling-trace cl128 6
```

### Inkling × TRACE 串行 512k 的 Py150 标定

GPU 7 在第 18,319 步结束第四项。Fisher 压缩中，批内索引 10 的 72 × 2,304 矩阵触发一次 SVD 回退。保存此步恢复件，再用 GPU 4 从第 18,432 步恢复冻结的前四个分支。用同样的 128 条输入、1,872 个监督 token 和种子 101920 重算第四项，第 63/129 次求解复现相同回退。24 份历史矩阵均与第 18,319 步保存的原件逐位一致。[复算摘要](../../../../../experiments/peft_replication/diagnostics/inkling-trace/cl512-04-replay.json)

```bash
CUDA_VISIBLE_DEVICES=4 python -m experiments.peft_replication.inkling_calibration inkling-trace cl512 4
```

### Inkling 的 CPU 复算

用[同一程序](../../../../../experiments/peft_replication/fallback_threads.py)在 1、2、3 个 CPU 线程的独立进程中复算以上七次回退。七次捕获的秩 24 矩阵均在三个配置下逐位一致。记录列出输出摘要和逐元素检查结果，覆盖 CRG 的 [128k](../../../../../experiments/peft_replication/diagnostics/inkling-crg/cl128-06-threads.json)、[256k](../../../../../experiments/peft_replication/diagnostics/inkling-crg/cl256-08-threads.json)、[512k](../../../../../experiments/peft_replication/diagnostics/inkling-crg/cl512-06-threads.json) 及 TRACE 的 [32k](../../../../../experiments/peft_replication/diagnostics/inkling-trace/cl032-07-threads.json)、[128k](../../../../../experiments/peft_replication/diagnostics/inkling-trace/cl128-06-threads.json)、[512k 首项](../../../../../experiments/peft_replication/diagnostics/inkling-trace/cl512-01-threads.json)、[512k 第四项](../../../../../experiments/peft_replication/diagnostics/inkling-trace/cl512-04-threads.json)。

### 成绩和证据

[汇总脚本](../../../../../experiments/peft_replication/report.py)仅纳入同一档两臂都通过[逐题复核](../../../../../experiments/peft_replication/audit.py)的结果。未完成时只列已测点，十档全齐后加 `--final` 做完整性检查。原始回答与训练记录在 `REP_ROOT`。发布表格中的摘要分别指向评测适配器、主评输出、独立重放和逐题文本。分差在未舍入分数上计算。表格中的空白表示该指标不适用或在已测点尚未达到。

生成报告时，先运行 `python -m "$study.report" "$tag"`，再执行 `python -m "$study.ledger" "$tag"`。有两档以上的结果时，用安装了 Matplotlib 的环境运行 `python -m "$study.figure" "$tag"`。在同一目录生成两幅独立图和合并图，导出 PNG、PDF、SVG。横轴保留全部十档，缺测处留空。在该绘图环境运行 `python -m pytest -q experiments/peft_replication/test_figure.py` 可检查缺档、图例和脚注位置。未安装 Matplotlib 的训练环境会跳过这组测试。

[训练核算](../../../../../experiments/peft_replication/ledger.py)逐步按输入长度、行数和位置上限独立重建微批数，再对照训练记录和事先锁定的成本表。`training.csv` 每个模型一行，混合取累计值，各行不相加。时间只统计正式提交的训练区间，含标定和状态保存，不含中断后的额外重算、进程启动或评测。显存是这些区间记录的 PyTorch 分配峰值。`calibration.csv` 按阶段记录读入的样本量、六轮探针的前反传次数、保留能量与数值回退。标定行与探针次数都不计入暴露量。

正式更新与预检的共同部分还要逐步核对初始分支、监督 token、微批数、未舍入损失、惩罚与梯度范数。混合预检的前两次更新沿用正式日程。串行预检在第一步后便用五条样本标定并切到下一项，因此和正式训练只比较第一步。各次串行训练仍独立从底座出发。

各档独立串行训练的首项任务采用相同的样本流和分批。每当新增一个完整配对，`prefixes.csv` 会按预算由小到大比较相邻的已完成档位。在较小档位结束首项任务前，核对每步批次摘要、初始化、未舍入交叉熵、惩罚、梯度范数、监督量与微批数。共同保存步另比对分支因子的 SHA-256。首行没有较小档位。共同保存点为零时只能确认逐步记录一致，不能推断每步参数逐位相同。后续各项从不同端点进入，不作这种比对。此处采用严格相等。换设备或数值环境复现时，浮点微差也可导致核验停止，需分别检查批次摘要和数值记录。

核算时逐份检查归档中的共享源码、预检、分词器及配置。`--final` 还要求十档齐全，重新核对软件版本和模型权重文件。原始运行加 `--archived` 将本地环境清单与已发布清单的 SHA-256 对齐。新机器上的预检会有不同的时间与显存记录，独立复现时省略该选项。两份 Inkling 预检共用一次软截断检查，在同一个 `REP_ROOT` 下只生成一次。

### 在另一台机器上复核十档成绩

每个压缩包包含 11 条训练轨迹、20 个端点的主评与重放、两次生成的分批记录和输出 token。无需自行解压。原始底座、适配器权重、优化器状态、数据集和输入提示都不在压缩包内。

| 原始记录 | 更新步数 | 分步记录文件 | 主评回答 | 重放回答 |
| --- | ---: | ---: | ---: | ---: |
| [Ouro × TRACE 原生](report/ouro-trace/records.zip) | 96,903 | 840 | 33,660 | 33,660 |
| [Inkling × CRG](report/inkling-crg/records.zip) | 95,930 | 834 | 51,200 | 51,200 |

使用上文对应模型的 Python 环境和分词器。设置 `REP_DATA` 指向原有输入目录，Inkling 另需 `INKLING_SNAPSHOT`，Ouro 另需 `LOOPLORA_OURO_SNAPSHOT`。每项任务都需 `dev.jsonl` 和 `test.jsonl`。程序按清单核对两个切分的摘要，使用测试题提示过滤开发集中的重合提示。测试题不计分。以下命令无需 GPU、`REP_ROOT` 或训练权重。

```bash
# 在各自的 Transformers 环境下分开执行
CUDA_VISIBLE_DEVICES="" python -m experiments.peft_replication.records verify ouro-trace
CUDA_VISIBLE_DEVICES="" python -m experiments.peft_replication.records verify inkling-crg
```

[核验程序](../../../../../experiments/peft_replication/records.py)在临时目录中按 11 份训练清单逐步重建有效批、样本数、微批数、监督 token 数和标定索引，核对各步所在记录的父摘要与公开的 `training.csv`。随后用固定分词器核对两次生成，逐题重新判分，在临时目录重建分数、逐项分差、宏平均、首次达到及回落、适用的空白检查和报告正文，逐文件对照已发表版本。

存档核验只能检查权重摘要。原机另用 `report --final` 与 `ledger --final --archived` 核对实际模型、恢复件、训练环境和标定重放。两项核验通过后，在对应的原生实验目录环境将上面命令的 `verify` 换成 `pack` 可重建压缩包。打包程序只在十档完整且重建的报告与原文件相同时发布。

### 回答格式与首个 token 检查

[复算程序](../../../../../experiments/peft_replication/audit.py)在确认主评与重放一致后，按任务记录首个 token 即 EOS、空字符串、仅含空白及无 EOS 达到上限的题数。首个即 EOS 是空字符串的子集。纯空白需要至少一个字符。到达上限可能与空白重叠。CRG 还记录[原始判分器](../../../../../looplora/crg_scoring.py)认可的格式数和答对数。所有原始回答都参与计分。

两个 TRACE 组合还输出 `whitespace.csv`。四项整串准确率只在附加检查中去除输出两端空白。ScienceQA 只去掉输出前导空白再取首字符。保留逐题从错到对、从对到错的数量。`delta_change_pp` 是调整后串行与混合分差的变化除以八，五项合计应等于调整后的 OP 分差减原分差。`first_space` 只计首字符为空格 U+0020，`first_lf` 只计首字符为换行 U+000A。两者都是 `leading_whitespace` 的子集。其余三项仍按原始指标计分。

Inkling × CRG 的 1k 串行端点有 1,094 题立即结束。为检查这种现象是否依赖推理时合并适配器，另用下列命令对两组全部 2,560 条提示分别生成一个 token。分组、补齐和预填充分块从原始生成上限重建。重新合并的首个 token 要与完整生成逐题一致。在合并权重下另做一次不切分提示的预填充，保留每题左补齐宽度，在 4,096 个位置的限制下减小批量。这个对照同时改变分块和批量。随后恢复原分批，保留相同因子，关闭权重合并，调用原有低秩分支，再记录首个 token。另用混合组载入的原始冻结投影测量底座。两种计算路径还涉及因子的类型转换和乘加顺序，只能检查输出对执行路径的敏感性。诊断只写入独立目录，不参与评分、选点或继续训练。

```bash
CUDA_VISIBLE_DEVICES=0 python -m experiments.peft_replication.first_token inkling-crg --budget 1000
```

[首步检查记录](../../../../../experiments/peft_replication/diagnostics/inkling-crg/first_token_1000.json)按任务保存计数和逐题 token 文件的摘要。正式结果的两个端点在新的单步合并生成中共 5,120 题全部重现首个 token。底座用原 28 批生成时，116 题首个即 EOS，均属于 String Manipulation。

| 1k 生成设置 | 批数 | 混合首个即 EOS | 串行首个即 EOS | 与正式首个 token 相同，混合 / 串行 |
| --- | ---: | ---: | ---: | ---: |
| 正式合并，原分块 | 28 | 0 | 1,094 | 2,560 / 2,560 |
| 低秩分支单独计算，原分块 | 28 | 0 | 1,105 | 2,405 / 2,361 |
| 正式合并，完整提示预填充 | 98 | 0 | 1,127 | 2,407 / 2,351 |

串行原有的 1,094 题中，1,007 题在低秩分支单独计算时仍直接结束，1,011 题在完整提示预填充时仍直接结束。两种改变都会影响具体题目的首步输出。大批立即结束的现象在两项检查中都保留。没有对辅助设置重算完整回答或准确率。

### 同一基准的跨模型对照

在两种模型各自生成报告后，用 [cross_model.py](../../../../../experiments/peft_replication/cross_model.py) 对齐共同完成的档位。原 Ouro × CRG 读取已发布的分数和预算，检查两个文件的 SHA-256 以及十档各任务的样本顺序。新报告核对任务数、答对题数、更新步数、监督量和宏平均。TRACE 还要检查两种模型的混合和串行批次摘要分别一致。

```bash
python -m experiments.peft_replication.cross_model crg
python -m experiments.peft_replication.cross_model trace
```

每个基准单独输出到 `report/comparison-<基准>`，加 `--final` 要求十档齐全。`averages.csv` 保留两种方法在两个底座上的宏平均和两种分词器的监督量。`tasks.csv` 在同一行列出四个绝对分数、两个模型内部的分差和方向。仅当两个模型都没有平分时才统计方向相同或相反。任一模型平分的情况另列。

### 离线查看同一任务在两个模型上的曲线

下载[离线对照页](report/comparison.html)后用浏览器打开。选择基准、任务或样本暴露量，两张图和下表会同步更新。每个基准默认显示两种模型共同完成的最大档位。尚无共同档位时显示已有配对中的最大档位。图上只连接相邻且已复核的点。页面内的 CSV 按当前基准导出全部已复核的任务与宏平均。

```bash
python -m experiments.peft_replication.viewer
python -m experiments.peft_replication.check_viewer --browser /path/to/chromium
```

[生成脚本](../../../../../experiments/peft_replication/viewer.py)使用 [原始 CRG 数据](../ouro-crg/report/) 和各组的全精度表格。最终版生成加 `--final` 要求四组均为十档。可选的 [Playwright 检查](../../../../../experiments/peft_replication/check_viewer.py)在断网的 Chromium 中遍历每项任务、预算和模型，核对图点、连线、表格与下载，并检查九种视口宽度。图中空白和表格横线都表示该档尚无完整的两臂结果。
