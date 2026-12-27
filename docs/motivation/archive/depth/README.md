# Ouro 在不同固定循环深度下的全参数持续微调

[动机实验](../../README.md) › [历史实验](../README.md)

[CRG 与 TRACE 四深度实验](extension/README.md)已完成。相对单轮，四轮在 CRG 上多遗忘 **6.23 ± 1.36** 个百分点，在 TRACE 上的差值为 **−0.21 ± 0.69** 个百分点。两套基准均无种子满足四档严格递增。这里报告三个配对洗牌种子的均值与样本标准差。见[对照图](extension/report/depth.pdf)、[完整复核命令](extension/REPRODUCE.md)及[审查记录](extension/review.md)。

下文保留最初的 CRG 三深度实验，便于核对追加比较之前的结论。

本研究检验同一 Ouro-1.4B 在等训练数据、等更新次数下，训练和推理深度一起从 2 增至 3 再增至 4 时，CRG 旧任务遗忘怎样变化。[训练和核验代码](../../../../experiments/ouro_crg_full_sft/)沿用仓库的数据生成、编码、批次和判题函数。底座与数据的对照版本为 `2559d6e`。本文件的首个提交记录查看实验分数之前的设计。另见[审查与复核记录](review.md)。

## 主要结果

**在这组 CRG 实验中，d=4 比 d=2 平均多遗忘 2.47 个百分点。三个种子均出现这一差异，但没有一次满足 F(2) < F(3) < F(4)。** 本实验支持原生四轮与两轮之间的差异，无法据此声称每增加一轮都会加重遗忘。

F = −BWT，按前九项任务各自刚学完到学完第十项的正确率下降计算，单位为百分点。每组使用相同的 3,600 道旧题。差值先配对计算，再求均值和种子间样本标准差。

| 训练种子 | F(2) | F(3) | F(4) | F(4) − F(2) |
| --- | ---: | ---: | ---: | ---: |
| [11，主结果](report/seed11/summary.md) | 17.83 | 22.19 | 21.89 | +4.06 |
| [22](report/seed22/summary.md) | 23.81 | 21.25 | 24.67 | +0.86 |
| [33](report/seed33/summary.md) | 22.14 | 18.03 | 24.64 | +2.50 |
| 均值 ± 标准差 | 21.26 ± 3.08 | 20.49 ± 2.18 | 23.73 ± 1.60 | +2.47 ± 1.60 |

![各深度的遗忘、旧任务得分与共同答对题的转错率](report/depth.png)

[结果总表](report/summary.md) · [主图 PDF](report/depth.pdf) · [逐阶段与逐任务图 PDF](report/diagnostics.pdf) · [输出诊断](report/matrix/summary.md) · [数据与配方](#预先确定的比较)

**如何解读差值**。在旧任务上，d=4 的即时正确率比 d=2 高 2.03 个百分点，最终正确率低 0.44 个百分点。两者相减得到 2.47 个百分点的遗忘差。种子 22 和 33 上，d=4 的旧任务最终正确率还略高于 d=2。若在每个种子内只看三个深度刚学完都答对的题，d=4 与 d=2 的逐题转错率差依次为 +7.39、−0.97、−0.77 个百分点，方向不一致。三个种子入选的题目可以不同。

**任务与输出的影响**。仅在统计时去掉任一旧任务，F(4) − F(2) 的三次均值始终为正。在事后枚举的 36 种双任务剔除组合中，仅同时去掉 jugs 和 rotate_matrix 时差值反向，为 −0.96 个百分点。两者也占额外净转格式无效的 439 / 501 题次。格式错误与内容错误可能同时出现。不能把整个分差解读为内部知识丢失。[诊断计划](matrix.md)在看到种子 11 的结果后记录，随后用另外两个种子复查了矩阵首行提前停止的现象。

### 论文可用表述

> We fine-tuned Ouro-1.4B sequentially on ten CRG tasks, fixing the same loop depth during training and inference. Across three paired training shuffles, mean forgetting (−BWT) was 21.26, 20.49, and 23.73 percentage points at depths 2, 3, and 4, respectively. The native four-loop model showed greater forgetting than the two-loop model in all three runs (paired difference of 2.47 ± 1.60 points, mean ± sample SD). No run showed a strictly monotonic increase across all three depths. The four-loop model scored 2.03 points higher immediately after learning the old tasks and 0.44 points lower at the end. These results describe one checkpoint and task order under equal update and token budgets.

## 预先确定的比较

三条轨迹各自从同一份 [Ouro-1.4B 权重](https://huggingface.co/ByteDance/Ouro-1.4B/tree/574fa66cb8bf5abdc979642d01cf2b79b16bfab1) 独立开始。训练、阶段 0 和后续各阶段生成均固定在各自的深度。禁止自适应提前退出，只在第 d 轮对答案 token 和 EOS 计算平均交叉熵，全程对循环反向传播。优化包含词嵌入、循环核、归一化层及词表头。提前退出门独立于固定深度的预测路径，原样保留并审计其无梯度。无 LoRA、历史正则、回放或任务提示。

全参数训练覆盖固定深度路径上的 267 个张量，共 1,434,650,624 个参数。模型的其余 2,049 个参数属于独立早退门。各轮非零梯度与 FP32 主权重恢复结果见 [d=2](../../../../experiments/ouro_crg_full_sft/preflight/bptt-d2.json)、[d=3](../../../../experiments/ouro_crg_full_sft/preflight/bptt-d3.json) 和 [d=4](../../../../experiments/ouro_crg_full_sft/preflight/bptt-d4.json) 的实测记录。

采用[主实验 CRG 清单](../../../../experiments/crg-algorithmic-seed11/data-manifest.json)和[同一套验证器](../../../../looplora/crg_scoring.py)，数据种子 20261212，模型种子 11。任务依次为 base_conversion、binary_alternation、binary_matrix、caesar_cipher、cryptarithm、isomorphic_strings、jugs、rotate_matrix、string_manipulation 和 ab。每任务训练 1,600 例、开发 256 例、测试 400 例。三遍训练，有效批量 16，最长 2,048 个 token，每阶段 300 步。沿用主实验的阶段种子、分窗按长度组批、逐题提示及各任务生成上限。每条轨迹累计 3,000 步、48,000 次样本暴露、865,647 个监督 token。每阶段从上一阶段完整权重继续，按主实验重置 AdamW，固定学习率，权重衰减为零，全局梯度范数上限 1。使用 BF16 计算和 FP32 主权重、优化器状态。

## 仅用开发集选择一个学习率

在 2、3、4 三个固定深度分别比较 2e-6、5e-6、1e-5，组成九条短轨迹。每条从底座开始，依序使用前三个任务各自训练文件的前 512 例，各训练两遍，每任务 64 步。每项任务刚学完就对其全部 256 例开发集测一次贪心 pass@1 和真实前缀下的目标 token 平均 NLL。前三项覆盖短数字答案、二值串和矩阵生成。预检保留全部候选的损失、梯度范数与开发成绩。

任何深度发生非有限损失、梯度或参数的候选均不进入比较。技术错误需修复并重跑。对每个可用学习率计算三深度乘三任务的等权即时开发 pass@1，最高者用于所有正式轨迹。若正确题数相同则选九格平均 NLL 更低者，再同则选更小学习率。选择过程不看旧任务保持、深度间遗忘差或测试分数。锁定配方后从底座重新训练三组。

## 指标与解释边界

每个深度独立保留冻结参照与 10 个训练阶段。每阶段在同一批 4,000 道题上贪心生成，记录题目 ID、生成、终止原因、格式和正误。另以标准答案和真实前缀记录逐题目标 NLL，计入 EOS。每个种子完整三组共 132,000 条正式生成，三个种子共 396,000 条。记第 k 阶段、任务 i 的 pass@1 为 P(k,i)。

* 主要指标为与[论文](../../../../paper.md)一致的遗忘量 F = −BWT，即前九项 P(i,i) − P(10,i) 的等权均值，以百分点计。报告 F(3) − F(2)、F(4) − F(3) 和 F(4) − F(2)。仅当相邻两项差值都为正才称该次运行严格递增。保留负值和零分任务。
* 同时报即时、最终、净习得和前向迁移。相对遗忘定义为前九项得分下降总和除以其即时得分总和，以降低单任务分母接近零导致的波动。分母为零时留空。
* 对每个旧任务取三组在各自刚学完时共同答对的题目，测其在最后阶段答错的比例。报告逐任务覆盖数、非空任务宏平均和按题加权比例。该子集有选择性，独立列出。
* 另报前九项从即时到最终的答案 NLL 增量、格式有效率与遗忘轨迹。NLL 先在单任务内按有效 token 加权，再在任务间等权平均。多解任务的 NLL 对应给定参考答案。
* 参数数量、监督量与步数固定，计算量随深度增加。三组同时改变训练和推理深度，且 4 轮是原生配置。结论限定在该检查点、任务顺序和训练条件内。该比较不能单独识别权重共享相对独立层的因果效应。无论趋势如何，均报告三组结果。

## 预检结果与重复实验

在正式测试前锁定的[选择记录](../../../../experiments/ouro_crg_full_sft/preflight/selection.json)给出下列开发成绩。三档学习率的九条轨迹全部稳定，三组统一采用 **5e-6**。各题预测、NLL 和每步训练记录见 [pilot.tar.gz](../../../../experiments/ouro_crg_full_sft/preflight/pilot.tar.gz)。

| 学习率 | 正确数 / 2,304 | 即时 pass@1 | 九格平均 NLL |
|---|---:|---:|---:|
| 2e-6 | 773 | 33.55% | 0.84537 |
| 5e-6 | 814 | 35.33% | 0.83134 |
| 1e-5 | 730 | 31.68% | 0.84338 |

在读取正式测试成绩之前增加两次洗牌重复。种子 11 仍单独给出主结果。种子 22、33 各自完整重复三个深度，复用已锁定的学习率。三者使用同一数据、任务顺序、冻结权重、更新预算和推理流程，只改变训练的阶段种子。每个种子内三组批次完全配对，跨种子填充量可能略有差别。另列三次的原始差值、配对差均值和样本标准差，以及严格递增的次数。无论方向如何都报告所有种子，不按测试成绩筛选。重复同一批试题不能把统计样本量扩大为三倍。

原生贪心生成使用仓库的 Ouro 后端，逐步校验循环调用顺序，按 prompt 长度稳定排序，每批 50 条。所有深度使用相同的批次划分。不使用 vLLM 或自编静态解码图。预检阶段曾试过静态 KV 掩码，在 ab 开发题上与原生生成有差异，故予以排除。正式测试采用每题独立的 EOS 截止与原有生成上限。

## 直接复核已发布的结果

从仓库根目录运行以下命令。使用具有 fcntl 的 POSIX 系统和 Python 3.11 或更新版本的标准库，可以在没有显卡、权重和训练数据的机器上复核预检、主表和诊断表。各归档包含训练日志、原始预测、终止原因、逐题判分和参考答案 NLL。三条命令都可追加 `--root "$ROOT"` 读取相同的 CRG 数据。预检将重新判定 6,912 条开发集预测，主表将重判 396,000 条测试集预测，诊断将核对原始输入和参考答案。

```bash
python -m experiments.ouro_crg_full_sft.verify_pilot
python -m experiments.ouro_crg_full_sft.report verify
python -m experiments.ouro_crg_full_sft.matrix_analysis verify
```

可选用 `markdown-it-py==4.3.0` 把全部结果表和两张图导出为离线 HTML。按种子展开后可以查看每个深度的完整 pass@1 热图。旧版导出器按历史目录拼接链接，因此下面固定使用迁移前的提交。

```bash
python -m experiments.ouro_crg_full_sft.export_html /tmp/ouro-crg-depth.html --ref f9002b3a6602b8e9382a9521ceafff73d3c8b35f  # 使用迁移前的原始报告链接
```

| 种子 | 逐阶段成绩 | 逐任务统计 | 逐题生成与每步训练记录 |
| --- | --- | --- | --- |
| 11 | [matrix.csv](report/seed11/matrix.csv) | [tasks.csv](report/seed11/tasks.csv) | [records.zip](report/seed11/records.zip) |
| 22 | [matrix.csv](report/seed22/matrix.csv) | [tasks.csv](report/seed22/tasks.csv) | [records.zip](report/seed22/records.zip) |
| 33 | [matrix.csv](report/seed33/matrix.csv) | [tasks.csv](report/seed33/tasks.csv) | [records.zip](report/seed33/records.zip) |

## 复现

在带有 Git 的 Linux 训练机上从仓库根目录运行。调度器只允许本机的物理 GPU 4、5、6、7，四张均为 RTX 5090。实测环境使用 Python 3.11.18、PyTorch 2.14.0+cu130、Triton 3.8.0、Transformers 4.57.6、tokenizers 0.22.2、huggingface-hub 0.36.2、safetensors 0.7.0、NumPy 2.3.5、PyYAML 6.0.4、reasoning-gym 0.1.24 和 pytest 9.0.2。

主仓库安装说明使用 PyTorch 2.10.0，部分正式结果使用 vLLM。本实验使用这台机器的 PyTorch 和仓库 HF 后端。环境中虽安装了 vLLM 0.34.0，全程未调用它。对齐的是任务、底座、训练预算、提示、生成协议与判分，不能假定不同推理库之间的 BF16 贪心输出逐字一致。

将上文对应版本的 Ouro 快照放到独立目录，保留原模型代码、词表和 model.safetensors。底座权重和模型代码分别按 SHA-256 验证。以下命令将复现实验的输出放在仓库外。下列命令按顺序运行即可，正式训练与评估也可以各占不同的卡并行。

```bash
export STUDY=experiments.ouro_crg_full_sft
export ROOT=/path/to/crg-depth-run
export SCRATCH=/path/to/resume
export LOOPLORA_OURO_SNAPSHOT=/path/to/Ouro-1.4B
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=4,5,6,7
export HF_HUB_OFFLINE=1 USE_HUB_KERNELS=NO TORCH_DISABLE_NATIVE_JIT=1
export PYTORCH_ALLOC_CONF=expandable_segments:True TOKENIZERS_PARALLELISM=false
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=2
mkdir -p "$ROOT" "$SCRATCH"
python -m unittest -v "$STUDY.test_study"

# 从 reasoning-gym==0.1.24 的 wheel 仅导入所需的算法题生成器
python -m "$STUDY.inputs" "$ROOT" --prepare
cmp "$ROOT/preflight/inputs.json" experiments/ouro_crg_full_sft/preflight/inputs.json
python -m "$STUDY.dispatch" "$ROOT" check --gpus 4 5 6
python -m "$STUDY.dispatch" "$ROOT" pilot --gpus 4 5 6 7
python -m "$STUDY.train" "$ROOT" select
for d in 4 3 2
do
    CUDA_VISIBLE_DEVICES=7 python -m "$STUDY.verify_gradients" "$ROOT" "$d" --scratch "$SCRATCH"
    CUDA_VISIBLE_DEVICES=7 python -m "$STUDY.parity" "$ROOT" "$d"
done

for seed in 11 22 33
do
    python -m "$STUDY.dispatch" "$ROOT" formal --seed "$seed" --resume-dir "$SCRATCH" --gpus 4 5 6
    for gpu in 4 5 6 7
    do
        CUDA_VISIBLE_DEVICES=$gpu HF_MODULES_CACHE="$ROOT/cache/modules-$gpu" \
          TRITON_CACHE_DIR="$ROOT/cache/triton-$gpu" \
          python -m "$STUDY.evaluate" "$ROOT" --seed "$seed" &
    done
    wait
done
```

[inputs.py](../../../../experiments/ouro_crg_full_sft/inputs.py) 调用仓库原有的 prepare_dataset 和 verify_dataset，只导入十个任务用到的生成器。若已经完整安装 reasoning-gym 及其全部依赖，也可由 `python -m looplora.crg_data prepare --output-dir "$ROOT/crg"` 生成后去掉上面的 `--prepare`。本机与主实验的 Python 补丁版本不同，归档清单中的 40 份文件 SHA-256 及 ID 顺序完全相同。独立审核直接用 tokenizer.json 和原始样本重建每阶段的批次顺序、每步 token 数和测试答案长度，结果见 [inputs.json](../../../../experiments/ouro_crg_full_sft/preflight/inputs.json)。每阶段测试 71,306 个目标 token，包括 EOS。提示含 BOS 最长 350 个 token，最长提示加对应生成上限为 446，不触发上下文截断。

每个深度保留 10 份完整 BF16 权重和一份滚动的 FP32 主权重，每个种子约需 80.2 GiB 检查点空间和 16.1 GiB 恢复空间，外加临时写入余量。训练中断后运行同一命令，从上一完整阶段重新开始本阶段。恢复前检查配置、实现、逐阶段父权重哈希及主权重文件。重新评测可并发执行相同命令，进程按阶段互斥，每个任务独立落盘。队列暂时清空仅表示当时没有可以领取的工作。若与训练并行，请在训练全部完成后再运行评测命令并执行完整性审核。

## 计算结果与审核

每个种子在十个任务训练全部提交后执行权重审核。训练过程只在阶段边界存盘。检查点审核在 CPU 上逐个核对底座和每个深度十份权重的形状、哈希、门参数以及最终 FP32 主权重与 BF16 副本的对应关系。部分归一化参数的小更新在 BF16 中可能与底座相同，完整梯度在训练时逐步检查。所有正式推理结束后再打包。

```bash
for seed in 11 22 33
do
    CUDA_VISIBLE_DEVICES='' python -m "$STUDY.checkpoints" "$ROOT" --resume-dir "$SCRATCH" --seed "$seed"
    python -m "$STUDY.report" publish --root "$ROOT" --out "$ROOT/report" --seed "$seed"
done
python -m "$STUDY.report" combine --root "$ROOT" --out "$ROOT/report"
python -m "$STUDY.report" verify --root "$ROOT" --out "$ROOT/report"
# 绘图另用 Matplotlib 3.11.2
python -m "$STUDY.figures" --out "$ROOT/report"
```

每个种子包含 33 个阶段、330 个评测单元和 132,000 条逐题预测。每份 `records.zip` 收录选择锁、训练配置、每步记录、推理环境、评分、逐题生成、终止原因与参考 NLL。原始权重和语料不提交至 Git。每题生成长度计入第一次 EOS，因长度到上限而停止的情况单独计数。各阶段在同一清单上逐行确认题目 ID、答案 token 数、预测哈希和格式。主要指标同时用仓库的 summarize_depth 与独立的正确数差计算。

上述命令生成主表和两张图。继续运行[矩阵诊断的复现命令](matrix.md#复现方法)，在归档中间权重前完成首行探针。主表审核可指定 `--seed 11` 单独检查主结果。离线复核分为预检、主表与诊断三条命令，见[直接复核已发布的结果](#直接复核已发布的结果)。离线复核使用已存的逐题 NLL 和探针概率，重做模型前向仍需相应检查点和 GPU。

## 本机中间权重的无损归档

完成全部评估、权重审核和首行探针后，可选用 [storage.py](../../../../experiments/ouro_crg_full_sft/storage.py) 节约本机空间。需要 NumPy 和 zstd 命令。发布的 Git 归档不含权重。每个中间阶段单独相对固定底座存放，恢复时无需其他训练阶段。默认操作第 1 至 9 项，可按深度和阶段单独选择。

```bash
# 在运行目录保存差分并核对还原值，默认保留原件
CUDA_VISIBLE_DEVICES='' python -m "$STUDY.storage" "$ROOT" pack --seed 11
# 对单个阶段作独立检查或还原到原始路径
CUDA_VISIBLE_DEVICES='' python -m "$STUDY.storage" "$ROOT" verify --seed 11 --depths 4 --stages 8
CUDA_VISIBLE_DEVICES='' python -m "$STUDY.storage" "$ROOT" restore --seed 11 --depths 4 --stages 8
```

恢复需要保留固定底座的完整快照、原始目录结构和对应的 `seed*/d*/train-XX.json`。这些训练记录也收录在每个种子的 records.zip 中。

每份 `checkpoint-archive/seed*/d*/stage-*.xor.zst` 经 zstd 解压后的开头是原始 safetensors 文件头。后续数据依次取最多 16 MiB，将该段相对底座相同数据偏移处的逐字节异或值分为偶数字节和奇数字节，再依次存放。恢复时逆置换并异或，核对完整 safetensors 文件 SHA-256。此操作不做量化。恢复命令不会覆盖校验不符的已有文件。若仅保留了中间阶段的压缩副本，在重新运行权重审核、推理或探针前先恢复所需阶段。最终阶段使用原始 BF16 文件。
