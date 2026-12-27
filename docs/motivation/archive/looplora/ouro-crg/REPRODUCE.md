# 复现两条数据量曲线

[动机实验](../../../README.md) › [历史实验](../../README.md)

实验目录位于 `experiments/ouro_peft_scaling`。所有命令都在仓库根目录执行，已有主实验、旧批次表和历史报告保持原样。数值复核和重新训练可以分别进行。

## 运行环境和输入

- 训练和推理采用同一 [Ouro-1.4B Base 快照](https://huggingface.co/ByteDance/Ouro-1.4B/tree/574fa66cb8bf5abdc979642d01cf2b79b16bfab1)。启动时检查权重及配置、模型源码与分词器摘要，禁用在线替换。使用 NVIDIA GeForce RTX 5090。每个进程通过 UUID 只看到分配给自己的单张卡。
- 数据为 [CRG Algorithmic 固定切分](../../../../../experiments/crg-algorithmic-seed11/data-manifest.json) 的 train 与 dev，按清单核对每个 JSONL 的 SHA-256。训练取 train 中的任务内行号。标定只使用已进入监督训练的行，测评完全使用 dev。
- 本机 Python 3.11.18、torch 2.14.0+cu130、transformers 4.57.6、tokenizers 0.22.2、safetensors 0.7.0、huggingface-hub 0.36.2、triton 3.8.0。原生生成无需 vLLM。若需从头生成 CRG，使用 reasoning-gym 0.1.24 以及仓库的数据生成代码。
- `E1_INPUT_ROOT` 为 `crg/` 上一级，最小输入为各任务的 train.jsonl、dev.jsonl。若没有已有输入，可不指定，复现入口会在新工作目录生成并验证数据。不会在测试集上生成或选模型。

## 重新运行实验

```bash
export LOOPLORA_OURO_SNAPSHOT=/path/to/Ouro-1.4B
export E1_INPUT_ROOT=/path/to/inputs
work=/path/to/scaling-run
mod=experiments.ouro_peft_scaling
python -B -m "$mod.replicate" "$work"
python -B -m "$mod.figure" "$work/report"
```

最后一条命令使用带 Matplotlib 的 Python。本次制图使用 3.11.2。上面的流程支持按阶段执行，在 replicate 命令末尾选择 `--phase check`、`--phase train`、`--phase evaluate`、`--phase replay` 或 `--phase audit`。

1. **check** 校验精确预算、混合组每批十任务和各任务出现顺序，使用独立分词入口记录 prompt（含 BOS）与 target（含 EOS）长度，运行 CPU 协议与训练测试。
2. **train** 从头复现时，混合组训练一次，串行组独立训练十次。固定 seed 101，启用 PyTorch 确定性算法及 `CUBLAS_WORKSPACE_CONFIG=:4096:8`。物理 GPU 4 跑 Mixed，5 跑串行 512k，6 跑串行 256k、16k、2k，7 跑串行 128k、64k、32k、8k、4k、1k。每个作业只占用一张卡，每张卡按队列顺序执行。附加预算的正式运行使用下文的续训路径。
3. **evaluate** 从头加载底座，以仓库 AdapterBank 恢复推理因子并合并，使用 d=4 原生贪心生成。按提示长度排序，每批最多 50 题，各任务生成上限见 [CAPS](../../../../../experiments/ouro_e1_order/protocol.py)。每项保存完整的 256 条开发集回答、结束原因、生成 token 数与分数。
4. **replay** 对 20 个模型分别重新加载底座，把各分支的 B 横向连接、A 纵向连接，在 FP32 计算更新，加到底座后转回 BF16。绕开 AdapterBank 合并缓存，经 [generate_batched](../../../../../looplora/run.py) 重新生成所有回答。
5. **audit** 检查每份实际因子、恢复文件、优化器状态与 Fisher 摘要，逐条重判 51,200 份原始输出，并逐字比较另一次生成。复核训练日志和快照，导出五张表、原始记录与离线交互页面。重新训练的低位浮点值仍可能受软硬件环境影响。

## 从 128k 延长到 512k

最初的 1k 至 128k 数据和代码保存在 [c1d677f](https://github.com/ivowang/LoopLoRA/tree/c1d677f4077811136d76cfd0db677bed8fe6c46f/experiments/ouro_peft_scaling)。论文和文档首次收录这八档的版本为 [307fbf6](https://github.com/ivowang/LoopLoRA/tree/307fbf6)。旧报告可在对应提交上单独重建。新预算沿用原采样器的种子，继续各任务的无放回洗牌，依次使用第 9 至 32 遍。表中步数为自底座起计的累计更新数。

| 总暴露量 | 每项暴露 | 等效遍数 | 总步数 | 串行每项步数 | 每组监督 token |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 256k | 25,600 | 16 | 16,000 | 1,600 | 4,616,784 |
| 512k | 51,200 | 32 | 32,000 | 3,200 | 9,233,568 |

从旧运行继续时，需保留原始运行的完整模型目录，包括推理因子、优化器、随机状态和 Fisher 历史。只需要从底座复现时，直接用上一节的新目录命令。下列命令演示有原始模型目录时如何建立单独副本，使用仓库中归档的原始日志和记录。默认已按上文设置模型和输入路径。

```bash
set -e
work=$(mktemp -d /path/to/storage/crg512-XXXXXXXX)
models128=/path/to/original-128k/models
mod=experiments.ouro_peft_scaling
for name in records events; do
    git show "c1d677f4077811136d76cfd0db677bed8fe6c46f:experiments/ouro_peft_scaling/report/$name.zip" >"$work/$name.zip"
done
python -B -S -m zipfile -e "$work/records.zip" "$work/run"
python -B -S -m zipfile -e "$work/events.zip" "$work/logs"
mv "$work/run/weights.json" "$work/weights-128k.json"
mkdir -p "$work/models"
cp -a --reflink=auto "$models128/." "$work/models/"
test ! "$models128" -ef "$work/models"
python -B -m "$mod.replicate" "$work"
```

入口识别原始八档的清单，逐字节核对 749 份训练、分词与生成记录和 28 份日志。物理权重检查在完整运行结束后重新生成 `weights.json`。续训与新训分四张卡进行。

- GPU 4 从混合组第 8,000 步恢复 LoRA、96 个参数张量各自的 AdamW 步数与一阶、二阶矩，以及 CPU、CUDA 随机状态，在第 16,000 和 32,000 步取点。续训清单和日志分别为 `train/mixed/continuation.json` 与 `logs/continued.log`，保留原清单与日志。
- GPU 5 和 6 分别从相同底座独立开始 512k 和 256k 的串行运行。每次均按原任务顺序训练十项，标定样本仍为该任务已见序列的前 128 条。
- GPU 7 在内存中独立重演混合组第 7,501 至 8,000 步，逐步核对交叉熵、惩罚和梯度范数，终点另比对因子、优化器两阶矩和随机状态。只写入 `run/continuity.json`，不把这 500 步写回模型或计入横轴。

重新生成已有的样本量曲线时，用归档内的答案重判。新增的四个模型分别运行主评测和独立重放。使用新目录从底座完整复现时，二十个模型均重新评测。

### 跨越第 8,000 步的独立检查

为确认切换进程对后续更新的影响，本次又从第 7,500 步的状态出发，连续执行到第 8,500 步。这个进程在第 8,000 步只比较数值，保持自己的模型、优化器和随机状态继续运行。1,000 条逐步记录全部吻合，第 8,000 和 8,500 步的 LoRA 因子、96 个参数张量各自的 AdamW 步数与两阶矩、CPU 和 GPU 随机状态也都一致。[独立检查脚本](../../../../../experiments/ouro_peft_scaling/verification/check-boundary.py) 与[执行记录](../../../../../experiments/ouro_peft_scaling/verification/boundary.jsonl)保留了本次检查的源码和摘要。两次独立复核分别执行 500 和 1,000 步，均不更新正式模型。

复核这一区间需要前述续训目录内的原始记录、日志和第 7,500、8,000、8,500 步的完整状态。复核脚本只读这些文件。以下命令在仓库根目录执行，使用一张空闲卡。

```bash
export E1_INPUT_ROOT="${E1_INPUT_ROOT:-$work/inputs}"
export SCALE_RUN="$work/run" SCALE_STORE="$work/models"
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export CUDA_VISIBLE_DEVICES=$(nvidia-smi --id=7 --query-gpu=uuid --format=csv,noheader)
PYTHONPATH="$PWD:${PYTHONPATH:-}" python -B experiments/ouro_peft_scaling/verification/check-boundary.py
```

### 检查与恢复

```bash
export E1_INPUT_ROOT="${E1_INPUT_ROOT:-$work/inputs}"
export SCALE_RUN="$work/run" SCALE_STORE="$work/models"
export CUBLAS_WORKSPACE_CONFIG=:4096:8
CUDA_VISIBLE_DEVICES='' python -B -S -m "$mod.audit" --partial
CUDA_VISIBLE_DEVICES='' python -B -m "$mod.weights" --partial
```

部分检查只统计已经原子保存的完整区间。正式发布必须通过不带 `--partial` 的检查。重启训练阶段时，程序会核对计划、源码及恢复点摘要，跳过已结束的训练，从最新完整状态继续未结束的训练。未保存区间的计算从相同状态重做。日志保留重启事件，只有恢复点可达的更新进入最终统计。

- `train/<arm>/<step>.json` 记录从上次快照开始的逐步批次摘要、样本数、监督及补齐 token 数、交叉熵、正则项、梯度范数、父权重及各分支摘要。
- `models/factors` 仅含推理所需的 FP32 分支。Mixed 的 `models/resume` 还保存同一优化器的两阶矩和随机状态。串行每次在任务完成并标定后保存，包含全部历史分支与 Fisher 摘要。下一个任务重新初始化优化器。
- `dev/<arm>/<step>` 与 `replay/<arm>/<step>` 各有 10 份任务凭据和压缩原文。没有在串行任务中途评测全局预算。Mixed 的部分中途快照仅用于恢复。
- 训练和推理均可单独用一张卡运行。例如先设置 `CUDA_VISIBLE_DEVICES` 为指定卡的 UUID，再运行 `python -B -m "$mod.train" cl008`。评测单点可使用 `python -B -m "$mod.evaluate" --arm cl008 --budget 8000`。复跑时加 `--replay`。若要纳入归档，手动命令必须保留标准输出和错误日志，见下例。多工作进程按任务加锁，`--available` 跳过未就绪模型。只有完整核验才能判定两套生成均覆盖全表。

## 从已发布的原始回答重建

指定与上述相同的 `E1_INPUT_ROOT`，使用 Linux 或 WSL 的 Python 3.11 及以上。下列首条命令只依赖标准库和同仓库代码，不加载权重。它在临时目录中解开 records.zip、events.zip，重建表格和汇总文件并与发布版本逐字节比对。

```bash
mod=experiments.ouro_peft_scaling
report=experiments/ouro_peft_scaling/report
python -B -S -m "$mod.release" verify --dest "$report"
python -B -S -m "$mod.viewer" "$report" /tmp/CRG-scaling.html
python -B -m "$mod.figure" "$report" --dest /tmp/CRG-scaling-plots
```

图中每个点来自 series.csv 对应的任务列。scores.csv 给出原始计数，comparison.csv 保留同题对错的配对结果。budgets.csv 区分监督与标定，ce_weights.csv 给出每批任务监督 token 占比的算术平均。最后两条命令分别生成一个可离线使用的交互页面及两栏和单栏版本的 PDF、SVG、PNG。

可选浏览器检查使用 Playwright 和 Chromium。它验证 200 个点的实际坐标、110 种任务及预算选择下的两张表、键盘与 CSV 下载，并检查七个视口宽度。

```bash
python -B -m "$mod.browser" /tmp/CRG-scaling.html --browser /path/to/chromium --proofs /tmp/scaling-views
```

### 保留单卡运行记录

以下示例仅用于全新工作目录中的独立 8k 串行训练。先执行上面的环境变量设置，使用指定卡的 UUID。训练按运行名追加写入同一个文件，生成和重放每次使用新日志名。复现入口会自动记录这些日志。

从 128k 续训时请保留原来的 28 份日志。混合组的新日志追加至 `continued.log`，新增的串行日志分别写至 `cl256.log` 和 `cl512.log`。对 `mixed.log`、`cl008.log` 等任何原始日志的改动都会导致旧记录校验失败。

```bash
mkdir -p "$work/logs"
export CUDA_VISIBLE_DEVICES=$(nvidia-smi --id=6 --query-gpu=uuid --format=csv,noheader)
python -B -m "$mod.train" cl008 >>"$work/logs/cl008.log" 2>&1
python -B -m "$mod.evaluate" --arm cl008 --budget 8000 >"$(mktemp "$work/logs/dev-XXXXXX.log")" 2>&1
python -B -m "$mod.evaluate" --arm cl008 --budget 8000 --replay >"$(mktemp "$work/logs/replay-XXXXXX.log")" 2>&1
```

## Fisher 数值恢复

校准时要对堆叠的梯度矩阵 R 计算秩 24 的主方向。主仓实现先在 GPU 上求 R Rᵀ 的特征向量，再计算 UᵀR。对 R = UΣVᵀ，同一截断结果可直接写为 ΣᵣVᵣᵀ。主方向符号不影响 Fisher 二次型。

复现入口给串行训练使用 [stable.py](../../../../../experiments/ouro_peft_scaling/stable.py)。它优先调用原分解器。只有 GPU 的批量特征分解报告了具体的不收敛矩阵，且输入有限时，才对该矩阵在 CPU 上直接做 FP64 薄 SVD，保留相同的秩，再转回 FP32。它在原批位置放入一个可分解的占位矩阵，保持其他投影的批形状与 GPU 求解路径，最后完全替换占位结果。没有增加对角正则项、跳过任务或更改监督数据。作用域仅限本进程的标定调用，共享源码保持原样。单独启动需要这条保护路径时，把命令中的 `"$mod.train"` 改为 `"$mod.stable"`。

每次恢复都会将数值矩阵与输出保存在 `$SCALE_STORE/numerics`，训练凭据额外记录代码、输入与文件摘要、秩、最优保留迹及实际保留迹。物理检查使用独立的 FP64 Gram 特征值，比较截断矩阵 Y 的相对误差。对 X = R 和秩 r，最优的 ‖XᵀX − YᵀY‖²_F 等于 X Xᵀ 尾部特征值的平方和。检查用小矩阵计算等价表达式，避免构造完整的 2,048 × 2,048 矩阵。

日志和凭据分开写入。手动运行期间若在凭据已写入、对应日志尚未写入的短间隔内强制中断，后续重启会保留有效凭据，但缺失日志仍会阻止正式归档。应保留原始日志以供核查，避免拼接不同训练。

另一种边界情形是日志已有 `svd_recovery` 事件，但进程在本任务快照写入前中断。重试可能覆盖同名数值文件，归档程序会拒绝无法绑定至快照的事件。这时请先另存数值文件和原始日志，并在新工作目录重训核对。此次实际运行没有发生这两类中断。

## 可编辑图和独立归档

`figure` 同时生成 `paper.pdf`（7.05 英寸宽的双栏图）及 SVG、PNG 版本。`workbook` 可另生成带两张原生 Excel 折线图的工作簿。图表的横轴类别为按倍增顺序排列的十个样本量，等间距对应 log₂ 刻度。两张图只引用任务行，平均分单列在表中。可编辑下方蓝色的答对题数更新图表及百分点差。工作簿需要 XlsxWriter，本次使用 3.3.6。

```bash
python -B -m "$mod.workbook" "$report" /tmp/CRG-scaling.xlsx
```

从本目录的正式发布版打包时，设置 `E1_INPUT_ROOT`、`SCALE_RUN` 和 `SCALE_STORE` 为对应的原始路径。归档中的推理适配器必须与发布的训练凭据逐项一致。结果包自带开发集、训练集和代码，可用标准库运行 `python -B -S verify.py`。另用 `python -B verify.py --tensors` 检查数值恢复证据时需要 PyTorch。

```bash
python -B -m "$mod.bundle" --evidence /tmp/CRG-scaling-evidence.zip \
    --adapters /tmp/CRG-scaling-adapters.zip
```
