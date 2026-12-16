# 复现两条数据量曲线

实验目录位于 `experiments/ouro_peft_scaling`。所有命令都在仓库根目录执行，已有主实验、旧批次表和历史报告保持原样。数值复核和重新训练可以分别进行。

## 运行环境和输入

- 训练和推理采用同一 [Ouro-1.4B Base 快照](https://huggingface.co/ByteDance/Ouro-1.4B/tree/574fa66cb8bf5abdc979642d01cf2b79b16bfab1)。启动时检查权重及配置、模型源码与分词器摘要，禁用在线替换。使用 NVIDIA GeForce RTX 5090。每个进程通过 UUID 只看到分配给自己的单张卡。
- 数据为 [CRG Algorithmic 固定切分](../crg-algorithmic-seed11/data-manifest.json) 的 train 与 dev，按清单核对每个 JSONL 的 SHA-256。训练取 train 中的任务内行号。标定只使用已进入监督训练的行，测评完全使用 dev。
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
2. **train** 从同一底座执行九次独立训练，固定 seed 101，启用 PyTorch 确定性算法及 `CUBLAS_WORKSPACE_CONFIG=:4096:8`。只用物理 GPU 4、5、6、7。4 跑 Mixed，5 跑串行 128k，6 跑串行 64k、2k、8k，7 跑串行 1k、32k、4k、16k。复现命令在每张卡上依次训练。实跑根据显存余量允许独立任务并发，训练与只读评测也可以重叠。
3. **evaluate** 从头加载底座，以仓库 AdapterBank 恢复推理因子并合并，使用 d=4 原生贪心生成。按提示长度排序，每批最多 50 题，各任务生成上限见 [CAPS](../ouro_e1_order/protocol.py)。每项保存完整的 256 条开发集回答、结束原因、生成 token 数与分数。
4. **replay** 对 16 个模型各重新加载一次底座，把各分支的 B 横向连接、A 纵向连接，在 FP32 计算更新，加到底座后转回 BF16。绕开 AdapterBank 合并缓存，经 [generate_batched](../../looplora/run.py) 重新生成所有回答。
5. **audit** 检查每份实际因子、恢复文件、优化器状态与 Fisher 摘要，逐条重判 40,960 份原始输出，并逐字比较另一次生成。复核训练日志和快照，导出五张表、原始记录与离线交互页面。重新训练的低位浮点值仍可能受软硬件环境影响。

### 检查与恢复

```bash
export SCALE_RUN="$work/run" SCALE_STORE="$work/models"
export CUBLAS_WORKSPACE_CONFIG=:4096:8
CUDA_VISIBLE_DEVICES='' python -B -S -m "$mod.audit" --partial
CUDA_VISIBLE_DEVICES='' python -B -m "$mod.weights" --partial
```

部分检查只统计已经原子保存的完整区间。正式发布必须通过不带 `--partial` 的检查。重启训练阶段时，程序会核对计划、源码及恢复点摘要，跳过已结束的训练，从最新完整状态继续未结束的训练。未保存区间的计算从相同状态重做。日志保留重启事件，只有恢复点可达的更新进入最终统计。

- `train/<arm>/<step>.json` 记录从上次快照开始的逐步批次摘要、样本数、监督及补齐 token 数、交叉熵、正则项、梯度范数、父权重及各分支摘要。
- `models/factors` 仅含推理所需的 FP32 分支。Mixed 的 `models/resume` 还保存同一优化器的两阶矩和随机状态。串行每次在任务完成并标定后保存，包含全部历史分支与 Fisher 摘要。下一个任务重新初始化优化器。
- `dev/<arm>/<step>` 与 `replay/<arm>/<step>` 各有 10 份任务凭据和压缩原文。没有在串行任务中途评测全局预算。Mixed 的部分中途快照仅用于恢复。
- 训练和推理均可单独用一张卡运行。例如先设置 `CUDA_VISIBLE_DEVICES` 为指定卡的 UUID，再运行 `python -B -m "$mod.train" cl008`。评测单点可使用 `python -B -m "$mod.evaluate" --arm cl008 --budget 8000`。复跑时加 `--replay`。多工作进程按任务加锁，`--available` 跳过未就绪模型。只有完整核验才能判定两套生成均覆盖全表。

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

可选浏览器检查使用 Playwright 和 Chromium。它验证 160 个点的实际坐标、88 种任务及预算选择下的两张表、键盘与 CSV 下载，并检查七个视口宽度。

```bash
python -B -m "$mod.browser" /tmp/CRG-scaling.html --browser /path/to/chromium --proofs /tmp/scaling-views
```
