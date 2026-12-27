# 六组 PEFT 的复现与复核

[动机实验](../../../README.md) › [历史实验](../../README.md)

使用仓库根目录，所有输出保存在独立目录。无需修改主实验或 E1 的任何文件。所有任务都来自同一套固定的 CRG Algorithmic 数据，开发题在各组间逐条配对。

## 环境

本次采用 Python 3.11.18、PyTorch 2.14.0+cu130、Transformers 4.57.6、tokenizers 0.22.2、safetensors 0.7.0、huggingface-hub 0.36.2、Triton 3.8.0。训练和推理使用 NVIDIA GeForce RTX 5090。原生贪心推理无需 vLLM。模型是 [ByteDance/Ouro-1.4B 的固定快照](https://huggingface.co/ByteDance/Ouro-1.4B/tree/574fa66cb8bf5abdc979642d01cf2b79b16bfab1)，以仓库的模型、分词器、配置和权重摘要为准。

设置 `E1_INPUT_ROOT` 指向已有的 `crg/` 上级目录。需要每项任务的 `train.jsonl`、`dev.jsonl` 和 `calibration.jsonl`，SHA-256 与[固定数据清单](../../../../../experiments/crg-algorithmic-seed11/data-manifest.json)一致。如不指定，复现程序在工作目录下调用原生成器，使用 reasoning-gym 0.1.24 生成全部切分。本实验没有在测试集上生成、打分或选模型。

## 运行

```bash
export LOOPLORA_OURO_SNAPSHOT=/path/to/Ouro-1.4B
export E1_INPUT_ROOT=/path/to/inputs
work=/path/to/new-peft-run
mod=experiments.ouro_peft_order
python -B -m "$mod.replicate" "$work"
```

`replicate` 用 nvidia-smi 解析物理 GPU 4、5、6、7 的 UUID，每个进程只看到分配的卡。可以用 `--phase check`、`--phase train`、`--phase evaluate`、`--phase replay` 和 `--phase audit` 单独重做各阶段。复现入口默认分波次运行以控制显存。原始运行在显存允许时让不同轨迹在同一卡上并行，并让只读评测与训练重叠。评测读不可变的权重和任务清单。是否并行不会增减训练批数或改变预定观测点。相同种子与批次不保证跨运行浮点逐位一致。

| GPU | 训练 | 原始运行的评测安排 |
| --- | --- | --- |
| 4 | s3、s1 | s1 完成后可评测全部任务 |
| 5 | o3 | 训练期间暂留显存需求最大的 string_manipulation 给其他卡 |
| 6 | m3 | 同 GPU 5 |
| 7 | o1、m1 | m1 完成后可评测全部任务 |

`protocol.py` 读取并核对 E1 的固定批次表。`experiments.ouro_e1_order.reconstruct` 用分词器、原始样本和种子独立重建。三遍组第一、二、三遍连续使用同一任务内随机数流。单遍组按局部批号筛选。混合只改变整批之间的先后。每个任务的一遍都包含 100 批，按样本行号逐一验证 1,600 条完整覆盖。

## 路径与恢复

```bash
export PEFT_RUN="$work/run"
export PEFT_STORE="$work/models"
export CUDA_VISIBLE_DEVICES=''
python -B -m "$mod.protocol"
python -B -m unittest "$mod.test_engine" "$mod.test_records"
python -B -m "$mod.weights" --partial
python -B -m "$mod.audit" --partial
```

- 每个训练进程只负责一组。独立启动时，将 `CUDA_VISIBLE_DEVICES` 设为分配的单卡 UUID，用 `python -B -m "$mod.train" s1` 等运行。路径 `$PEFT_RUN/train/<组别>/` 含配置、快照凭据及逐步训练诊断。原始权重在 `$PEFT_STORE/factors/<组别>/<四位步号>.pt`。每个投影包含按任务排列的 FP32 因子列表。普通 LoRA 仅一对，LoopLoRA 有累计的多对。
- 每完成总量的 10% 在 `$PEFT_STORE/resume` 记录一次恢复点。普通 LoRA 保存完整优化器，LoopLoRA 保存已经标定和提交的历史。若有中断，重启同一训练命令可从最近完整记录继续。已发布的局部时点在重放时需要摘要及逐步指标完全一致。若因数值差异而被拒绝，保留原目录，在干净目录重做受影响的训练及其评测，避免拼接来源不同的轨迹。
- 单卡 `python -B -m "$mod.evaluate"` 加载底座，按任务锁领取评测工作，使用 `AdapterBank.set_folded(True)` 合并每个投影的全部增量，切换时丢弃合并矩阵并恢复底座。每次生成最多 50 题，按任务字典限制长度。输出和任务凭据在 `$PEFT_RUN/dev`。多卡时每个进程使用不同 UUID，任务文件加锁并原子发布。`--shared` 给同卡训练留出显存，跳过最大的任务。至少有一个不指定该标志的评测进程才能覆盖全部任务。`--available` 只处理已经就绪且未被其他进程领取的工作。
- 单卡 `python -B -m "$mod.replay" s1` 重新加载底座和终点因子，直接将各分支的 B 横接、A 纵接，计算 FP32 矩阵乘积，加回底座后舍入到 BF16。用仓库的 `generate_batched` 再跑十个任务。该入口绕过适配器恢复与合并缓存，终点逐题文本以摘要比对。
- `python -B -m "$mod.weights"` 用 CPU 核对实际权重、所有恢复点、优化器状态和 Fisher 历史摘要，写入 `$PEFT_RUN/weights.json`。然后 `python -B -m "$mod.audit"` 核对全部批次、任务时点和原始回答。正式验收使用完整模式。

开发集评测给出单次贪心 pass@1，分母包括格式无效及触及长度上限的输出。没有把每道题当成训练的独立重复。训练、标定、推理、重放的计数分别保留。

## 从归档重建与重新打包

已发表结果可以不加载模型复算。Linux 或 WSL 下使用 Python 3.11 及以上版本，指定 `E1_INPUT_ROOT` 后执行以下命令。CPU 核验会解压本目录的原始记录、逐条重判，校对七份 CSV、报告正文及核验摘要。下载的证据包自带这三种数据切分，可直接在其解压目录执行 `python -B -S verify.py`。

```bash
mod=experiments.ouro_peft_order
export E1_INPUT_ROOT=/path/to/inputs
python -B -S -m "$mod.release" verify --html /tmp/LoopLoRA-PEFT-results.html
```

另一次训练的报告可写入新目录。先运行完整的 `weights`、`evaluate` 与 `replay`，保留 `$work/logs` 下的所有正式日志。下面的静态图需要 Matplotlib，PDF 需要 Playwright、Chromium 和中文字体。本次用 Matplotlib 3.11.2 及文泉驿微米黑字体。浏览器验收离线遍历 430 种非空视图和全部题目，检查窄屏、打印布局、时点跳转和筛题。

```bash
dest="$work/report"
html="$work/LoopLoRA-PEFT-results.html"
export PEFT_RUN="$work/run"
export PEFT_STORE="$work/models"
python -B -m "$mod.release" build --dest "$dest" --logs "$work/logs" --html "$html"
python -B -m "$mod.release" verify --dest "$dest"
python -B -m "$mod.figure" "$dest"
python -B -m "$mod.browser" "$html" --pdf "$dest/results.pdf" --browser /path/to/chromium
```

`bundle.py` 只为仓库内已经发布的 `report/` 生成便携包。发布前需要将所有已验证的表格、图、PDF 和归档放入本目录的 `report/`，并确认环境变量指向对应的推理因子。打包时会比对每个终点的原始训练凭据，防止混入不同运行的适配器。示例命令如下。

```bash
python -B -m "$mod.bundle" --html "$html" --evidence "$work/LoopLoRA-PEFT-results.zip" \
    --adapters "$work/LoopLoRA-PEFT-adapters.zip"
```

## 梯度重复性检查

在 m1 第 300 步已保存的同一份因子上，对计划中的第 1、5、301、303 批各重复四次反传，每次重置 CPU 与 CUDA 的随机状态。第 5 批对应实际训练日志首次出现梯度范数差异的输入，第 301 批是这份权重的下一批。仅用训练样本，不创建优化器，不更新底座或因子。首尾核对参数版本和文件摘要。

原始计算环境和确定性设置各在物理 GPU 4 与 7 执行一次。以下命令供已具备 m1 第 300 步权重的独立复核使用。两种设置共四份 JSON，放在 `$PEFT_RUN/diagnostics` 后会随报告一起核验与归档。如果没有这项可选检查，六组训练与开发集评测仍可单独复现。

```bash
mkdir -p "$PEFT_RUN/diagnostics"
for gpu in 4 7
do
  uuid=$(nvidia-smi --id="$gpu" --query-gpu=uuid --format=csv,noheader)
  CUDA_VISIBLE_DEVICES="$uuid" python -B -m "$mod.numerics" \
    "$PEFT_RUN/diagnostics/diagnostic-$gpu.json"
  CUDA_VISIBLE_DEVICES="$uuid" CUBLAS_WORKSPACE_CONFIG=:4096:8 python -B -m "$mod.numerics" \
    "$PEFT_RUN/diagnostics/diagnostic-$gpu-strict.json" --deterministic
done
```

正式训练保持仓库默认的计算选项。仅在上面第二种核查模式中启用 PyTorch 确定性算法及指定的 cuBLAS 工作区。用较晚权重复测早期输入可以观察到重复反传的差异，无法还原第 5 步的完整训练状态，亦未测量确定性训练的终点分数。
