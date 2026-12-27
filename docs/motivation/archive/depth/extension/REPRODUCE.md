# 四深度实验复现

[动机实验](../../../README.md) › [历史实验](../../README.md)

在仓库根目录运行。所有新增程序位于 `experiments/ouro_crg_full_sft`。原 CRG 三深度的设置与证据见[最初的实验说明](../README.md)，追加的校验与运行入口见[四深度方案](README.md)。

## 不加载模型，核对已发布的结果

使用 POSIX 系统和 Python 3.11 以上版本。下列命令只依赖标准库。`-S` 会禁用额外安装的 Python 包。完整单元测试另需训练环境和 zstd，缺少依赖时相应的测试会被跳过。

```bash
study=experiments.ouro_crg_full_sft
python -S -B -m unittest "$study.test_study" "$study.extension.test_extension"
python -S -B -m "$study.extension.results" verify
```

可在最后一条命令末尾加 `--suite crg` 或 `--suite trace`。完整复核要求所选基准的 12 条轨迹均已归档。程序解压每个条件的逐步日志与逐题结果，在临时目录重建 Markdown、CSV 和 JSON 并逐文件比对 SHA-256。它还会核对已发布的开发集选择、数据清单、训练预算、检查点哈希链、阶段与深度、题目顺序、终止原因和答案 NLL 汇总。完整性检查不需要读取模型文件。前向计算或重新验证权重内容需要原始模型与检查点。

离线 CRG 采用记录中的逐题正误和格式判断。TRACE 的五项准确率可通过标签哈希复算，另外三项文本指标采用存储分数。精确重判全部任务需要下节的数据和依赖。

## 重建图表和交互报告

核对数字后可在仓库根目录运行以下命令。图使用 Matplotlib 3.11.2，交互报告还需 markdown-it-py 4.3.0。复核数字无需安装这两个包。默认一起导出 CRG 和 TRACE。交互页会嵌入图、完整统计表、每个阶段的任务得分和 NLL，不需要联网加载任何样式或数据。页内链接使用迁移前的提交，以匹配旧版导出器内置的目录。

```bash
study=experiments.ouro_crg_full_sft
figs=/path/to/output
revision=f9002b3a6602b8e9382a9521ceafff73d3c8b35f  # 旧导出器引用迁移前的原始报告链接
python -m "$study.extension.figures" --out "$figs"
python -m "$study.extension.export_html" "$figs/Ouro-CRG-TRACE.html" --figures "$figs" --ref "$revision"
```

绘图时输出 `figures-sha256.json`，记录基准排列顺序、各基准统计数据及四张图的 PDF、PNG 哈希。导出前会核验这些信息。若只导出一套基准，在绘图和导出命令的末尾都加上 `--suite crg` 或都加上 `--suite trace`。切换基准或更新数据后，先在目标目录重新绘图。若直接复用本目录下已核验的双基准图，跳过绘图命令，将导出命令中的 `--figures "$figs"` 去掉即可。

在交互页点选矩阵中的任务名，可查看该任务在四个深度的分数轨迹。默认根据所选任务、种子和判分方式下的全部四条曲线共同选择纵轴范围。若要跨任务比较变化幅度，可取消“按当前任务缩放纵轴”，将纵轴固定在 0–100。静态图和总表始终使用原始判分。

## 仅重算生成结果的分数

将准备好的 `crg/` 和 `trace/` 放在同一个目录。也可分别指定不同的父目录。TRACE 的源文件来自仓库[固定的公开版本](https://drive.google.com/file/d/1S0SmU0WEw5okW_XvP2Ns0URflNzZq6sV/view)。ZIP 大小为 80,126,476 字节，预处理会校验 SHA-256。未提供本地 ZIP 时可去掉 `--archive` 选项，由仓库的数据脚本下载。

```bash
export CUDA_VISIBLE_DEVICES=''
study=experiments.ouro_crg_full_sft
data=/path/to/inputs
mkdir -p "$data"
# 若已有同一划分，可跳过这两条数据生成命令
python -m "$study.inputs" "$data" --data-only
python -m looplora.data prepare --suite trace --seed 11 --output-dir "$data/trace" \
  --archive /path/to/TRACE-Benchmark.zip
python -B -m "$study.extension.results" verify --data "$data"
```

CRG 数据生成使用 reasoning-gym 0.1.24、tokenizers 0.22.2 和原仓库依赖。`--data-only` 只导入所需的十种生成器，无须下载底座。TRACE 文本评分使用 rouge 1.0.1 和 sacrebleu 2.6.0。全量重判从逐题生成文本出发，核对参考答案、标签哈希与评分结果，包含开发预检。NLL 使用记录的逐题浮点和与有效 token 数重新聚合。

## 在 GPU 上重新训练与测试

使用 Linux、Bash、tar 及[原实验环境](../README.md#复现)，另安装上述 TRACE 评分依赖。准备 [Ouro-1.4B 固定版本](https://huggingface.co/ByteDance/Ouro-1.4B/tree/574fa66cb8bf5abdc979642d01cf2b79b16bfab1)的完整本地快照，包含模型实现、配置、分词器和权重。两个基准分别启动，以免在同一张卡上同时运行两个模型。

```bash
export LOOPLORA_OURO_SNAPSHOT=/path/to/Ouro-1.4B
export TRACE_ARCHIVE=/path/to/TRACE-Benchmark.zip
ext=experiments/ouro_crg_full_sft/extension
bash "$ext/replicate.sh" crg /path/to/new-crg-run
bash "$ext/replicate.sh" trace /path/to/new-trace-run
```

[replicate.sh](../../../../../experiments/ouro_crg_full_sft/extension/replicate.sh) 使用物理 GPU 4、5、6、7，每个进程只看一张卡，并为各卡设置独立的模块和编译缓存。脚本将输出放在给定工作目录。CRG 解包之前的 9 条开发轨迹，验证 5e-6 选择锁，补跑 d=1 的 3 个种子，并对照 d=2、3、4 的归档。TRACE 重建数据与 5,120 token 训练日程，在新目录完成 4 个深度检查、显存与恢复检查、12 条开发预检与统一选率，随后训练、评测并独立核验 12 条正式轨迹。

TRACE 的训练完成顺序不限。每条训练轨迹结束后，该卡可领取同一个种子中任何已提交阶段的评测，优先深度较大的模型。评测器每次读取阶段对应的深度和权重。每个种子结束后，`trace_records local` 会检查全部四深度、九阶段、八任务。工作目录记录含实际运行时长和 GPU 信息，因此重跑产生的文件哈希通常与首次发布不同。`local` 对照本次运行自己的预检记录，`verify` 对照仓库内已发布的证据。

若中断，保留工作目录并重用命令。训练从最近已提交任务的 FP32 状态重启。评测跳过已提交任务，未完成的一项从头运行。若只重试单个作业，可按以下方式操作。

```bash
study=experiments.ouro_crg_full_sft
run=/path/to/new-trace-run
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=4
export HF_HUB_OFFLINE=1 USE_HUB_KERNELS=NO TORCH_DISABLE_NATIVE_JIT=1
export PYTORCH_ALLOC_CONF=expandable_segments:True TOKENIZERS_PARALLELISM=false
python -m "$study.extension.trace_train" "$run" --seed 11 --depth 4 --resume-dir "$run/trace-masters"
python -m "$study.extension.trace_eval" "$run" --seeds 11 --depths 4
CUDA_VISIBLE_DEVICES='' python -m "$study.extension.trace_records" local --data "$run" --seeds 11 --depths 4
```

## 实测训练成本

四个深度匹配训练数据与更新次数。更多轮次会增加前向和反向计算。以下数值来自单张 RTX 5090 上各条轨迹的 [CRG 训练记录](report/crg/training.csv)和 [TRACE 训练记录](report/trace/training.csv)。

| 基准与统计量 | d=1 | d=2 | d=3 | d=4 |
|---|---:|---:|---:|---:|
| CRG 每条轨迹训练分钟数 | 12.08 | 21.78 | 31.37 | 40.83 |
| CRG 训练显存峰值（GiB） | 24.30 | 24.30 | 24.30 | 24.30 |
| CRG 裁剪前梯度范数大于 1 的步数占比 | 92.7% | 88.4% | 86.6% | 86.8% |
| TRACE 每条轨迹训练分钟数 | 28.60 | 54.93 | 80.25 | 105.43 |
| TRACE 训练显存峰值（GiB） | 27.66 | 28.20 | 28.72 | 29.24 |
| TRACE 裁剪前梯度范数大于 1 的步数占比 | 94.8% | 93.6% | 96.0% | 96.4% |

训练时间将每项任务的 `seconds` 相加后对三个种子取均值，包含优化器初始化与阶段内检查，另需预留数据准备、预检、读写权重和全量推理的时间。显存取全部种子和任务的 `peak_bytes` 最大值，按 PyTorch 已分配张量统计，设备还需要驱动和缓存空间。两套实验均在每次更新前以 1 为上限裁剪全局梯度范数。表中占比为该深度全部 `clipped_steps` 之和除以 `updates` 之和。

## 权重与存储

训练状态与底座文件不提交到 Git。下面给出未压缩空间，另须预留写入临时文件的空间。整个运行目录保留同一任务的最终 FP32 续训状态和各个任务末尾的完整 BF16 推理权重。每个进程提交下个任务时会临时多占约 5.35 GiB 的主权重空间。

| 场景 | BF16 | FP32 | 未压缩合计 |
|---|---:|---:|---:|
| CRG 新增三个单轮种子 | 80.2 GiB | 16.0 GiB | 96.2 GiB |
| TRACE 一个种子四深度 | 85.5 GiB | 21.4 GiB | 106.9 GiB |
| TRACE 三个种子四深度 | 256.5 GiB | 64.1 GiB | 320.6 GiB |

本机通过无损压缩保存中间权重和最后的 FP32 状态。可用 NumPy 和 zstd 单独执行下列命令。程序默认保留原件。每个 BF16 阶段相对固定底座压缩，FP32 主权重相对同阶段的 BF16 值保存低 16 位和舍入残差。两种压缩均重建原始 safetensors 字节并按训练记录的 SHA-256 核验。

[BF16 工具](../../../../../experiments/ouro_crg_full_sft/storage.py)在每次写入新压缩件前检查约 10.68 GiB 可用空间，恢复一份原件前检查约 6.68 GiB。[FP32 工具](../../../../../experiments/ouro_crg_full_sft/extension/masters.py)写入压缩件和恢复原件时均检查约 6.35 GiB。核验 FP32 压缩件前应先恢复对应的 BF16 文件。恢复 FP32 时如果缺少该文件，程序会先恢复并保留这份约 2.67 GiB 的 BF16 文件。因此在同一分区从两份压缩件恢复这对原件时，起始需预留约 9.02 GiB。批量操作还应为已写出的文件预留空间。

```bash
export CUDA_VISIBLE_DEVICES=''
export LOOPLORA_OURO_SNAPSHOT=/path/to/Ouro-1.4B
study=experiments.ouro_crg_full_sft
run=/path/to/new-trace-run
python -m "$study.storage" "$run" pack --seed 11 --depths 4 --stages 1 2 3 4 5 6 7 8
python -m "$study.extension.masters" "$run" pack --seed 11 --depth 4 --stage 8 --resume-dir "$run/trace-masters"
# 可将 pack 改为 verify 或 restore。CRG 的最终阶段是 10
```
