# 单遍全参微调的复现与复核

[动机实验](../../../README.md) › [历史实验](../../README.md)

本目录单独保存这次单遍实验。命令从仓库根目录运行。保留实验编号 E1 作为训练配方与批次来源，运行时使用独立的 `SINGLE_*` 路径，避免覆盖此前三遍结果。

## 在 CPU 上核对发布结果

下载包包含本次使用的训练行和开发题。解压后，在根目录运行 `python -B -S verify.py`，仅需 Linux 或 WSL 与 Python 3.11 及以上版本。命令先核对文件摘要，再从原始记录重新判分和生成全部统计表与 HTML。它不会训练模型。

使用 Git 工作区时，需要一份与原始[数据清单](../../../../../experiments/crg-algorithmic-seed11/data-manifest.json)逐文件一致的 CRG 数据。可用下载包的 `inputs` 目录进行离线核验。

```bash
export CUDA_VISIBLE_DEVICES=''
export E1_INPUT_ROOT=/path/to/inputs
m=experiments.ouro_e1_single
python -B -S -m "$m.protocol"
python -B -S -m unittest "$m.test_single"
python -B -S -m "$m.release" verify --html /tmp/LoopLoRA-E1-single-results.html
```

[单遍批次构造](../../../../../experiments/ouro_e1_single/protocol.py)读取 E1 固定的[训练表](../../../../../experiments/ouro_e1_order/plan/LoopLoRA-E1-batches.csv)和原观测表，并核验两者的 SHA-256。先按各组原始全局步排序，只保留每项局部步号 1 到 100，再从 1 开始连续编号。任务内样本编号、批次边界和每批监督量全部保留。混合的前 900 步每 300 步包含每项各 30 批，最后 100 步每项各 10 批，单个 100 步窗口内的占比可以变化。单测同时比对 [PEFT 顺序](../../../../../experiments/ouro_peft_order/protocol.py)的 s1 和 m1。

| 已锁定的训练批次顺序 | 每批身份摘要组成的列表 SHA-256 |
| --- | --- |
| 串行 | `56822f04e4506136c2ea843cfc48f56d833456b86819e87eaf75095b4726f255` |
| 混合 | `f9ed2405ba410df10373e5dcb60ab756e93fb39537bfa59d1417e36283b31323` |

每个身份摘要绑定任务名、该任务局部步号与有序的 16 个样本行号。两组的有序列表不同，整批多重集相同。每项局部总数为 100 批，样本索引恰好为 0 至 1,599 的一个排列。每组累计 288,549 个答案与 EOS token、2,416,713 个非填充 token、2,445,280 个含填充 token。

## 实卡复现

使用 [Ouro-1.4B Base 固定快照](https://huggingface.co/ByteDance/Ouro-1.4B/tree/574fa66cb8bf5abdc979642d01cf2b79b16bfab1)。模型文件、实现、分词器和数据清单由公共的 [common.py](../../../../../experiments/ouro_crg_full_sft/common.py) 核验。实测在四张 RTX 5090 上使用 Python 3.11.18、PyTorch 2.14.0+cu130、Transformers 4.57.6、tokenizers 0.22.2、safetensors 0.7.0、huggingface-hub 0.36.2 和 Triton 3.8.0。采用原生逐 token 贪心解码，未用 vLLM 推理。

环境和原始数据可复用。训练记录、快照和权重使用本次运行独占的新目录。预检会检查完整的 CRG 文件清单。若下方指定的 inputs 尚未生成，预检会通过仓库生成器准备，生成时需要 reasoning-gym 0.1.24。下载包的 inputs 仅供 CPU 复核。为重新执行全部 GPU 探针，建议在完整仓库中使用全新工作目录，或指定完整数据目录。

```bash
set -e
m=experiments.ouro_e1_single
work=/path/to/new-single-run
export LOOPLORA_OURO_SNAPSHOT=/path/to/Ouro-1.4B
export E1_INPUT_ROOT="$work/inputs"
export SINGLE_RUN="$work/run"
export SINGLE_STORE="$work/models"
export SINGLE_QUEUE="$work/queue"
export CUDA_VISIBLE_DEVICES=''
python -B -m "$m.replicate" preflight "$work"
python -B -m "$m.replicate" run "$work"
for arm in seq mix
do
    python -B -m "$m.weights" "$arm" "$work/weights/$arm.json"
done
python -B -S -m "$m.release" build --work "$work" --folder "$work/report" \
    --html "$work/LoopLoRA-E1-single-results.html"
python -B -S -m "$m.release" verify --folder "$work/report"
```

`replicate` 用 nvidia-smi 的设备 UUID 给每个子进程只暴露一张卡。预检与正式运行分开，任何探针参数均不用于正式训练。预检沿用 E1 的完整 3,000 批重建，并重新运行四个实卡探针。正式训练只读单遍批次，串行与混合均从底座重新初始化。

| GPU | 预检 | 正式运行 |
| --- | --- | --- |
| 4 | 第四轮 logits、损失与权重更新 | 串行训练，复跑串行终点，加入评测 |
| 5 | 四轮梯度和 FP32 主权重 | 混合训练，复跑混合终点，加入评测 |
| 6 | 十任务最长开发提示与原生生成比对 | 基座及训练快照评测 |
| 7 | 切换任务时的跨步保存和恢复 | 训练快照评测 |

本机通过独立进程在对应卡完成探针后启动训练和评测。复现入口统一等待预检结束。评测进程以每个模型时点为单位领取任务，具体卡号与领取顺序可能变化。训练日志在 `$work/logs`。若要复查已写完的部分，可用 `python -B -S -m "$m.audit" --partial`，它只汇总完整的训练记录和已经完成的模型评测。

## 优化器、显存和磁盘

- 两组各初始化一个 AdamW。固定学习率 5 × 10⁻⁶，动量系数 0.9 和 0.999，epsilon 为 10⁻⁸，权重衰减 0，梯度范数上限 1。每批 16 个完整样本，按答案与 EOS 的总 token 数归一化第四轮交叉熵。全部四轮参与反传。有效路径上 267 个张量、1,434,650,624 个参数参与优化，仅固定深度未调用的早退门保持原始值。
- `SINGLE_QUEUE` 保存临时 BF16 快照。每份约 2.87 GB，每组最多保留六份待评快照，建议为队列预留约 45 GB。队列满时发布线程等待，后续的优化器步数和批次完全由训练表决定。中间模型只在对应任务组的生成和计分记录写完后释放。
- `SINGLE_STORE/final/{seq,mix}.safetensors` 保存两个完整的 BF16 终点模型，可通过 [load_stage](../../../../../experiments/ouro_crg_full_sft/model.py) 加载到同版本底座。每个文件约 2.87 GB。底座配置和分词器继续使用锁定快照。
- `SINGLE_STORE/recovery/{seq,mix}.pt` 在第 500 和 1,000 步滚动写入 FP32 主权重、AdamW、游标和随机状态。单份约 17.22 GB，保存期间新旧版本可能同时存在。模型目录建议预留约 80 GB。下载包和 Git 都不含大模型及优化器文件。
- `weights` 在 CPU 上逐位比对完整 FP32 主权重转成的 BF16 和实际送评模型，检查早退门、AdamW 一阶与二阶矩、张量名、形状、有限性和步号。对本机原始运行使用 `python -B -m "$m.release" verify --weights` 可附加实物复核，需要对应的模型和训练路径。只有归档时可以复查记录与摘要，无法凭摘要还原模型参数。
- 正常完成时每组有一条连续的更新链。若中途退出，保留已写记录，独立运行同一模块时会核对恢复点和已记录前缀。浮点运算可能使重放轨迹分叉，训练器拒绝将不一致的轨迹拼接。当前发布脚本针对一次从头完成的训练、每组一次终点复跑。若有多次启动，需单独核对事件来源，或在独立目录重新运行。

## 评测与输出

每项 256 道开发题、统一提示与原仓库贪心解码。每批最多 50 个提示，生成上限沿用各任务原有设置。训练仅使用 train，正式推理和计分只读 dev。留出的测试题不用于选参、推理或判分。

| 文件 | 内容 |
| --- | --- |
| `report/batches.csv` | 一行一个整批。两组均为单遍的实际步号，包含该批的 16 个训练行号和批次摘要 |
| `report/tasks.csv` | 十项与宏平均的任务完成 A、终点 F、实际完成步、剩余步及组间差 |
| `report/pairs.csv` | 四类按题目 ID 配对的计数，含仅左侧对、仅右侧对、都对和都错 |
| `report/grid.csv` | 0 到 1,000 步每 100 步的全局进度、样本数和两组监督量 |
| `report/observations.csv` | 两组共 229 行展示，含公共底座的两次引用 |
| `report/records.zip` | 逐步更新、权重摘要链、原始回答和独立终点复跑文本 |
| `report/events.zip` | 本次实卡探针、训练、评测与复跑的进程日志 |
| `report/checks/` | 批次重建、四个实卡探针和两份终点实物复核 |
| `report/audit.json` | 版本、运行预算、归档摘要、复算总数和共同批次数值诊断 |

各行的 `*_pct` 为 0 到 100 的百分数，`*_pp` 为百分点。主比较的差值为串行减混合。共同批次诊断另比较本次单遍混合与之前三遍混合的同一全局步。诊断中的第 951 步只涉及一项任务，分母为 256。

[原始重判](../../../../../experiments/ouro_e1_single/audit.py)逐题验证题目 ID、输出文本、停止条件、格式与正误，检查原参考答案能通过判分器。每个正式回答只计一次。两组终点评测再经 `looplora.run.generate_batched` 独立生成，并逐条比对题序和回答。归档内有 30 个模型时点、219 个独立任务评测、56,064 条正式回答，另含 5,120 条独立复跑回答。

## 导出图表和离线包

图表使用 Matplotlib 3.11.2。打印和交互验证使用 Playwright 1.55.0、Chromium 和中文字体。可在 `browser` 命令后加 `--browser /path/to/chromium`。在发布版本上执行下方命令时，`E1_INPUT_ROOT` 仍指向本实验的数据。导出工具只读已发布的原始记录。

```bash
m=experiments.ouro_e1_single
page=/tmp/LoopLoRA-E1-single-results.html
python -B -S -m "$m.release" verify --html "$page"
python -B -m "$m.figure"
python -B -m "$m.browser" "$page" --pdf /tmp/LoopLoRA-E1-single-results.pdf
python -B -S -m "$m.bundle" /tmp/LoopLoRA-E1-single-results.zip --html "$page"
```

若导出新运行，向 `figure` 传入 `--folder "$work/report"`，向 `browser` 传入新生成的 HTML。离线包打包的是仓库中已完成审阅的发布结果。
