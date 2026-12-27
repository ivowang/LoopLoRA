# E1 的复现与核对

[动机实验](../../../README.md) › [历史实验](../../README.md)

在包含本目录的仓库根目录执行。推荐 Linux 与 Python 3.11。仅核对归档时，模型、GPU 和 PyTorch 都可以省去。

## 从原始回答复算

运行单元测试仅需标准库。审计时给 `E1_INPUT_ROOT` 指定一个包含 `crg/<任务>/train.jsonl` 和 `crg/<任务>/dev.jsonl` 的目录。输入校验绑定了仓库内的[原始清单](../../../../../experiments/crg-algorithmic-seed11/data-manifest.json)，数据种子为 20261212。

```bash
export CUDA_VISIBLE_DEVICES=''
export E1_INPUT_ROOT=/path/to/inputs
e1=experiments.ouro_e1_order
python -S -B -m unittest "$e1.test_e1"
python -S -B -m "$e1.release" verify --html /tmp/LoopLoRA-E1.html
```

如果本地尚无数据，可在执行 `verify` 前用仓库生成器重建。在装有 reasoning-gym 0.1.24 和 tokenizers 0.22.2 的环境中，使用新的空目录。

```bash
export E1_INPUT_ROOT="$(mktemp -d)"
python -B -m experiments.ouro_crg_full_sft.inputs "$E1_INPUT_ROOT" --data-only
```

生成器按原始清单准备全部切分。E1 训练只读 train，计分只读 dev。共用的实卡预检会做文件完整性检查。测试样本未参与 E1 的训练、推理、判分或选参。

`release verify` 从 `report/records.zip` 临时解压全部训练与生成记录。先验证两套执行环境、源码、每一批的样本索引摘要、监督量、填充量、训练步数和权重哈希链，随后按原始开发集题序，用 [CRG 函数](../../../../../looplora/crg_scoring.py) 从回答文本和输入元数据重新计算格式与正误，核对解码上限、题目 ID、输出哈希、逐项计数和全部 70 个完成记录。最后重新生成四张 CSV 和 Markdown，和归档逐字节比对。按需导出的 HTML 包含 66,304 条原始回答，无网络依赖。浏览器可直接打印前五页。开发集正确性取决于任务规则，若题目允许多个解，文本与参考答案不同也可能正确。

只凭归档能验证检查点引用和记录完整性。若要重新校验两份模型文件的内容，设置下文的 `LOOPLORA_OURO_SNAPSHOT` 和 `E1_STORE`，在训练环境中执行 `python -B -m "$e1.release" verify --weights`。这一步会计算文件 SHA-256，并检查所有 BF16 张量的名称、形状、有限性和早退门的逐位一致性。

## 重建训练顺序

[固定批次表](../../../../../experiments/ouro_e1_order/plan/LoopLoRA-E1-batches.csv)和[观测表](../../../../../experiments/ouro_e1_order/plan/LoopLoRA-E1-observations.csv)是执行依据，两个摘要写在 `protocol.py` 中。以下过程独立重建训练顺序，程序见 `reconstruct.py`。

1. 任务编号 i 从 1 到 10，按原始清单的 algorithmic 顺序。对每项任务用 Python `random.Random(101 * 1009 + i)`，三遍连续使用同一个随机数生成器。每遍先打乱 1,600 个行号，再以 256 条为窗口，按含 BOS 和 EOS 的总长度稳定排序。每 16 条组成一个批次，最后在该窗口内打乱批次。
2. 串行组将十项任务依次连接。混合组中第 b 个区段（b 从 1 到 10）先将每个任务名连续重复 30 次，再用 `random.Random(101 * 2000003 + b).shuffle` 打乱 300 个任务名。读到一个任务名就取出该任务下一个尚未使用的整批。
3. 预检按底座分词器重算全部批次的监督 token 数和填充后 token 数。在实际训练改动参数前，模型端也会对每批再次编码核对。训练样本最大长度为 362，开发集最长提示加对应生成上限为 463，均低于 2,048 的上下文长度。

## 重新训练

使用完整的 [ByteDance/Ouro-1.4B 固定快照](https://huggingface.co/ByteDance/Ouro-1.4B/tree/574fa66cb8bf5abdc979642d01cf2b79b16bfab1)。仓库内 `experiments/ouro_crg_full_sft/common.py` 的 `verify_model` 检查模型实现、配置、分词器和权重。本次使用 Python 3.11.18、PyTorch 2.14.0+cu130、Transformers 4.57.6、tokenizers 0.22.2、safetensors 0.7.0、huggingface-hub 0.36.2 与 Triton 3.8.0。原生贪心解码，不需要 vLLM。

```bash
e1=experiments.ouro_e1_order
export LOOPLORA_OURO_SNAPSHOT=/path/to/Ouro-1.4B
work=/path/to/new-e1-run
export E1_INPUT_ROOT="$work/inputs"
export E1_RUN="$work/run"
export E1_STORE="$work/models"
export E1_SNAPSHOTS="$work/queue"
python -B -m "$e1.replicate" preflight "$work" &&
python -B -m "$e1.replicate" run "$work" &&
CUDA_VISIBLE_DEVICES="$(nvidia-smi -i 4 --query-gpu=uuid --format=csv,noheader)" \
    python -B -m "$e1.replay" seq "$work/replay/seq.json" &&
CUDA_VISIBLE_DEVICES="$(nvidia-smi -i 5 --query-gpu=uuid --format=csv,noheader)" \
    python -B -m "$e1.replay" mix "$work/replay/mix.json" &&
python -B -m "$e1.release" build --weights --replay-dir "$work/replay" \
    --folder "$work/report" --html "$work/E1.html" &&
python -B -m "$e1.release" verify --weights --folder "$work/report"
```

`work`、`E1_STORE` 和 `E1_SNAPSHOTS` 应为本次运行独占的新位置。可将 `E1_INPUT_ROOT` 指向已有的完整 CRG 数据目录的上级。若 `crg` 不存在，入口会生成数据。显卡按 nvidia-smi 的索引解析 UUID，子进程每次只看到一张卡。实测硬件为四张 RTX 5090。预检和训练分开运行，预检参数全部丢弃。

| GPU | 实卡预检 | 正式运行 |
| --- | --- | --- |
| 4 | 最终轮 logits、损失、更新和重新加载 | 串行训练 |
| 5 | 四轮反传、FP32 主权重保存恢复 | 混合训练 |
| 6 | 每项最长的 50 个开发提示与仓库贪心生成对照 | 按模型时点领取评测 |
| 7 | 跨任务保存恢复与下一步连续更新逐张量比较 | 按模型时点领取评测 |

原运行先在 GPU 7 上使用 `evaluate --base-only` 计算共同底座，然后加入普通评测队列。复现入口允许任一个新评测进程领取底座。模型副本和训练进程相互独立，锁按模型时点分配。GPU 的领取次序和文件写入耗时不参与训练预算。运行日志在 `$work/logs` 下。

正式训练使用的预测文件在复核时保持只读。训练结束后，另在 GPU 4、5 上重载各自的终点模型，通过原仓库的 `looplora.run.generate_batched` 再次生成相同开发题。此处不经 E1 的解码封装，逐任务比较有序 ID 与完整回答列表的 SHA-256。相同回答只在正式结果中统计一次。为清晰起见，上面的命令依次执行两次复核，实际可在对应训练卡空闲后同时进行。

## 文件、资源与恢复

- `E1_RUN/train/{seq,mix}/` 含配置和 69 份训练快照记录。每份 `updates` 从上一个观测点的下一步开始，直到当前观测步，含每步损失、裁剪前的梯度范数和批次摘要。`optimizer_step` 是该观测点实际检查的 AdamW 步数。每个 300 步区段的第一步额外记录梯度覆盖。
- `E1_RUN/dev/{base,seq,mix}/GGGG/` 中的 `done.json` 记录本次任务集和来源，每个任务一份 `.json` 计分记录和一份 `.jsonl.gz` 逐题生成结果。基座只有 `base/0000` 一份。普通运行见到完成标志会跳过该时点，发布前的 `audit` 另行完整重判，并复查解码源码。
- `E1_SNAPSHOTS` 是训练与评测共用的临时队列。单份 BF16 模型约 2.87 GB，两个训练进程各允许最多六份未评快照，推荐单独预留 45 GB 以上。评测完成后释放该时点的中间副本。磁盘或共享内存均可，需支持原子重命名与文件锁。
- `E1_STORE/final/{seq,mix}.safetensors` 保留第 3,000 步的完整 BF16 权重。`E1_STORE/recovery/{seq,mix}.pt` 在第 1,200 和 2,400 步滚动写入 FP32 主权重、AdamW 状态、随机数状态和游标。每份约 17.22 GB，写入中会同时存在新旧版本。建议模型目录预留 80 GB。如与队列共用文件系统，合计预留约 125 GB。
- 诊断进行中的实验可用 `python -S -B -m "$e1.audit" --partial`，只检查已经提交的记录。最终发布要求全部 6,000 条训练更新、所有模型时点和全部预测齐全。时间和 GPU 占用不用于补训练或挑选模型。
- 如果进程中断，保留原目录、环境和代码，重新执行 `run`。已有的完整评测保留，正在处理的任务重新核对或生成。训练从最近的完整恢复点继续，缺少恢复状态时从底座开始。重放已记录的区段必须通过逐步日志及模型摘要核对。若恢复点之前的中间权重已经丢失且该点评测未完成，需从更早的状态重放，最稳妥的方式是使用新目录从头复现。
- 使用 `replicate run` 启动时，任一子进程异常退出都会停止这一组进程。检查日志后重新执行整条 `run` 命令。进程全部停止后，如发现原子写入留下的隐藏临时文件，先核对并隔离残件，保留正式记录及锁文件。正式审计拒绝未列入清单的产物。若按本次实际运行方式独立启动各进程，只在评测进程退出时可在空出的授权卡上单独重启 `python -m "$e1.evaluate"`，只向该进程暴露这张卡。
- 独立重跑时，设备、库版本或浮点实现会影响数值，运行耗时和机器信息也会改变归档摘要。归档内的确定性复核针对同一次运行。

## 结果文件

| 文件 | 内容 |
| --- | --- |
| `report/final.csv` | 任务及宏平均的终点分数、最后更新步、剩余步数、A、F − A 和差值分解 |
| `report/grid.csv` | 11 个全局观测点的宏平均、任务覆盖、独立样本数、累计监督和填充量 |
| `report/local.csv` | 30 项任务内对齐比较和 3 项宏平均。宏平均汇集不同全局步，步号留空 |
| `report/observations.csv` | 269 行观测，含共享底座的两组引用和逐个输出文件的 SHA-256 |
| `report/audit.json` | 预算、版本、计数、档案和模型哈希 |
| `report/replay-{seq,mix}.json` | 原仓库生成函数重跑终点的输入、输出列表摘要和环境 |
| `report/records.zip` | 全部执行配置、逐步训练记录、模型哈希链、生成文本及计分记录 |

CSV 中 `*_pct` 是 0–100 的百分数，`*_pp` 是百分点。所有差值都按串行减混合计算。`*_after_pp` 是各组自己的 F − A。由于每项均有 256 题，宏平均等于总答对题数除以 2,560。终点差由原始计数计算，分别显示的两位小数相减或相加可能相差 0.01。每项完成时取真实的第 300 批更新，后续全局节点可能仍显示同样的已见批数。

## 导出图和离线包

`figure` 从已审计的 CSV 生成适合论文排版的英文矢量 PDF 和 PNG，本次使用 Matplotlib 3.11.2。`browser` 使用 Playwright 1.55.0 与 Chromium，离线遍历全部 140 种任务与观测位置的配对视图，检查筛选、逐题导航、JSONL 下载、移动端宽度和打印排版。浏览器环境需有可显示中文的字体。若使用系统 Chromium，可在命令末尾添加 `--browser /path/to/chromium`。

以下命令在发布目录已包含 `audit.json`、记录和表格后执行，`E1_INPUT_ROOT` 仍指向同一份数据。HTML 可从原始档案重新生成。离线包仅收录 E1 需要的 train 和 dev、本实验代码、供核验的基础模块与结果文件，解压后运行根目录下的 `python -S -B verify.py` 即可重判。

```bash
e1=experiments.ouro_e1_order
folder=experiments/ouro_e1_order/report
python -B -m "$e1.release" verify --html /tmp/LoopLoRA-E1.html &&
python -B -m "$e1.figure" --folder "$folder" &&
python -B -m "$e1.browser" /tmp/LoopLoRA-E1.html --pdf "$folder/results.pdf" &&
python -B -m "$e1.bundle" /tmp/LoopLoRA-E1.zip
```

## 检查 FP32 恢复状态

终点只保存 BF16 模型。为了核对小幅更新，另在两组第 2,400 步的恢复点上比较 FP32 张量与底座，验证对应的 AdamW 状态数、步号、矩形状和精度，再重建实际送评的 BF16 模型并比对文件摘要。这一步在 CPU 上进行，读取每组约 17.22 GB 的状态文件，临时写入一份 BF16 模型。下方命令使用此前的环境变量，`--scratch` 指向已有的临时目录。

```bash
for arm in seq mix
do
    CUDA_VISIBLE_DEVICES='' python -B -m "$e1.masters" "$arm" \
        --scratch "$E1_SNAPSHOTS" --out "$work/masters-$arm.json"
done
```

[运行事件](report/events.zip)保留本次各进程的原始 JSON 行日志，便于追踪启动、模型发布、评测交接和结束。逐步训练与全部生成内容在 `records.zip` 中。

对于得分为零的任务，另用 `dev.jsonl` 中的原始参考答案检查判分器。`audit.json` 内的 `dev.accepted_dev_references` 记录每项通过的题数。该项检查只做离线计分，不向模型输入答案。
