# TRACE 与 CRG 的原生末轮任务监督

TRACE 和 CRG 都在原生第 $D$ 轮计算任务监督 $\mathrm{CE}_D$。Ouro 取 $D=4$，Inkling 2 Mini Base 取 $D=3$。Final Fisher 仅在第 $D$ 轮读出标定，Multi-depth Fisher 使用第 2 至 $D$ 轮的读出。两者均对共享权重沿所有先前调用反向传播。 [论文设置](../../paper.md#41-实验设置) · [方法推导](../../docs/studies/shared-fisher-lora/method.md)

本目录直接归档下列 27 条训练轨迹。Ouro CRG 和 Inkling 的 Final Fisher 及额外读出对照在独立目录保存，统一计数见[汇总数据](#汇总数据)。

| 底座和任务流 | 配置数 | 已训练阶段 | 每配置主监督步数 | 每配置监督 token 数 | 每张评测矩阵 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Ouro TRACE | 11 | 88 / 88 | 2,220 | 2,199,155 | 8×8 |
| Inkling TRACE | 8 | 64 / 64 | 2,220 | 2,049,440 | 8×8 |
| Inkling CRG | 8 | 80 / 80 | 3,000 | 859,530 | 10×10 |

本轮 27 条轨迹合计完成 232 个训练阶段、66,180 次主监督更新和 47,462,465 个监督 token。这里每套任务流含六种非 Fisher 基线和两档 Multi-depth Fisher，Ouro TRACE 还包含 Final Fisher、无 Fisher 和 Fisher(2,4)。根据各轨迹的 `config.json`、`training.json` 和阶段检查点核对了深度、零辅助损失和每个任务的主监督更新数与监督 token 数。逐阶段评测见[矩阵索引](../../docs/README.md#主结果与阶段矩阵)。

所有 TRACE 轨迹都从冻结底座重新训练。使用官方顺序 1、种子 11、每任务至多 1,000 条训练样本、5 个 epoch、有效批量 16，每阶段评测全部 7,794 条测试。Inkling CRG 沿用已锁定的末轮配方。Ouro CRG 已核验的主结果和秩 8 消融也采用此监督。 [Ouro CRG 首批八种配置](../trace-crg-shared-fisher-seed11/report/main-summary.md#crg-algorithmic) · [Ouro CRG 的 Final Fisher 和读出对照](../trace-crg-shared-fisher-seed11/report/ablation-summary.md#crg-algorithmic)

Ouro 的旧版 TRACE 配置对六条基线和两档 Multi-depth Fisher 均使用 $\mathrm{CE}_4 + 0.2\,\mathrm{CE}_2$。原训练日志均记录了非零的第 2 轮辅助损失。本轮用 $\mathrm{CE}_4$ 从冻结底座重跑九条主表轨迹和两条额外对照。旧版训练和阶段矩阵保存在原归档。 [历史研究线](../../docs/archive.md)

## 汇总数据

[秩 8 和秩 32 的配对分差、监督预算与权重谱](report/rank-contrast.md)复用八条 Multi-depth Fisher 轨迹，不增加训练或生成。用原生末轮的测试集预测重算即时分和末分。另从八个末阶段权重的 2,592 个单任务投影增量复算谱分布。运行 `CUDA_VISIBLE_DEVICES="" python -m experiments.trace-native-ce-seed11.rank_contrast`，需要本地归档的预测、末阶段权重和分词器。

[四套实验汇总表](report/comparison.md)和[精确数据](report/comparison.json)按下列来源合并，共 44 条独立轨迹。

| 训练归档 | 主表 | 额外标定读出对照 |
| --- | ---: | ---: |
| [本目录](report/) | 25 | 2 |
| [Ouro CRG](../trace-crg-shared-fisher-seed11/report/) | 9 | 2 |
| [Inkling 追加标定配置](../inkling-fisher-ablation-seed11/report/) | 2 | 4 |

36 张主结果矩阵含 324 个阶段、2,952 个评测单元和 1,842,336 条预测。8 张额外对照矩阵含 72 个阶段、656 个评测单元和 409,408 条预测。两处均排除冻结参照。每个单元对应某一训练阶段在一项测试任务上的评测。[循环梯度与预测保留的 12 条轨迹](../fisher-paths-seed11/README.md)单独汇总。

[归档键](../../docs/README.md#实验名称与归档标识)保持不变。两种秩 8 Fisher 基线都列入主表。Inkling 的 Final Fisher 及其余两种读出对照使用[固定的六份报告摘要](preflight/inkling-readouts.json)核验。原始归档的训练顺序和目录划分与论文中的展示顺序分别维护。

## HiDe-Prompt 校准更新

上表和汇总 JSON 中的更新数均指在真实训练样本上执行的主监督更新。HiDe-Prompt 在完成各阶段主监督训练后，还用回放特征校准任务路由器（TII）和共享词表残差（TAP）。下表给出每个底座的步数，两底座相同。

| 任务流 | 主监督训练 | 路由器校准 | 词表残差校准 | 合计优化器步数 |
| --- | ---: | ---: | ---: | ---: |
| TRACE | 2,220 | 448 | 576 | 3,244 |
| CRG | 3,000 | 576 | 880 | 4,456 |

阶段从 1 开始编号。路由器首阶段无需拟合，此后每阶段更新 64 步。词表残差在第 $k$ 阶段校准 $16k$ 步。两项回放使用 AdamW，学习率依次为 0.01 和 0.001。校准的合成样本不计入主监督目标 token 数。四份原始 `training.json` 的每个阶段分别记录 `updates`、`tii_steps` 和 `tap_steps`。 [主监督训练](../../looplora/prompt_train.py) · [路由器与词表校准](../../looplora/hide_prompt.py) · [论文中的基线设置](../../paper.md#42-对比基线)

## Ouro TRACE

在仓库根目录使用原 Ouro 的 vLLM 0.18.0 环境。新的输出目录保存 11 份正式训练配置及对应的两阶段开发预检。各训练阶段保存检查点，所有正式评测归档逐条预测。 [Ouro 环境](../../docs/guides/ouro-vllm.md) · [数据划分](../../docs/studies/spectral-looplora/protocol.md)

~~~bash
(
  export PYTHONPATH="$PWD:/root/.cache/looplora/vendor:/data0/ziyi/looplora/crg-deps"
  export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
  export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
  ouro_python=/root/miniconda3/envs/sea/bin/python
  ouro_study=experiments.trace-native-ce-seed11.ouro
  "$ouro_python" -m "$ouro_study" prepare
  "$ouro_python" -m "$ouro_study" preflight --gpus 0 1
  "$ouro_python" -m "$ouro_study" run --gpus 0 1 2 3
)
~~~

默认输出为 `/data0/ziyi/looplora/trace-native-ce-seed11/ouro`。正式队列完成后复核 88 个阶段和原始预测，在该目录下的 `report/` 按原始分组写出八张比较矩阵和标定对照矩阵。汇总时将 Final Fisher 与另八种配置一起列入主表。用 `status` 查看各轨迹的阶段进度。

## Inkling TRACE 与 CRG

使用固定权重快照及 vLLM 0.35.0 环境。可为 TRACE 复用经样本 ID、模型权重、解码配方、查询签名和原始分数复核的冻结参考与查询缓存。TRACE 新建训练配置和两阶段真权重预检，所有正式训练阶段均从本次轨迹产生。 [模型与运行环境](../inkling-mini-trace-crg-seed11/README.md)

下方是原始双卡训练入口。查阅[单卡训练的等价性检查](inkling-storage.md)可复核冻结专家的无损存储、BF16 梯度求和顺序，以及两套任务流中 32 个开发集检查点的逐位重放步骤。

~~~bash
inkling_env=/data0/ziyi/looplora/envs/inkling-mini-vllm035
inkling_archive=/data0/ziyi/looplora/inkling-mini-trace-crg-seed11
export PATH="$inkling_env/bin:$PATH"
export CUDA_HOME="$inkling_env/lib/python3.11/site-packages/nvidia/cu13"
export FLASHINFER_WORKSPACE_BASE=/data0/ziyi/looplora/envs/inkling-flashinfer-cache
export PYTHONPATH="$PWD" HF_HUB_OFFLINE=1 USE_HUB_KERNELS=NO TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8
inkling_python="$inkling_env/bin/python"
inkling_study=experiments.trace-native-ce-seed11.inkling
"$inkling_python" -m "$inkling_study" prepare --reuse-frozen "$inkling_archive"
"$inkling_python" -m "$inkling_study" preflight --gpus 0 1
"$inkling_python" -m "$inkling_study" run --gpus 0 1 2 3
"$inkling_python" -m "$inkling_study" report
~~~

TRACE 默认输出为 `/data0/ziyi/looplora/trace-native-ce-seed11/inkling`。可省略 `--reuse-frozen` 并在运行时生成新的冻结输入。CRG 从已封存的三轮原配方继续，可在上述 Inkling 环境运行以下入口。它只调度 CRG，结果写入原输出目录下的 `report-crg/`。

~~~bash
"$inkling_python" -m experiments.trace-native-ce-seed11.inkling_crg --gpus 2 3
~~~

三个队列使用同一套物理 GPU 租约，可根据当前空卡调整 `--gpus`。原生双卡 Inkling 训练可以从已提交阶段继续。单卡训练使用[独立队列和回执](inkling-storage.md#同一任务流内的调度与核验)，中断后先核对运行方式与产物。 [27 条 SwanLab 轨迹](swanlab-runs.json) · [SwanLab 追踪指南](../../docs/guides/swanlab.md)

训练和评测的独立耗时、利用率采样及提速对照入口见 [工程效率记录](report/efficiency.md)。`experiments.trace-native-ce-seed11.dispatch_vllm` 使用同一套 GPU 和逐阶段租约，把同一方法已提交的相邻二至四个检查点交给一个 vLLM 引擎，写入原有阶段记录和逐条预测。 [分组入口](dispatch_vllm.py)

对 LoRA 类方法，先用 `vllm_stage_reuse --probe-output` 在相同配方下复算至少两个完整的阶段，再用 `--proof` 指定通过的逐条一致性回执。 [逐条复算入口](vllm_stage_reuse.py) · [Ouro TRACE 回执](report/efficiency/ouro-reuse.json) · [Inkling TRACE 回执](report/efficiency/inkling-trace-reuse.json) · [Inkling CRG 回执](report/efficiency/inkling-reuse.json)

HiDe-Prompt 和 CODA-Prompt 直接使用原生评测入口的 `--first` 和 `--last`，只改变连续的阶段范围。`--proof` 指向同一输出目录的 `preflight/receipt.json`。入口检查相同方法的两阶段开发集记录、模型、末轮监督、训练来源和各阶段锁。Inkling 的开发预检在同一引擎上切换两阶段，Ouro 的开发预检分别运行两个阶段，并单独验证词表头替换与恢复。这些预检只覆盖开发集。每阶段的正式分数都通过原有的全量预测和计分审计后才进入主表。 [原生连续提示评测](../../looplora/prompt_evaluation.py)

可用 Inkling TRACE 秩 8 Multi-depth Fisher 第三阶段的已提交检查点复测两种 Fisher 计算路径。对照使用两张空卡，输出独立的用时、显存与一致性回执。 [对照入口](fisher_forward_efficiency.py) · [MeetingBank 样本实测](report/efficiency/inkling-fisher-forward.json)

~~~bash
native_root=/data0/ziyi/looplora/trace-native-ce-seed11
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=2,3 "$inkling_python" \
  -m experiments.trace-native-ce-seed11.fisher_forward_efficiency \
  --config "$native_root/inkling/trace/ours-rank8/config.json" \
  --stage 3 --examples 4 --output "$native_root/performance/meetingbank-fisher-reproduction.json"
~~~

## 真权重预检

Ouro 的 11 条配置和 Inkling 的 8 条配置均完成了末轮监督的两阶段开发训练与 vLLM 检查，并核对了真实权重合并和连续提示路径。正式报告由完整任务流的检查点和全量测试生成。 [Ouro 回执](preflight/ouro-receipt.json) · [Ouro 输入摘要](preflight/ouro-preparation.json) · [Inkling 回执](preflight/inkling-receipt.json) · [Inkling 输入摘要](preflight/inkling-preparation.json)

## 论文主表

[归档核验](comparison.py)用[冻结参考与查询缓存的摘要](preflight/evaluation-inputs.json)、评测配置、检查点和原始分数重建各阶段评测文件，逐个比对 SHA-256。这样可以发现不影响最终 OP、BWT 或 FWT 的早期单元格改动。两种 Fisher 基线与标定对照还要检查 Fisher 的读出集合、各深度的观测次数、目标 token 数和历史罚项。

Inkling 切到单卡前，双卡训练已经完成 [TRACE 的 LoRA 和秩 8 Multi-depth Fisher](preflight/inkling-trace-two-card.json)，以及 [CRG 的 InfLoRA 和两档 Multi-depth Fisher](preflight/inkling-crg-two-card.json)。[轨迹审计](trajectory.py)核对两份清单和每条轨迹的配置、训练记录与各阶段检查点摘要。其余 11 条轨迹还须提供[单卡权重核验回执](inkling-storage.md)。这些文件摘要用于核对本次发表的原始记录，包含计时的文件在独立复跑后会有不同的字节摘要。

每套任务流共用一次冻结参考评测。Ouro 的低秩方法按任务把 token ID 提交给 vLLM，两个连续提示方法按输入长度分批提交嵌入，每批至多 128 条。两种路径的引擎均允许同时调度 128 条请求和 8,192 个 token。Inkling 在所有方法上按长度排序，每批至多提交 64 条请求。连续提示占用额外 32 个位置，同一任务保留相同文本与输出预算。主表始终对完整测试集计分。

CRG 的配对分析用 `python -m experiments.trace-native-ce-seed11.crg_pairs` 复算。程序读取已核验的矩阵及其原始预测，检查测试集、样本顺序、格式与答案，分别对照最后阶段的 InfLoRA 和各方法学完当前任务时的表现。全部矩阵发布后加 `--require-complete`。 [逐题比较](report/crg-pairs.md) · [任务级计数](report/crg-pairs.json)

单条轨迹完成后，可在对应底座的固定环境中从原始预测重算分数。下例使用 Inkling 环境。可选任务流为 `ouro-trace`、`inkling-trace` 和 `inkling-crg`，方法名与输出文件夹一致。

~~~bash
CUDA_VISIBLE_DEVICES="" "$inkling_python" -m experiments.trace-native-ce-seed11.trajectory inkling-crg inflora
~~~

[逐轨迹核验](trajectory.py)检查全部阶段与任务的文件、样本标识、预测摘要、评分、监督预算和训练来源。结果写入该研究输出目录的 `verified-trajectories/`。加上 `--publish` 可在仓库中生成新矩阵及各任务学习前、即时和最终分数，同时刷新[写作索引](../../docs/README.md)和 [paper.md](../../paper.md) 中六处 `<!-- results … -->` 后的表格。一张跨底座汇总表、四张主表和一张消融表均从已核验矩阵取数。TRACE 展示两位小数，CRG 展示三位小数。已有数据必须与复核结果一致，表外的分析段落会保留。写作时如需调整表头或行名，应同时修改生成逻辑及[表格校验](../../tests/test_native_trajectory.py)。

[写作索引](../../docs/README.md#主结果与阶段矩阵)中的每个分数都链接到完整的训练阶段 × 测试任务矩阵。可用 `python -m pytest -q tests/test_native_ce_comparison.py` 在 CPU 上复核仓库里已发布的独立轨迹，以及汇总程序对错误配方、样本或分数的拒绝行为。

在保留四套原始报告的实验机器上运行 `python -m experiments.trace-native-ce-seed11.comparison`。程序检查方法配置、训练和测试划分摘要、各阶段监督预算及冻结参考，再从每张矩阵复算最终分数、即时分数、净习得、BWT 和 FWT。两种底座的目标 token 数各自在同底座内对齐。CRG 保留三位小数，单题差距为 0.025 个百分点。

[汇总表](report/comparison.md) 还列出两种秩 8 Fisher 基线及同结构对照间的差距，方向统一为 Multi-depth Fisher 减对照。最终差距拆成即时差距和旧任务后续变化。资源表按配置汇总可训练参数峰值和末阶段状态大小。后者取训练日志中末阶段的 `adapter_state_tensor_bytes`，包含历史状态和适用的 Fisher 张量，排除冻结底座和文件元数据。配套的 [JSON](report/comparison.json) 保留精确指标、字节数、更新步数、监督 token 总数和每条轨迹的摘要。覆盖率分为 36 张主结果和 8 张额外对照。每条训练轨迹只计一次。

在另一台机器上也可以用已安装项目依赖的 CPU 环境运行 `python -m experiments.trace-native-ce-seed11.comparison --check-published`。它只读仓库中的轨迹和归档，核对逐阶段记录、每条轨迹的 SHA-256、精确指标、资源统计及 Markdown 表。核对单卡训练来源时直接读取预检回执和对应源码字节，无需导入 Triton 内核。该命令不访问原机器的绝对路径。要再次按每条生成文本计分，仍需原始预测文件和上文的 `trajectory` 入口。

Ouro 的四组秩 8 对照还会逐基准核对首阶段 LoRA 因子的 SHA-256。首阶段历史为空，各组应当学到相同参数。独立解码的预测可能不同，因而仍对各组分别计分。主表汇总时，两个 TRACE 和 Inkling CRG 的冻结参照及提示查询缓存分别与预检摘要绑定，Ouro CRG 用仓库内的原始归档核对。

[首阶段核验程序](first_stage.py)读取两套任务流的原始检查点、底座和预测，按样本 ID 比较输出文本与停止原因。运行 `python -m experiments.trace-native-ce-seed11.first_stage` 可在 CPU 上重建 vLLM 使用的 48 个 Q/V 投影并计算摘要，结果保存至 `report/first-stage.json`。投影摘要来自同一 CPU 环境的权重重建，文本与停止原因来自正式 GPU 评测。

TRACE 主表采用发布的严格匹配规则。使用 `python -m experiments.trace-native-ce-seed11.trace_whitespace --require-complete` 在 CPU 上复算去首尾空白的敏感性分析。脚本对两个底座各 11 条轨迹逐阶段核对八项任务的样本 ID，并重新验证四个整串匹配任务的逐条生成文件摘要及严格分数。另存的 Inkling 三条轨迹也从逐题预测复算。迁移数据盘时可用 `--inkling-controls` 指定包含 `trace/` 的读出实验根目录。复算结果写入 `report/trace-whitespace.md` 和 `report/trace-whitespace.json`。 [当前敏感性结果](report/trace-whitespace.md)

在实验机器上运行 `python -m experiments.trace-native-ce-seed11.crg_pairs --require-complete` 可核对 [CRG 逐题变化](report/crg-pairs.md)。运行 `python -m experiments.trace-native-ce-seed11.stage_transfer --require-complete` 可从仓库内的矩阵生成[两种任务流的阶段分解](report/stage-transfer.md)。[SD-LoRA 历史增量](../../docs/studies/spectral-looplora/sd-lora-audit.md#两个底座的历史增量)另附 36 个原始检查点的核验方法与数据。
