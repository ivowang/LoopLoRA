# 复现与离线核验

[动机实验](README.md) · [分数表](tables/README.md) · [代码](../../experiments/inflora_scaling/) · [实验方案、两条横轴与配对清单](protocol.md) · [旧曲线归档](archive/looplora/README.md)

**换机先看[接手指南](handoff/README.md)。** 只查已有分数及离线重判可直接使用固定版本副本。要独立重训，先按[独立复跑原实验](handoff/runs.md#独立复跑原实验)隔离旧证据，并将新预检回执登记到新副本。下文的 `pack`、`audit` 和报告命令会在当前代码目录生成文件。

**当前范围见[逐阶段清单](../studies/inflora-scaling/active-stages.csv)。** 四组都做固定任务数的九档对比，并记录串行组的每项即时分。只有 Ouro × CRG 做增加任务数的五条曲线和串行原始 LoRA。早期训练清单、校验摘要和已完成的回答只作溯源，不据此恢复另外三组的前缀训练及跨任务评测。

下列命令从仓库根目录运行。运行目录由 INF_ROOT 指定，按方法、底座、基准、完整暴露量或任务前缀分开。模型和数据沿用[已核验的原生环境](archive/looplora/replication/README.md#输入与环境)。设置 REP_DATA、LOOPLORA_OURO_SNAPSHOT、INKLING_SNAPSHOT 与 REP_CACHE。复核原始 Ouro CRG 开发题时同时设置 E1_INPUT_ROOT。每个训练或生成进程只使用指定的一张卡。

在仓库根目录先做 CPU 核对。先将 `INF_ROOT` 指向本次运行目录，`workload` 在构建任务时会读取该变量。protocol 读取主实验正式配置，锁定静态方法与数据预算。prefix 检查 128k、256k 的样本顺序、批宽直方图和训练量。extra.schedule 对补充的 4k、16k、64k 做同样核对，另检查逐任务的 ID 摘要。

```bash
python -m experiments.inflora_scaling.protocol
python -m experiments.inflora_scaling.prefix
python -m experiments.inflora_scaling.workload
python -m experiments.inflora_scaling.extra.schedule
python -m experiments.inflora_scaling.scope
```

## 报告与存档位置

只查成绩可直接进入[增加数据量](exposure/README.md)或[增加任务数](task-count/README.md)。从已有记录复核可跳到[生成报告](#生成曲线与分数表)或[整组离线复核](#整组离线复核)。

- 当前报告、图表和结果 CSV 分别在本目录的 `exposure/`、`task-count/`、`figures/` 和 `tables/`。训练、计分和发布脚本在 [experiments/inflora_scaling](../../experiments/inflora_scaling/)。
- 历史报告和原始附件在 [archive](archive/README.md)。老脚本仍按原路径读取数据，仓库用相对符号链接将原来的七个 `report/` 目录指向相应归档。请在支持符号链接的环境中检出仓库。现行全任务混合对照的核验也会用到这些凭据。
- 需要核对旧链接时，参见[迁移前的报告快照](https://github.com/ivowang/LoopLoRA/tree/f9002b3a6602b8e9382a9521ceafff73d3c8b35f/experiments/inflora_scaling/report)。原 `serial.md` 已拆成[五档阶段矩阵](task-count/README.md)。

## 原生训练

使用 Python 3.11、PyTorch 2.14.0+cu130、Ouro Transformers 4.57.6 或 Inkling Transformers 5.25.1。切换模型时切换对应的环境。沿用已验证的快照、无损冻结权重存储和 TRACE 的 Inkling 词表暂存。原生上下文上限 2,048。Ouro 的每个前向最多 8,192 个补齐位置，CRG 的初始有效批含 15、16 或 17 行，保持原单次前向。Inkling 每个前向最多 2,080 个补齐位置，CRG 至多 16 行，TRACE 至多 8 行。按有效批总监督 token 数归一后再累积梯度。

每套模型与基准先做两次独立预检。每条命令在新进程执行，同一张卡串行。预检训练的结果不用于正式训练。检查包括真实模型的梯度、任务内 AdamW 恢复、InfLoRA 任务切换、零初始化与历史因子保护、长上下文及独立权重合并。LoRA 预检使用仅前三任务的实际混合批。长输入探针用到最长输入及最长答案，不覆盖所有可能的微批组合。预检后固定源码与依赖摘要。

```bash
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=6
export OMP_NUM_THREADS=3 MKL_NUM_THREADS=3 CUBLAS_WORKSPACE_CONFIG=:4096:8
export PYTORCH_ALLOC_CONF=expandable_segments:True HF_HUB_OFFLINE=1
export INF_ROOT=/path/to/new-run
study=experiments.inflora_scaling
tag=ouro-crg
python -B -m "$study.preflight" "$tag" --method inflora
python -B -m "$study.preflight" "$tag" --method lora
```

四个 tag 为 ouro-crg、ouro-trace、inkling-crg、inkling-trace。预检回执包含耗时和设备信息，正式轨迹绑定当时的 [preflight](../../experiments/inflora_scaling/preflight/) 记录。如需独立复现实验，在独立工作副本使用新的运行目录和对应预检回执，单独保存新结果。重判已有结果直接按下文离线复核，无需重新训练。

- InfLoRA 的恢复件包含已合并的历史因子、DualGPM 基底、未完成任务的固定输入和可训练输出、优化器、随机数状态与标定记录。每 128 步及所有阶段末原子提交。训练内核不调用 Fisher。每次标定时单独核对每层的非补齐循环输入总数、方向正交性、历史投影以及更新后的能量覆盖率。
- 普通 LoRA 在每条轨迹内只创建一次 AdamW。原计划保存 128k 匹配点后继续，既不重新初始化也不重复计入这段训练量。补充计划独立初始化。日志中的 k 是固定任务集合大小，优化器阶段一直是 1。
- 重复执行相同命令时，只从最后一次提交的恢复件继续。可用 --stop 指定一次主动暂停的全局步数。模型快照仅含推理用的低秩因子。每次评测使用独立进程重新加载底座，不读取下一阶段的参数或优化器。

## 完整运行与独立核验

在每个预检通过的环境内，series 将训练、主评、独立重放和 CPU 核算放在独立进程。单卡一次运行一个命令。例如在 CRG 上，以下命令分别覆盖一条含十个评测点的串行轨迹，以及仅混合前两项的两个配对点。

```bash
python -B -m "$study.series" ouro-crg --budget 128000
python -B -m "$study.series" ouro-crg --prefix 2
```

第一条对四组按 [budgets.csv](../studies/inflora-scaling/budgets.csv) 中九档预算分别执行。第二条只对 ouro-crg 的 k=1…9 各执行一次，保存对应 128k 和 256k 两个匹配点。仅 Ouro × CRG 对这两档的所有边界做完整评测。其他三组的 series 只评完整终点，早期阶段另取当前任务的即时分。

已有训练用 --mode evaluate 重用检查点。可在另一张空闲卡上用 --mode cut --only 128000 2 核验并评测已写入的第二阶段。--mode train 单独训练并核对全部恢复状态。重放采用裸投影上的独立 FP32 重建，在生成前先比对全部合并 Q/V 权重的摘要。两个进程分别从原生生成重新取 token 对照，每题使用固定的批次和长度上限。主评和重放都检查样本 ID、token、文本、EOS、分数与源检查点。评测任务不会向训练进程传入模型、生成结果或随机状态。

- [preflight](../../experiments/inflora_scaling/preflight/) 保存八份预检记录。Inkling 的初版试跑连续两次载入模型，在第二次加载时超出显存。正式入口中预检和每次模型加载均使用新进程。重新运行验收后，四个 InfLoRA 和四个 LoRA 预检全部通过。
- [baseline.py](../../experiments/inflora_scaling/baseline.py) 在原来的原生 REP_ROOT 上逐题核对 [controls](../../experiments/inflora_scaling/controls/) 的 36 个全任务混合快照。Ouro × CRG 同时需要原始 SCALE_RUN、SCALE_STORE 和原生 dynamic_full 重评记录。四组共 76,374 题，旧串行分数不进入新表。
- [ledger.py](../../experiments/inflora_scaling/ledger.py) 按已提交的日志逐步检查样本、监督 token、微批、任务边界、激活覆盖和历史不变性。--final 同时核对最后恢复件。核算环境沿用生成所用的 Transformers 版本。
- [audit.py](../../experiments/inflora_scaling/audit.py) 对两份原始输出独立重判，校验全部题目与生成摘要，将合格的逐任务记录写入 evidence。审计不读未提交的训练状态。每个阶段的预算字段表示完整序列预算，实际工作量使用 examples、step 和 tokens。

```bash
python -B -m "$study.baseline" "$tag"
python -B -m "$study.ledger" "$tag" --budget 128000 --final
python -B -m "$study.audit" "$tag" --budget 128000 --only 128000 10
python -B -m "$study.audit" ouro-crg --prefix 2
python -B -m pytest -q tests/test_inflora.py experiments/inflora_scaling
```

## 补充 4k、16k、64k 的任务数曲线

仅对 Ouro × CRG 执行本节。先完成三档原始 InfLoRA 训练及终点评测。保留原始 INF_ROOT 的提交日志、恢复件、模型和核验记录。切换到每组的模型环境，在 CPU 上做以下检查。示例以 Ouro × CRG 为例。第二条命令使用已完整导出阶段权重的 128k 作为交叉检查。

```bash
tag=ouro-crg
python -B -m "$study.extra.recover" build "$tag"
python -B -m "$study.extra.recover" compare "$tag" 128000
```

使用[已有还原记录](../../experiments/inflora_scaling/extra/recovered.csv)中的 27 个 Ouro × CRG 阶段逐一核对。原 index 覆盖旧版四组，无需为此启动其他三组的跨任务数评测。还原仅将各投影当时已有的增量写至 recovered。对照[各阶段清单](../studies/inflora-scaling/prefixes-extra.csv)，按下列方式运行。每条命令使用一张空闲卡。原有的 128k、256k 任务仍走原入口。

```bash
python -B -m "$study.extra.series" "$tag" --budget 4000
python -B -m "$study.extra.series" "$tag" --prefix 2
```

第一条将 4000 分别换成 4000、16000、64000，只做串行中间阶段的原生主评、重放和核验。第二条仅按[前缀清单](../studies/inflora-scaling/trials-extra.csv)中 ouro-crg 的 k=1…9 各运行一次。每个 k 在 extra-lora 下从底座开始一次训练，沿途保存三档快照并逐一评测。两个入口均跳过已评的全任务终点。子进程只替换训练计划、输出位置和取权重的入口，复用原训练步、合并、解码、计分及复核逻辑。[增补源码校验表](../../experiments/inflora_scaling/extra/sources.json)

训练目录可用时，按下列命令打包。将 pack 改为 verify 可在 CPU 上复查。串行还原包复用原始同档 records 中的训练日志，复查时两份包都需要。补充核验记录和回答归档分别写入 extra/evidence 和 extra/records，旧文件保留原位置。

```bash
python -B -m "$study.extra.records" pack "$tag" --budget 4000
python -B -m "$study.extra.records" pack "$tag" --prefix 2
```

## InfLoRA 每项的即时分

四组各九档。已有完整阶段评测时，复用该任务在该阶段的原始回答。128k、256k 直接读每项结束后导出的权重，其他档按每个投影的已提交历史记录取当时存在的因子，逐一核验，不运行优化器或重新标定。每次只为缺失的即时分生成当前任务的全部开发题，最后一项复用终点评测。补测与跨任务数实验分开计数。

```bash
python -B -m "$study.diagonal.measure" ouro-crg 1000
python -B -m "$study.records" pack ouro-crg --budget 1000
python -B -m "$study.diagonal.records" pack ouro-crg 1000
python -B -m "$study.diagonal.records" verify ouro-crg 1000
```

可用 `--stage 1 2 3 4` 对已提交的部分阶段先做评测。需等该档训练、全部即时分和终点评测完成，且原始训练归档已核验后，才发布这一档的完整即时分记录。复核时将原训练归档与即时评测包一起解至临时目录，重算每项分数，并核验历史模型及最后一项的身份。

## 串行原始 LoRA

仅 Ouro × CRG，按[九次独立训练](../studies/inflora-scaling/sequential-lora.csv)逐次执行。下面以 4k 为例。训练和推理使用同一原生深度 4，使用原始 LoRA 预检。与同档串行 InfLoRA 共用样本、顺序和批划分。没有标定、回放或任务边界处的优化器重置。

```bash
python -B -m "$study.plain.series" 4000
python -B -m "$study.plain.records" pack 4000
python -B -m "$study.plain.records" verify 4000
```

- [runtime.py](../../experiments/inflora_scaling/plain/runtime.py) 给原有训练与核验入口传入串行批次、十个保存位置和独立目录。原内核的 mixed 布尔值控制普通 LoRA 分支，实际取样由绑定的串行计划决定。日志中的优化器阶段始终为 1，任务序号以输出位置 k 为准。manifest 顶层 method 为 sequential_lora，lr 为 0.0003。code.recipe 中的 0.0005 是锁定主实验配置所用的 InfLoRA 参考值。
- 每次只训练一组 rank-8 Q/V 因子。检查全部 AdamW 步数等于累计更新数，确保没有发生任务切换重置。训练按 [sources.json](../../experiments/inflora_scaling/plain/sources.json) 锁定代码和计划。重复执行从已提交记录继续，不沿用其他预算的权重。
- 五档面板在 k=1…10 全评，其余四档前九个阶段只评刚结束的任务，第十个阶段全评。保存 90 个模型，共 54 次全评、36 次单项评测，每遍 147,456 条回答。[records.py](../../experiments/inflora_scaling/plain/records.py) 验证两次原生生成和训练记录，逐一比对五个 k=1 单任务对照的初值、批次、因子、合并投影和逐题输出。保留差异记录，分数不参与筛选。

## 生成曲线与分数表

报告输出到 `docs/motivation/`。[总入口](README.md)和实验方案由作者维护，报告脚本不会覆盖。

先核查 TRACE 的原始回答与空白处理，再用仓库中的清单、归档和核验结果生成报告。study_tables 仅更新结果解读和论文第 4.9 节的带标记表格，加 --check 可只读核对。画图环境需要 Matplotlib。本轮数据已齐，使用 `--final` 强制检查覆盖范围。终点或阶段缺失时不插值，未收齐一组任务的即时分时不对已知子集求均分。

```bash
python -B -m experiments.inflora_scaling.trace_formats --final
python -B -m experiments.inflora_scaling.report --final
python -B -m experiments.inflora_scaling.study_tables
for tag in ouro-crg ouro-trace inkling-crg inkling-trace; do
    python -B -m experiments.inflora_scaling.figure "$tag"
done
```

- [总表](tables/means.csv)按模型、基准、完整预算和阶段 k 去重。36 个完整终点与 50 个阶段共用 5 个终点，共 81 个不同位置。其中 54 个位置也有串行原始 LoRA 对照。
- 每组的 averages.csv 保留实际训练量、步数、监督 token 数及前 k 项、旧任务、新任务、未见任务、全任务的分解。mixed 为混合原始 LoRA，plain 为串行原始 LoRA，inflora 为串行 InfLoRA。差值以百分点计。tasks.csv 逐任务保留原始百分制分数及模型摘要。
- immediate.md 和 immediate.csv 列出每项任务刚学完时和全部任务结束时的得分。变化为最终分减即时分。仅 Ouro × CRG 另有[五档阶段矩阵](task-count/README.md)和 [serial.csv](tables/ouro-crg/serial.csv)，列出每次完整阶段评测。表中的即时均分取对角线，当前均分取当前阶段的前 k 项，最终均分取最后阶段的相同任务。
- [Ouro × CRG 的逐题变化](tables/ouro-crg/changes.csv)由 [paired_answers.py](../../experiments/inflora_scaling/paired_answers.py) 读取已核验的原生回答生成。每次串行训练按题目 ID 配对即时与最终回答，核对回答摘要、ID、题数和两次命中数。both、lost、gained、neither 依次为两次均对、由对变错、由错变对和两次均错的题数。逐项文件包含末项，immediate.md 另列前九项合计。
- lost_invalid 和 lost_length 只统计由对变错的题，分别表示最终回答未通过 [CRG 格式检查](../../looplora/crg_scoring.py) 和生成触达长度上限。这两个子集可以重叠。均不改动原始分数。
- [数据量总览](exposure/README.md)在五张均分图下各放一张分项图。四个组合都生成 `mean-inflora` 和 `tasks-inflora`，Ouro × CRG 另生成 `mean-plain` 和 `tasks-plain`。分项图取 tasks.csv 中各预算的完整任务行（CRG 用 k=10，TRACE 用 k=8），按任务绘制 mixed、对应方法的 immediate 和 final 三列。每列的等权均分对应上图的一条线，图下两行分差取未舍入统计量。
- [任务数总览](task-count/README.md)在 `prefix-extra` 和 `prefix` 的均分图下按预算生成 `prefix-tasks-<预算>`。每张图取 Ouro × CRG 在该档的 mixed、inflora 和 plain 当前分。阶段 k 仅绘制 tasks.csv 中已学的前 k 项，灰色区域内的未见任务不参与均分。串行曲线在 k=i 和 k=10 的值分别对应第 i 项的即时分和最终分。
- exposure 和各方法的单图画逐任务终点成绩。Ouro × CRG 的 [means](figures/ouro-crg/means.png) 并列呈现两种串行方法的即时均分和三种方法的最终均分。横轴为整条轨迹的总预算，左图每个点取十个任务各自结束时的分数。图均输出 PNG、PDF 和 SVG。

## 复核训练日志和逐题回答

一条轨迹的所有评测点通过核验后，可用 records 在 CPU 上打包。pack 先核验推理张量和最终恢复件，随后仅保存训练配置、预检、按步记录、主评和重放的回执、输出及 token 记录。压缩包不含底座、适配器权重、优化器或训练集。verify 在单独的临时目录中重建训练日志和开发集分数，逐字段比对仓库中的 evidence。复查使用同版本软件、分词器、快照配置、锁定的代码与长度表。每个任务需要 dev.jsonl 和 test.jsonl。后者用于核对切分并滤去与开发集重叠的提示，测试集不计分。Ouro × CRG 同时设置 E1_INPUT_ROOT。Ouro × TRACE 还要校验快照中的 modeling_ouro.py。离线核对无需 GPU、模型权重或原始运行目录。

```bash
python -B -m experiments.inflora_scaling.records pack ouro-crg --budget 1000
python -B -m experiments.inflora_scaling.records verify ouro-crg --budget 1000
```

仅 Ouro × CRG 的前缀模型用 --prefix k。每个压缩包对应 [trials.csv](../studies/inflora-scaling/trials.csv) 中的一行。原始运行目录在本机可用时，旧 mixed 对照可直接用 baseline 复核。

已有 mixed 模型的 36 份全任务分数也可只用 CPU 从归档重建。使用对应模型的运行环境分别执行下列命令，代码会逐项检查输出和 controls 表中每一列。

```bash
python -B -m experiments.inflora_scaling.control_records ouro-crg
python -B -m experiments.inflora_scaling.control_records ouro-trace
python -B -m experiments.inflora_scaling.control_records inkling-crg
python -B -m experiments.inflora_scaling.control_records inkling-trace
```

Ouro × CRG 复用[训练凭据](archive/looplora/ouro-crg/report/records.zip)和[原生缓存重评的 token 块](../../experiments/peft_replication/diagnostics/ouro-crg-dynamic/receipts.zip)。[Ouro × TRACE](archive/looplora/replication/report/ouro-trace/records.zip) 与 [Inkling × CRG](archive/looplora/replication/report/inkling-crg/records.zip) 读取原有压缩包中混合训练的部分。[Inkling × TRACE](../../experiments/inflora_scaling/controls/inkling-trace.zip) 单独保存至 256k 的混合训练记录、逐题回答、token 和词表暂存回执。其源清单列的是旧训练总步数，此处只核算至第 16,163 步。原目录中 512k 的未完成部分不打包。

## TRACE 的格式核查

用原生主评和独立重放的压缩包及锁定数据执行 `python -B -m experiments.inflora_scaling.trace_formats`，再运行 report 更新链接。复算只涉及两侧轨迹均已归档的点。--final 检查 TRACE 两组共 18 个不同终点及它们的即时分。format.csv 分别列前 k 项与全任务的原分和复算分，whitespace.csv 列逐项空白、命中与变化计数。[规则与首批检查](notes/README.md)

## 整组离线复核

同一底座与基准的所有配对归档后，在对应模型的软件环境下执行 `python -B -m experiments.inflora_scaling.verify_suite ouro-crg`，其余三组将参数换成对应 tag。无需 GPU。该命令复核原混合对照、逐步核对新增训练的日志，并重判两遍评测。旧 Ouro × CRG 还需 E1_INPUT_ROOT 中的训练切分。原档案含过去延续到 512k 的混合训练日志，此处核对归档和快照摘要，只选取 1k 至 256k 的九个快照判分。

程序在临时目录重新生成逐阶段分数、配对表和 TRACE 空白复算表，逐文件核对分组结果，并比对汇总 CSV 中属于该组的行。缺少任一轨迹或结果过期时停止，不改写已发布文件。混合 LoRA 与串行 InfLoRA 的配对评测每遍在 Ouro × CRG 有 276,480 条回答，Inkling × CRG 有 46,080 条，两个 TRACE 各有 30,294 条。即时分另行核验，复用的回答不作为新增评测。串行原始 LoRA 单独核算。
