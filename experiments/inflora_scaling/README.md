# 静态 InfLoRA 与混合 LoRA 的长程训练实验

[结果与逐项分数](report/README.md) · [实验方案、两条横轴与配对清单](../../docs/studies/inflora-scaling/README.md) · [旧曲线归档](../../docs/studies/inflora-scaling/archive.md)

本目录独立于主实验。运行目录由 INF_ROOT 指定，按方法、底座、基准、完整暴露量或任务前缀分开。模型和数据沿用[已核验的原生环境](../peft_replication/README.md#输入与环境)。设置 REP_DATA、LOOPLORA_OURO_SNAPSHOT、INKLING_SNAPSHOT 与 REP_CACHE。复核原始 Ouro CRG 开发题时同时设置 E1_INPUT_ROOT。每个训练或生成进程只使用指定的一张卡。

在仓库根目录先做 CPU 核对。protocol 读取主实验正式配置，锁定静态方法与数据预算。prefix 检查 128k、256k 的样本顺序、批宽直方图和训练量。extra.schedule 对补充的 4k、16k、64k 做同样核对，另检查逐任务的 ID 摘要。

```bash
python -m experiments.inflora_scaling.protocol
python -m experiments.inflora_scaling.prefix
python -m experiments.inflora_scaling.workload
python -m experiments.inflora_scaling.extra.schedule
```

## 原生训练

使用 Python 3.11、PyTorch 2.14.0+cu130、Ouro Transformers 4.57.6 或 Inkling Transformers 5.25.1。切换模型时切换对应的环境。沿用已验证的快照、无损冻结权重存储和 TRACE 的 Inkling 词表暂存。原生上下文上限 2,048。Ouro 的每个前向最多 8,192 个补齐位置，CRG 的初始有效批含 15、16 或 17 行，保持原单次前向。Inkling 每个前向最多 2,080 个补齐位置，CRG 至多 16 行，TRACE 至多 8 行。按有效批总监督 token 数归一后再累积梯度。

每套模型与基准先做两次独立预检。每条命令在新进程执行，同一张卡串行。预检训练的结果不用于正式训练。检查包括真实模型的梯度、任务内 AdamW 恢复、InfLoRA 任务切换、零初始化与历史因子保护、长上下文及独立权重合并。LoRA 预检使用仅前三任务的实际混合批。长输入探针用到最长输入及最长答案，不覆盖所有可能的微批组合。预检后固定源码与依赖摘要。

```bash
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=4
export OMP_NUM_THREADS=3 MKL_NUM_THREADS=3 CUBLAS_WORKSPACE_CONFIG=:4096:8
export PYTORCH_ALLOC_CONF=expandable_segments:True HF_HUB_OFFLINE=1
export INF_ROOT=/path/to/new-run
study=experiments.inflora_scaling
tag=ouro-crg
python -B -m "$study.preflight" "$tag" --method inflora
python -B -m "$study.preflight" "$tag" --method lora
python -B -m "$study.train" "$tag" --budget 128000
python -B -m "$study.train" "$tag" --prefix 2
```

四个 tag 分别为 ouro-crg、ouro-trace、inkling-crg、inkling-trace。第一条训练命令按 [budgets.csv](../../docs/studies/inflora-scaling/budgets.csv) 中的九档总预算分别执行。第二条按 [prefixes.csv](../../docs/studies/inflora-scaling/prefixes.csv) 中 reused 为 0 的每个不同 k 执行一次，CRG 为 1 至 9，TRACE 为 1 至 7。同时生成 128k 和 256k 的两个匹配快照。

- InfLoRA 的恢复件包含已合并的历史因子、DualGPM 基底、未完成任务的固定输入和可训练输出、优化器、随机数状态与标定记录。每 128 步及所有阶段末原子提交。训练内核不调用 Fisher。每次标定时单独核对每层的非补齐循环输入总数、方向正交性、历史投影以及更新后的能量覆盖率。
- 普通 LoRA 在每条轨迹内只创建一次 AdamW。原计划保存 128k 匹配点后继续，既不重新初始化也不重复计入这段训练量。补充计划独立初始化。日志中的 k 是固定任务集合大小，优化器阶段一直是 1。
- 重复执行相同命令时，只从最后一次提交的恢复件继续。可用 --stop 指定一次主动暂停的全局步数。模型快照仅含推理用的低秩因子。每次评测使用独立进程重新加载底座，不读取下一阶段的参数或优化器。

## 完整运行与独立核验

在每个预检通过的环境内，series 将训练、主评、独立重放和 CPU 核算放在独立进程。单卡一次运行一个命令。例如在 CRG 上，以下命令分别覆盖一条含十个评测点的串行轨迹，以及仅混合前两项的两个配对点。

```bash
python -B -m "$study.series" ouro-crg --budget 128000
python -B -m "$study.series" ouro-crg --prefix 2
```

已有训练用 --mode evaluate 重用检查点。可在另一张空闲卡上用 --mode cut --only 128000 2 核验并评测已写入的第二阶段。--mode train 单独训练并核对全部恢复状态。重放采用裸投影上的独立 FP32 重建，在生成前先比对全部合并 Q/V 权重的摘要。两个进程分别从原生生成重新取 token 对照，每题使用固定的批次和长度上限。主评和重放都检查样本 ID、token、文本、EOS、分数与源检查点。评测任务不会向训练进程传入模型、生成结果或随机状态。

- [preflight](preflight/) 保存八份预检记录。Inkling 的初版试跑连续两次载入模型，在第二次加载时超出显存。正式入口中预检和每次模型加载均使用新进程。重新运行验收后，四个 InfLoRA 和四个 LoRA 预检全部通过。
- [baseline.py](baseline.py) 在原来的原生 REP_ROOT 上逐题核对 [controls](controls/) 的 36 个全任务混合快照。Ouro × CRG 同时需要原始 SCALE_RUN、SCALE_STORE 和原生 dynamic_full 重评记录。四组共 76,374 题，旧串行分数不进入新表。
- [ledger.py](ledger.py) 按已提交的日志逐步检查样本、监督 token、微批、任务边界、激活覆盖和历史不变性。--final 同时核对最后恢复件。核算环境沿用生成所用的 Transformers 版本。
- [audit.py](audit.py) 对两份原始输出独立重判，校验全部题目与生成摘要，将合格的逐任务记录写入 evidence。审计不读未提交的训练状态。每个阶段的预算字段表示完整序列预算，实际工作量使用 examples、step 和 tokens。

```bash
python -B -m "$study.baseline" "$tag"
python -B -m "$study.ledger" "$tag" --budget 128000 --final
python -B -m "$study.audit" "$tag" --budget 128000
python -B -m "$study.audit" "$tag" --prefix 2
python -B -m pytest -q tests/test_inflora.py experiments/inflora_scaling
```

## 补充 4k、16k、64k 的任务数曲线

先完成每一组对应三档原始 InfLoRA 训练及终点评测。保留原始 INF_ROOT 的提交日志、恢复件、模型和核验记录。切换到每组的模型环境，在 CPU 上做以下检查。示例以 Ouro × CRG 为例。第二条命令使用已完整导出阶段权重的 128k 作为交叉检查。

```bash
python -B -m "$study.extra.recover" build "$tag"
python -B -m "$study.extra.recover" compare "$tag" 128000
```

四组均还原完后执行 `python -B -m "$study.extra.recover" index`，核对 [96 份还原记录](extra/recovered.csv)。还原仅将各投影当时已有的增量写至 recovered。对照[各阶段清单](../../docs/studies/inflora-scaling/prefixes-extra.csv)，按下列方式运行。每条命令使用一张空闲卡。原有的 128k、256k 任务仍走原入口。

```bash
python -B -m "$study.extra.series" "$tag" --budget 4000
python -B -m "$study.extra.series" "$tag" --prefix 2
```

第一条将 4000 分别换成 4000、16000、64000，只做串行中间阶段的原生主评、重放和核验。第二条按 [32 条新混合训练](../../docs/studies/inflora-scaling/trials-extra.csv)的 tag 和 prefix 各运行一次，CRG 为 1 到 9，TRACE 为 1 到 7。每个 k 在 extra-lora 下从底座开始一次训练，沿途保存三档快照并逐一评测。两个入口均跳过已评的全任务终点。子进程只替换训练计划、输出位置和取权重的入口，复用原训练步、合并、解码、计分及复核逻辑。[增补源码校验表](extra/sources.json)

训练目录可用时，按下列命令打包。将 pack 改为 verify 可在 CPU 上复查。串行还原包复用原始同档 records 中的训练日志，复查时两份包都需要。补充核验记录和回答归档分别写入 extra/evidence 和 extra/records，旧文件保留原位置。

```bash
python -B -m "$study.extra.records" pack "$tag" --budget 4000
python -B -m "$study.extra.records" pack "$tag" --prefix 2
```

## 生成曲线与分数表

可只用仓库中的清单、controls 和两处 evidence 在 CPU 上重新生成。画图环境需要 Matplotlib。四组结果各自位于 [report](report/README.md) 下的同名子目录。运行过程中只发布两侧均已核验的配对，等待中的点保留为空。最后再以 --final 检查 196 对是否齐全。

```bash
python -B -m experiments.inflora_scaling.report
for tag in ouro-crg ouro-trace inkling-crg inkling-trace; do
    python -B -m experiments.inflora_scaling.figure "$tag"
done
```

- averages.csv 的每行为一对模型，以完整预算 budget 和已学任务数 k 为键。examples 为实际暴露量。seen、old、new、future、all 分别对应前 k 项、前 k−1 项、第 k 项、未见项及全部任务。空集合不计分。tasks.csv 保留完整开发集上的逐项结果和两份检查点的摘要。
- serial.md 和 serial.csv 列出 4k、16k、64k、128k、256k 的串行阶段。每个阶段通过核验后即可查看，包括尚未拿到对应 mixed 成绩的阶段。Markdown 表中每行是一项任务，每列是一次阶段评测。CSV 每行是一个阶段，任务名为列名，seen_mean 与 all_mean 分别是已见和全部任务均分。未配对的阶段不进 averages.csv、tasks.csv 或配对图。
- A 取已学任务数等于任务总数的行，B 取上述五档的全部阶段。A 的两张逐任务图分别输出 mixed、inflora，合并版为 exposure。B 用 prefix-extra 展示 4k、16k、64k，用 prefix 展示 128k、256k，纵轴均为已见任务均分。每类图至少有两个配对点才生成，增补图还需至少一个中间阶段。输出 PNG、PDF 和 SVG，不跨缺失点连线。

## 复核训练日志和逐题回答

一条轨迹的所有评测点通过核验后，可用 records 在 CPU 上打包。pack 先核验推理张量和最终恢复件，随后仅保存训练配置、预检、按步记录、主评和重放的回执、输出及 token 记录。压缩包不含底座、适配器权重、优化器或训练集。verify 在单独的临时目录中重建训练日志和开发集分数，逐字段比对仓库中的 evidence。复查使用同版本软件、分词器、快照配置、锁定的代码与长度表。每个任务需要 dev.jsonl 和 test.jsonl。后者用于核对切分并滤去与开发集重叠的提示，测试集不计分。Ouro × CRG 同时设置 E1_INPUT_ROOT。Ouro × TRACE 还要校验快照中的 modeling_ouro.py。离线核对无需 GPU、模型权重或原始运行目录。

```bash
python -B -m experiments.inflora_scaling.records pack ouro-crg --budget 1000
python -B -m experiments.inflora_scaling.records verify ouro-crg --budget 1000
```

前缀模型用 --prefix k。每个压缩包对应 [trials.csv](../../docs/studies/inflora-scaling/trials.csv) 中的一行。原始运行目录在本机可用时，旧 mixed 对照可直接用 baseline 复核。

已有 mixed 模型的 36 份全任务分数也可只用 CPU 从归档重建。使用对应模型的运行环境分别执行下列命令，代码会逐项检查输出和 controls 表中每一列。

```bash
python -B -m experiments.inflora_scaling.control_records ouro-crg
python -B -m experiments.inflora_scaling.control_records ouro-trace
python -B -m experiments.inflora_scaling.control_records inkling-crg
python -B -m experiments.inflora_scaling.control_records inkling-trace
```

Ouro × CRG 复用[训练凭据](../ouro_peft_scaling/report/records.zip)和[原生缓存重评的 token 块](../peft_replication/diagnostics/ouro-crg-dynamic/receipts.zip)。[Ouro × TRACE](../peft_replication/report/ouro-trace/records.zip) 与 [Inkling × CRG](../peft_replication/report/inkling-crg/records.zip) 读取原有压缩包中混合训练的部分。[Inkling × TRACE](controls/inkling-trace.zip) 单独保存至 256k 的混合训练记录、逐题回答、token 和词表暂存回执。其源清单列的是旧训练总步数，此处只核算至第 16,163 步。原目录中 512k 的未完成部分不打包。

## TRACE 的格式核查

用原生主评和独立重放的压缩包及锁定数据执行 `python -B -m experiments.inflora_scaling.trace_formats`，再运行 report 更新链接。复算只涉及两侧轨迹均已归档的点。--final 检查 TRACE 两组共 88 个不同终点。format.csv 分别列前 k 项与全任务的原分和复算分，whitespace.csv 列逐项空白、命中与变化计数。[规则与首批检查](../../docs/studies/inflora-scaling/README.md#进度和评分核查)

## 整组离线复核

同一底座与基准的所有配对归档后，在对应模型的软件环境下执行 `python -B -m experiments.inflora_scaling.verify_suite ouro-crg`，其余三组将参数换成对应 tag。无需 GPU。该命令复核原混合对照、逐步核对新增训练的日志，并重判两遍评测。旧 Ouro × CRG 还需 E1_INPUT_ROOT 中的训练切分。原档案含过去延续到 512k 的混合训练日志，此处核对归档和快照摘要，只选取 1k 至 256k 的九个快照判分。

程序在临时目录重新生成逐阶段分数、配对表和 TRACE 空白复算表，逐文件核对分组结果，并比对汇总 CSV 中属于该组的行。缺少任一轨迹或结果过期时停止，不改写已发布文件。CRG 每组 54 对、每遍 276,480 条回答，TRACE 每组 44 对、每遍 148,104 条回答，均含两种方法。
