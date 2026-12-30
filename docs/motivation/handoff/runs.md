# 训练状态与续接

[换机接手](README.md) · [环境与内网拉取](environment.md) · [完整命令](../reproduce.md) · [计划与证据索引](../../studies/inflora-scaling/README.md)

**先分清交付物。** Git 中的 `evidence` 是已核验的逐任务分数与身份摘要，`records/*.zip` 包含训练日志、原始回答、生成 token 和回执。推理要用 `models/*.pt` 或旧实验的 `factors/`。要恢复优化器，还要拿到对应的 `resume/`、提交日志、运行清单和预检回执。单独一个 ZIP、一个推理权重或一张分数表都无法续训。

## 源机位置

下表路径相对于源机的 `/root/cl-in-looplm/`，以 `/tmp/` 开头的路径除外。接收端只从源机读取指定文件。不要复制整个家目录、临时脚本环境或 GPU 调度队列。

| 来源 | 在本次研究中的作用 | 迁移组 |
| --- | --- | --- |
| `motivation-handoff-b861352/audit.tar.gz` | 完整切分、两套模型配置、分词器和模型代码 | audit |
| `inflora-20261222/` | InfLoRA、两套前缀混合、串行原始 LoRA、阶段恢复、单项即时评测和八份预检 | series |
| `motivation-handoff-b861352/scale-run/` | 已保存原 `/tmp/looplora-scaling-512k-20261216/run` 的训练日志、评测和连续性凭据 | mixed |
| `scaling-checkpoints-512k-20261216/{factors,resume}/mixed/` | Ouro × CRG 的原始混合 LoRA | mixed |
| `replication-ouro-native-20261218/` | Ouro × TRACE 原生混合 LoRA 和 Ouro × CRG 的 dynamic_full 重评 | mixed |
| `replication-20261217/` | 两组 Inkling 混合训练、评测、依赖记录和词表暂存日志。此处的旧 Ouro × TRACE 为去补齐实现 | mixed 只取 Inkling 所需文件 |
| `/tmp/looplora-cf-20261215/Ouro-1.4B/` | Ouro 底座，临时盘 | ouro |
| `replication-20261217/inkling/` 和 `inkling-cache/` | Inkling 原始底座和无损缓存 | inkling 和 cache |

脚本以本次快照的 SHA-256 校验清单。series 为 23,410 个文件，mixed 为 6,293 个文件，cache 为 2 个文件。若源机后来改变原件，先确认差异，不覆盖旧清单。Git 中的报告和离线归档不依赖这几组训练文件。内网副本应保存在 Git 工作树外。

## 核对迁入的原件

沿用[环境页](environment.md)的变量，已取得 audit 和两套 Python。第一段用[只读核验脚本](../../../experiments/inflora_scaling/handoff/verify_series.py)从迁入的 series 逐项检查训练、导出模型、恢复件、主评和独立重放。脚本在新分支，导入的实验代码来自固定版本。无需底座权重和显卡。

```bash
bash "$PULL" "$SRC" "$DATA" series
export INF_ROOT="$DATA/series/inflora-20261222"
cd "$WORK/reference"
export CUDA_VISIBLE_DEVICES=''
for tag in ouro-crg ouro-trace inkling-crg inkling-trace; do
    py="$OURO_PY"
    if [[ "$tag" == inkling-* ]]; then py="$INK_PY"; fi
    PYTHONPATH="$PWD" "$py" -B "$REPO/experiments/inflora_scaling/handoff/verify_series.py" "$tag"
done
```

四组的 `training_runs` 应依次为 36、9、9、9，`evidence` 为 117、18、18、18，合计 171 份现行逐项证据。即时成绩 `immediate` 共 414 项。只需排查某一次运行时，可单独使用以下命令。

```bash
"$OURO_PY" -B -m "$STUDY.ledger" ouro-crg --budget 128000 --final
"$INK_PY" -B -m "$STUDY.ledger" inkling-trace --budget 256000 --final
"$OURO_PY" -B -m "$STUDY.ledger" ouro-crg --prefix 2 --final
"$OURO_PY" -B -m "$STUDY.extra.series" ouro-crg --prefix 2 --op validate
"$OURO_PY" -B -m "$STUDY.extra.series" ouro-crg --budget 4000 --op validate
"$OURO_PY" -B -m "$STUDY.plain.series" 4000 --op validate
```

若已切换到[完整底座](environment.md#底座与缓存)，可另取 `mixed`，用迁入的全任务混合权重和回答重建 controls。以下命令会写当前副本的 CSV，只在 `reference` 运行。最终与固定提交逐字节比较。

```bash
bash "$PULL" "$SRC" "$DATA" mixed
export SCALE_RUN="$DATA/mixed/motivation-handoff-b861352/scale-run"
export SCALE_STORE="$DATA/mixed/scaling-checkpoints-512k-20261216"
export OURO_REP="$DATA/mixed/replication-ouro-native-20261218"
export INK_REP="$DATA/mixed/replication-20261217"
cd "$WORK/reference"
test -f "$OURO_REP/native-ouro.json"
for py in "$OURO_PY" "$INK_PY"; do
    "$py" -c 'import platform; assert platform.python_version() == "3.11.18", platform.python_version()'
done
for tag in ouro-crg ouro-trace inkling-crg inkling-trace; do
    py="$OURO_PY"
    export REP_ROOT="$OURO_REP"
    if [[ "$tag" == inkling-* ]]; then py="$INK_PY"; export REP_ROOT="$INK_REP"; fi
    "$py" -B -m "$STUDY.baseline" "$tag"
    result="experiments/inflora_scaling/controls/$tag.csv"
    git -C "$REPO" show "$REF:$result" | cmp - "$result"
done
unset REP_ROOT
```

每个 CRG 组合核对 23,040 条混合回答，每个 TRACE 组合 15,147 条，共 76,374 条。只重判 Git 中的归档时用 `control_records`，无需迁移这些混合训练目录。

## 目录与运行边界

| `INF_ROOT` 下的目录 | 身份与输出 |
| --- | --- |
| `inflora/<tag>/<预算整数>/` | 4 × 9 次独立串行训练。128000 和 256000 导出全部阶段，其他预算直接导出终点 |
| `prefix-lora/ouro-crg/<两位k>/` | k=01…09，每个 k 一条混合训练，沿途取 128k 和 256k 对应位置 |
| `extra-lora/ouro-crg/<两位k>/` | 另一套独立的 9 条混合训练，每条取 4k、16k 和 64k 对应位置 |
| `recovered/<tag>/<预算整数>/` | 从各 Q/V 投影的有序历史中恢复的中间推理因子，无新增训练 |
| `diagonal/<tag>/<预算整数>/` | 各任务刚学完的阶段证明、权重及单项主评与重放。最后一项取原终点 |
| `sequential_lora/ouro-crg/<预算整数>/` | 9 次独立的串行原始 LoRA，每次保留十个阶段。日志中优化器阶段恒为 1，读任务序号用 k |
| `preflight/<tag>/{inflora,lora}.json` | 运行清单绑定的两份预检。lora 供原始 LoRA 和前缀混合共用 |

现行 36 + 9 + 9 + 9 = 63 条训练轨迹均已到达计划末步，另有 4 条复用的全任务混合轨迹。短预算恢复件和即时评测不单算训练。原始 128k、256k 的训练导出范围见 [protocol.stages](../../../experiments/inflora_scaling/protocol.py)，正式报告取值范围见 [scope.stages](../../../experiments/inflora_scaling/scope.py)。两者各有用途。

## 暂停前保留了什么

以下只记另外三组在 `k < T` 时已留存的完整阶段评测证据。按 [长预算证据](../../../experiments/inflora_scaling/evidence/)、[短预算证据](../../../experiments/inflora_scaling/extra/evidence/) 和[收缩前的配对表](https://github.com/ivowang/LoopLoRA/blob/5c3404050031273392415bd617c2aa957e209846/experiments/inflora_scaling/report/means.csv)核对。表中数字是任务前缀长度 k。空缺只表示缺整阶段的证据，单任务即时分另计。

| 组合 | 完整预算 | InfLoRA 已全评的 k | 对应 mixed 已全评的 k | 双方已配对的位置数 |
| --- | --- | --- | --- | ---: |
| Ouro × TRACE | 4k / 16k / 64k | 1–7 / 1–6 / 无 | 各 1–2 | 4 |
| Ouro × TRACE | 128k / 256k | 各 1–7 | 各 1–2 | 4 |
| Inkling × CRG | 4k / 16k / 64k | 1–7 / 无 / 无 | 无 | 0 |
| Inkling × CRG | 128k / 256k | 各 1–9 | 各 1–4 | 8 |
| Inkling × TRACE | 4k / 16k / 64k | 无 | 无 | 0 |
| Inkling × TRACE | 128k / 256k | 无 | 各 1 | 0 |

这 16 个配对位置不进入当前 81 个位置。series 仍保留对应的 7 条长预算和 2 条短预算前缀混合训练，均已到各自计划末步。未成对的评测、单项即时分和已导出的推理因子不能直接算成一对。当前报告只对 Ouro × CRG 做任务数对比。

**重新打包时的已知差异。** 这次从迁入原件重建了现行证据。Ouro × TRACE 和 Inkling × CRG 各自的 128k、256k 原始 ZIP 还带有早期中间阶段的全评文件。按现行范围重打这四个 ZIP 时只保留终点评测，全部共有成员逐字节一致。四组现行成绩表和两页总览也逐字节一致。保留 Git 原包，勿以精简包替换。

## 全任务 mixed 的最后保存位置

报告内最后一档统一为 256k。下面的最后保存位置来自源机训练日志及恢复件。Ouro × CRG 的根目录为 `$SCALE_STORE`。另外三组以 `$REP_ROOT/training/<tag>/mixed` 为根，按照上面的对应关系选择 `OURO_REP` 或 `INK_REP`。

| 组合 | 256k 步数 | 256k 推理因子 | 最后保存的暴露量 / 步数 | 最后恢复件 |
| --- | ---: | --- | --- | --- |
| Ouro × CRG | 16,000 | `factors/mixed/16000.pt` | 512,000 / 32,000 | `resume/mixed/32000.pt` |
| Ouro × TRACE | 16,163 | `models/256000.pt` | 512,000 / 32,292 | `resume/032292.pt` |
| Inkling × CRG | 16,000 | `models/256000.pt` | 512,000 / 32,000 | `resume/032000.pt` |
| Inkling × TRACE | 16,163 | `models/256000.pt` | 334,667 / 21,120 | `resume/021120.pt` |

注意三种命名。Ouro × CRG 的混合因子按步数存放，另外三组全任务 mixed 的 `models/` 按暴露量存放，`INF_ROOT` 内新训练的 `models/` 和 `resume/` 均按六位步数存放。

**历史未完成项。** Inkling × TRACE 的旧 mixed 原计划到 32,292 步，当前没有 512k 导出。第 21,120 步已核对训练签名、记录摘要和恢复件，足够覆盖本轮的九档。旧串行 LoopLoRA 的 512k 属于[归档线](../archive/README.md)，本次没有搬运那批串行权重。

若日后明确恢复这条 mixed 原轨迹，先复制整套 `$INK_REP` 到新的可写目录，导出 `REP_ROOT` 指向该副本，准备完整的 Inkling 底座与缓存，然后 `cd "$WORK/reference"`。沿用下方[单卡环境示例](#独立复跑原实验)的三行环境变量，必须导出 `CUDA_DEVICE_ORDER=PCI_BUS_ID`、`CUBLAS_WORKSPACE_CONFIG=:4096:8`，并将 `CUDA_VISIBLE_DEVICES` 从离线核验时的空值改成一张已分配卡的 PCI 序号。[原生 Inkling 入口](../../../experiments/peft_replication/inkling.py)为 `"$INK_PY" -B -m experiments.peft_replication.inkling inkling-trace mixed`，会接着已提交步数训练。当前交接无需执行这条训练命令。

## 恢复同一条轨迹

以下适用于 `INF_ROOT` 管理的训练。离线核验保持显卡不可见。实际恢复训练和生成时，使用完整快照和下方[单卡环境示例](#独立复跑原实验)的环境变量。

1. 保留迁入原件作只读参照。要写入时在独立副本内设置 `INF_ROOT`。复制整条轨迹及其原始 `preflight/<tag>/`，连同对应版本的代码、计划与证据。若复制整个 series，使用 `cp -a` 或写时复制，避免可写硬链接。
2. 以 `latest.json` 的 step 和 record 摘要定位 `records/<六位步数>.json`。核对 `manifest.json`、`resume/<六位步数>.pt` 及已导出模型。主入口 `ledger` 去掉 `--final` 可查未完成轨迹的日志和已导出模型，原前缀混合用 `--prefix`。短预算的前缀混合与串行原始 LoRA 分别用 `extra.series` 和 `plain.series`。两者的 `--op validate` 要求整条完成，中途恢复用 `--op train`。
3. 确认仍是同一任务计划、同一源码和预检身份，再执行原命令。训练按最近已提交状态恢复。串行 InfLoRA 和原前缀训练可通过 `train --stop <全局步数>` 主动暂停。原任务已经到末步时训练会直接返回。改预算、改任务集合或改源码后，旧 `resume` 不再代表同一条轨迹。
4. 只缺评测时，原入口有 `series --mode evaluate` 和 `--mode cut --only <预算> <k>`。主评与独立重放必须来自同一模型，保持合并后投影、样本 ID、token、文本、EOS 和分数检查。已有即时成绩优先从同轨迹记录读取。

## 独立复跑原实验

这一步才需要 GPU。先设置好 `REP_DATA`、`E1_INPUT_ROOT` 并切换到[带权重的完整快照](environment.md#底座与缓存)。`audit/models` 仅有配置、分词器和模型代码。**更换 `INF_ROOT` 只隔离运行状态。** [audit.py](../../../experiments/inflora_scaling/audit.py) 还会核对仓库内的预检哈希和已发表证据。新预检含耗时与设备，不能和另一轮的证据混用。下面在工作树外解出一份没有旧输出的固定源码，保留原先的 mixed 对照、数据计划、源码锁和 `decoder.json`。

```bash
export FRESH="$WORK/reproduction"
export INF_ROOT="$WORK/reproduction-runs"
mkdir "$FRESH" "$INF_ROOT"
paths=(.)
for item in evidence records diagonal/evidence diagonal/records extra/evidence extra/records extra/recovered.csv plain/evidence plain/records preflight/ouro-crg preflight/ouro-trace preflight/inkling-crg preflight/inkling-trace; do
    paths+=(":(exclude)experiments/inflora_scaling/$item")
done
for item in tables exposure task-count figures; do
    paths+=(":(exclude)docs/motivation/$item")
done
git -C "$REPO" archive "$REF" -- "${paths[@]}" | tar -xf - -C "$FRESH"
cd "$FRESH"
test -f experiments/inflora_scaling/preflight/decoder.json
test ! -e experiments/inflora_scaling/evidence
```

原实验使用 RTX 5090，每个进程只暴露一张卡。源机后期仅分配 6、7。新机先确认本机调度和空闲状态。冻结的 [device()](../../../experiments/inflora_scaling/protocol.py) 只接受 PCI 顺序中单个编号 4–7，series 还用 `nvidia-smi` 检查占用。以下用 6 作例子。若新机只有别的可见编号，直接跑这份冻结入口会被拒绝。不要在已发布副本内改编号检查或伪造预检哈希。

```bash
cd "$FRESH"
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=6
export CUBLAS_WORKSPACE_CONFIG=:4096:8 PYTORCH_ALLOC_CONF=expandable_segments:True
export OMP_NUM_THREADS=3 MKL_NUM_THREADS=3 HF_HUB_OFFLINE=1
tag=ouro-crg
py="$OURO_PY"
for method in inflora lora; do
    "$py" -B -m "$STUDY.preflight" "$tag" --method "$method"
    mkdir -p "experiments/inflora_scaling/preflight/$tag"
    cp "$INF_ROOT/preflight/$tag/$method.json" "experiments/inflora_scaling/preflight/$tag/"
done
"$py" -B -m "$STUDY.series" "$tag" --budget 1000
"$py" -B -m "$STUDY.records" pack "$tag" --budget 1000
"$py" -B -m "$STUDY.diagonal.measure" "$tag" 1000
"$py" -B -m "$STUDY.diagonal.records" pack "$tag" 1000
```

此例复跑一个实际的 1k 点。此时可查 `experiments/inflora_scaling/evidence/ouro-crg/inflora-1000-10.json` 和 `diagonal/evidence/ouro-crg/1000.json`。`report` 依赖下文第 3 步的 `extra/recovered.csv`，单点完成时还不能汇总整套报告。

另一个模型切换为 `INK_PY`，每个 tag 各做一次两种预检。预检已有回执时只检查旧回执。保持原生实现、上下文上限 2,048、末轮监督、按有效批监督 token 归一。Ouro 为补齐 SDPA 和 dynamic_full，Inkling 为 eager、grouped_mm、原生循环及 TRACE 冻结词表暂存。不要沿用早期 PackedOuro 或主实验的 vLLM 评测。

完整复跑的依赖顺序如下，各项命令及参数见[复现手册](../reproduce.md)。

1. 先复核四组全任务 mixed。固定任务数按 [budgets.csv](../../studies/inflora-scaling/budgets.csv) 独立运行各档 `series --budget` 和 `records pack`。不要将不同预算串成一次顺序训练。
2. 对 Ouro × CRG 的 k=1…9 用 `series --prefix` 和 `records pack --prefix` 处理长预算，另用 `extra.series --prefix` 和 `extra.records pack --prefix` 处理三档短预算。k=10 复用全任务对照。`extra.series` 的参数仍接受四个 tag，现行范围只对 `ouro-crg` 启动这些 GPU 命令。
3. 原有恢复索引覆盖四组。若要从空副本重建完整索引，先完成各组 4k、16k、64k 的终点归档，在对应环境逐组执行 `extra.recover build <tag>`，再运行一次 `extra.recover index`。这是 CPU 恢复和登记，无新的训练或评测。只对 Ouro × CRG 的三档执行 `extra.series --budget` 和 `extra.records pack --budget`。
4. 逐档做 `diagonal.measure` 和 `diagonal.records pack`。已有完整阶段回答会复用。Ouro × CRG 的五档先完成对应阶段全评。串行原始 LoRA 用 `plain.series` 与 `plain.records pack`，五档在打包前还要备齐对应 k=1 混合归档，以核验首任务。
5. 全部完成后先运行 `trace_formats --final`，再运行 `report --final` 和四组 `verify_suite`。完整页面还需要[逐组运行 figure](../reproduce.md#生成曲线与分数表)。对照未舍入 CSV、协议和逐题记录。独立重训的计时、设备与签名会变化，不能把新回执拼回历史轨迹。现行结果和派生页面保留在原提交。
