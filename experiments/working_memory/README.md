# Working Memory · seed 11

[方法](../../docs/studies/working-memory/method.md) · [实验设置与预算](../../docs/studies/working-memory/README.md) · [原基线](../../docs/README.md#主结果与阶段矩阵) · [12 张完整矩阵](report/overview.md) · [同模式配对](report/matched.csv) · [Ouro 复测](report/ouro-eager/README.md) · [逐格得分](report/cells.csv) · [训练记录](report/results.csv)

## 仅用仓库中的记录复核

从仓库根目录执行 `python -m experiments.working_memory.archive`。该命令只用标准库和仓库内的指标函数，核对 12 条轨迹、训练日志的步数、全部 984 个单元格及 8 组同模式分差。对 4 条 Ouro 复测，将每个检查点的摘要与原始基线归档对照。合并后权重和阶段日志仅检查摘要格式，其内容由读取原始数据的复测程序核实。无需 GPU、模型或原始预测。逐题重评分另见下文的[正式结果复核](#正式结果复核)。

## 代码和数据

`looplora/memory/controller.py` 实现冻结键、逐 token 递推、历史二阶矩和每步投影。`runtime.py` 在两个底座的原生循环边界挂接训练前向。`vllm.py` 从单进程的实际请求布局分发控制量。历史低秩基线及推理权重合并复用原代码。

`protocol.py` 从已发布的相同底座和任务流读取配置。`native_recipe.method` 是复用基础训练和解码设置的模板键。是否训练 Q/V 由 `arm` 和 `qv` 记录，独立方法 `wm` 的 `qv` 为空。`features.py` 产生对齐截断后实际输入的键。`train.py` 在训练任务内读训练键，InfLoRA 另读当期标定键。`evaluate.py` 仅在生成时读评测键。每阶段的记录与权重 SHA-256 一起写入。每次评测的预测、路由计数和分数均保留在数据盘。

## 复现

在仓库根目录运行。环境与数据沿用 [TRACE 末轮监督实验](../trace-native-ce-seed11/README.md)和 [Inkling 单卡无损存储](../trace-native-ce-seed11/report/efficiency.md)。Ouro 的 vLLM 为 0.18.0，Inkling 为 0.35.0。两套模型都使用单进程 eager 模式。运行前须有本机已校验的数据清单、模型快照和 Inkling 存储预检文件。固定 GPU 0–3，同一卡同一时刻只运行一个工作进程。可用 `LOOPLORA_MEMORY_ROOT` 另设空输出目录，默认 `/data0/ziyi/looplora/working-memory-seed11`。

```bash
py=/root/miniconda3/envs/sea/bin/python
"$py" -m pytest -q tests/test_working_memory.py tests/test_memory_*.py
"$py" -m experiments.working_memory.runner queue --dev
"$py" -m experiments.working_memory.runner queue
```

预检使用独立目录。每组在前两项任务各取 32 条训练和至多 8 条标定样本，训练一轮。每任务评测 6 个开发提示，每题最多生成 12 个 token。另用开发集上的确定性干预对照 HF 与 vLLM 的首 token 和第二 token，验证跨轮控制的生效位置。正式训练从头开始，前后两套检查点不互用。重启相同命令从上一个已完成阶段、或已有的完整任务评分继续。

正式实验启动时，在另一个终端启动单次日志进程。它只读取标量，不上传原始输入、答案、预测文本或权重。全部正式任务结束后退出。

```bash
CUDA_VISIBLE_DEVICES="" /root/.cache/looplora/swanlab-venv/bin/python -m experiments.working_memory.tracking
```

`<模型>/<基准>/features/` 保存冻结键。每个 `<模型>/<基准>/<配置>/` 内的 `stage-N.pt` 和 `stage-N.json` 是可恢复的阶段状态与训练统计，`evaluation/stage-N.json` 保存该行分数和对应的训练、推理代码摘要，`predictions/stage-N/` 保留逐题输出。历史状态 $C,S,c$ 不进入推理路径。配置目录为 `wm`、`wm-lora` 和 `wm-inflora`。

## 独立审查与预检

[四套跨引擎数值对照](report/preflight.md) · [各检查点摘要](report/preflight.json)

三位独立审查者分别检查了训练和投影、生成路径、实验协议。预检前加入了以下核验。

- 训练时按历史基线逐阶段核对每轮答案 token、总填充量、优化步数和 InfLoRA 两次标定 token 数及阈值。每阶段在 HF 侧合并 Q/V，记录实际矩阵的字节摘要，加载到单卡 vLLM 后逐投影比较。
- 相同提示的多个请求各有独立槽位。路由要覆盖每个请求的末提示位置，不能由另一个请求的生成位置抵消漏写。未完成阶段重启时保留异常记录，从上一个已完成阶段恢复。重新使用预检结果前核验代码、数据和阶段摘要。
- 开发集诊断每个底座、基准使用 8 个提示。HF 和 vLLM 使用相同的零控制与固定随机非零控制。每种条件首 token 的 top-1 一致率至少为 50%，vLLM 选择落入 HF 前 10 的比例至少为 87.5%。对首 token 相同的前缀，要求不少于 2 条可比较的缓存续写，第二个 token 落入 HF 全前缀重算前 10 的比例至少为 80%。
- 在 Inkling CRG 上，HF 原始与干预后的首 token 均相同，前 10 名排序在所有 8 个提示上变化。因而从检查首个贪心选择是否改变，改为比较控制量引起的排序变化。将每条提示的前 10 个候选按名次倒数赋值，未入选记零。分别在两套引擎上计算非零控制减零控制的变化，沿提示和词表展开后，要求变化向量的余弦相似度至少为 0.5。只有预检探针固定生成两步并取候选排序，正式评测继续使用原任务终止条件和贪心输出。

## 正式结果复核

用与原始 TRACE 评分器相同的 Python 运行环境。复核步骤读取每条预测并重新计分，核对历史键统计与预算、任务顺序、激活标定次数、每阶段权重和注入位置。单条轨迹可先调用 `report trajectory ouro trace wm`。汇总会要求 12 条轨迹均有完整训练和评测记录。

```bash
export PYTHONPATH="$PWD:/root/.cache/looplora/vendor:/data0/ziyi/looplora/crg-deps"
export CUDA_VISIBLE_DEVICES=""
py=/root/miniconda3/envs/sea/bin/python
"$py" -m experiments.working_memory.report preflight
"$py" -m experiments.working_memory.report all
```

### Ouro 推理执行模式对照

原 Ouro 主表使用 vLLM 默认执行模式，工作记忆使用 eager。为区分执行路径与联合训练带来的变化，在相同的 eager 路径中固定 $M=0$，加载原始 LoRA 和 InfLoRA 的 36 个已归档检查点。保持输入、分批、解码约束、阶段分组和评分器与工作记忆评测一致。逐投影核对由归档因子独立还原的权重，逐题比较两次生成。该项不更新参数，额外产生 204,704 条预测，独立计数。Inkling 的原始基线使用同一套 eager 运行方式。

```bash
"$py" -m experiments.working_memory.replay queue
"$py" -m experiments.working_memory.replay report
```

正式轨迹和 Ouro 复测的两项报告都完成后，执行 `"$py" -m experiments.working_memory.report publish` 重建总表。汇总步骤逐条检查缓存数据的模型、方法、任务、ID、训练预算，按矩阵重算分数。它把相对于原始主表的差值和相对于同模式对照的差值分开保存在报告中。后一项同时导出为 `report/matched.csv` 和 `report/matched.json`。两次推理都沿用历史冻结底座的分数来计算净习得与 FWT。最终分、即时分和 BWT 不使用冻结行。

### 逐任务配对比较与格式复核

完成组合组与推理对照的复核后运行以下命令。前三步读取数据盘的逐题预测、冻结键和阶段检查点。配对计算用模型快照的 tokenizer 还原提示簇，并核对截断后的实际 token 摘要。绘图只依赖仓库中的矩阵摘要和 Matplotlib，可离线运行。最后一步更新总览中的图表链接。

```bash
"$py" -m experiments.working_memory.breakdown
"$py" -m experiments.working_memory.diagnostics
LOOPLORA_INKLING_SNAPSHOT=/data0/ziyi/looplora/models/inkling-2-mini-base "$py" -m experiments.working_memory.paired
/root/miniconda3/bin/python -m experiments.working_memory.figures
"$py" -m experiments.working_memory.report publish
```

离线配对复算使用的 Transformers 在读取 Inkling tokenizer 时提示 Mistral 正则兼容性警告。本次维持原始配置。两个底座的 36 组测试提示 token 序列摘要均与各自正式推理使用的缓存一致。每个底座的 TRACE 有 7,794 题、7,639 个任务内提示簇，CRG 的 4,000 题对应 4,000 个簇。

- `report/pairs.csv` 以同一模型、同一基准、同一测试任务配对。每套设置分别比较独立控制器与两种适配器、两种联合训练与各自的单独适配器。共 144 次逐任务比较。所有分差均为实验组减对照组。
- `report/paired.md` 复用 §4.10 的逐题配对抽样和按提示聚类的抽样过程。导出 16 项对照各自的最终分、即时分和 BWT 差的区间，以及 CRG 的同一方法不同阶段、同一阶段不同方法两类对错变化。另附 [旧任务最终均分差区间](report/old-final-intervals.csv)，可与即时分差及 BWT 差分开查看。
- `report/format.md` 对 TRACE 单列去除首尾空白后的离线重评分，对 CRG 区分答案格式是否通过校验与答案是否正确。该项不重新生成答案，也不改动主表。
- `report/trajectories.json` 保存 12 张工作记忆矩阵和 8 张推理模式一致的适配器对照矩阵。百分制、无展示舍入。生成的 `trajectories.html` 可在浏览器本地打开，`immediate-final.pdf` 和同名 PNG 包含各配置即时与最终得分的对照。
- `report/joint-effects.pdf` 和同名 PNG 以同模式对照为基准，标出每组联合训练的最终差、按提示聚类的 95% 区间、即时差与后续贡献。交互页面也显示当前比较的配对区间。
- `report/controller.md` 单列控制器在训练提示上的分量、投影步频率和历史可行集下界。用各轨迹末阶段的同一个控制器比较不同任务，按任务等权将控制量均方划分为公共、任务间和任务内三部分。该计算只读取存档，既不生成文本也不改动模型。
- `report/old-tasks.md` 把旧任务的最终分差拆解为旧任务即时差和 BWT 差，单列最后一项任务的分差。另附旧任务逐项比较计数。基线口径与 `pairs.csv` 一致。

### 在线日志校验

在已有登录和读取权限的环境中执行以下只读命令。逐指标核对训练、阶段和测试数据的步数、数值、点数和在线完成状态。单个已完成运行可追加 `--run inkling-crg-wm-inflora`。不指定运行时检查全部 12 条并导出 `report/swanlab.csv`。逐题复算和论文图表生成不依赖在线账号。 [12 条运行的回读核验](report/swanlab.csv)

```bash
CUDA_VISIBLE_DEVICES="" /root/.cache/looplora/swanlab-venv/bin/python -m experiments.working_memory.tracking_audit
```

### 真实权重推理核验

[12 个末阶段检查点的核验结果](report/trained-probe.md) · [逐位置候选、控制量摘要与权重摘要](report/trained-probe.json)

正式训练和评测结束后运行。四个组合各用一张空闲 GPU，所用设备仍限 0–3。可以按设置拆开调度，例如 `queue --only inkling-crg`。本次在 Ouro 额外复测释放各设备时分别启动对应设置。每一步使用独立进程。

```bash
"$py" -m experiments.working_memory.trained_probe queue
"$py" -m experiments.working_memory.trained_probe report
```

[开发集核验规则](../../docs/studies/working-memory/README.md#末阶段检查点的跨引擎复核)涵盖每个任务的四条开发提示，比较原生模型和 vLLM 的两次选择。核验不更新权重或测试集计分文件。
