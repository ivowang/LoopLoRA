# Inkling 2 Mini Base 的 Final Fisher 与标定读出对照

[论文表 2](../../paper.md#表-2-两个底座上秩-8-的-fisher-标定读出) · [四组完整矩阵](../../docs/README.md#inkling-秩-8-消融) · [方法](../../docs/studies/shared-fisher-lora/method.md) · [原始训练协议](../trace-native-ce-seed11/README.md#inkling-trace-与-crg) · [全词表漂移协议](../refinement-drift-seed11/README.md)

[消融结果总表](report/overview.md) · [TRACE 漂移](report/drift-trace.md) · [CRG 漂移](report/drift-crg.md) · [逐任务细化漂移差](report/tasks.svg) · [首任务漂移曲线](report/first-task.svg) · [SwanLab 记录](#swanlab)

## 数据覆盖与核验

Multi-depth Fisher 复用原有两条秩 8 轨迹。本目录归档的六条轨迹包括主表的两条 Final Fisher 及四条额外对照。六条轨迹的 54 个阶段共 15,660 次主监督更新、8,726,910 个目标 token。逐项生成记录均以固定测试样本 ID 和检查点摘要为依据重新计分。下表排除 Multi-depth Fisher、冻结参照和生成复测。逐题配对按训练轨迹和阶段重复计数，答案位置不含额外 EOS。

| 任务流 | 新训练阶段 | 测试单元 | 生成记录 | 旧任务与阶段配对 | 逐题配对 | 答案位置 | 额外 EOS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| TRACE | 24 | 192 | 187,056 | 84 | 104,769 | 1,471,302 | 86,253 |
| CRG | 30 | 300 | 120,000 | 135 | 54,000 | 854,634 | 54,000 |
| 合计 | 54 | 492 | 307,056 | 219 | 158,769 | 2,325,936 | 140,253 |

六条新增轨迹中，逐位置 $J=M+R$ 的最大绝对误差小于 $8.89\times10^{-15}$ nat。每组抽检的原生读出均一致，CPU 双精度独立重算的最大绝对误差小于 $6.67\times10^{-15}$ nat。 [覆盖统计](report/summary.json) · [TRACE 测量回执](logs/drift-trace.json) · [CRG 测量回执](logs/drift-crg.json)

## 问题与对照

Inkling 的原生深度为 3。Multi-depth Fisher 等权标定第 2、3 轮，Final Fisher 仅在第 3 轮标定。以下覆盖集合 $\{2,3\}$ 的四个子集。无 Fisher 组停用标定，Fisher(2) 仅使用第 2 轮。

| 组别 | 运行目录 | 历史强度 | 每批第 2 轮观测数 | 每批第 3 轮观测数 | 每批累计循环次数 |
| --- | --- | ---: | ---: | ---: | ---: |
| Multi-depth Fisher（2,3） | `ours-rank8` | 0.1 | 3 | 3 | 15 |
| 无 Fisher | `without-fisher` | 0 | 0 | 0 | 0 |
| Final Fisher（3） | `final-fisher` | 0.1 | 0 | 6 | 18 |
| Fisher(2) | `fisher2` | 0.1 | 6 | 0 | 12 |

- Multi-depth Fisher 与无 Fisher 的比较衡量在相同逐任务分支上加入历史正则的效果。无 Fisher 仍冻结旧分支，并为每个新任务增加独立因子。配置保留 Multi-depth Fisher 的读出列表占位，训练器在强度为零时跳过标定，历史摘要个数和历史罚项必须均为零。
- 对 Fisher(3) 和 Fisher(2) 分别比较 Multi-depth Fisher，考察把固定的六次观测等分到两个读出的影响。三个配置的标定样本量、观测次数、探针宽度和摘要秩相同，执行的循环次数不同。该比较包含观测分配的变化。
- 预先报告最终 OP 或 pass@1、即时分数、BWT、FWT 和逐阶段矩阵。差值统一用 Multi-depth Fisher 减对照。各组用同样的第 2、3 轮读出测量预测漂移 $M$ 和细化漂移 $R$，比较各自刚学完旧任务和学完全部任务时的行为。旧任务按任务等权，TRACE 有 7 个，CRG 有 9 个。固定参考答案前缀，全词表计算，不含额外 EOS。漂移与生成分数分开统计。

## 对齐与审计

训练只在第 3 轮计算交叉熵。循环核 24 个 Q/V 投影每任务各加一对秩 8 低秩因子，每阶段训练 835,584 个参数。名义学习率 $3\times10^{-4}$，有效批量 16，长度上限 2,048，微批填充预算 2,080。每个启用 Fisher 的任务在训练后用至多 128 条样本标定，批量 1，探针宽度 8，摘要秩上限 24。推理将已训练的分支合并到共享投影，使用 vLLM 0.35.0 在第 3 轮贪心生成。

| 任务流，种子 11 | 每任务训练样本上限 | epoch | 微批上限 | 总更新 | 每阶段测试 | 每条轨迹的完整矩阵 |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| TRACE 官方顺序 1 | 1,000 | 5 | 8 | 2,220 | 7,794 | 8 × 8 |
| CRG Algorithmic 发布顺序 | 1,600 | 3 | 16 | 3,000 | 4,000 | 10 × 10 |

[训练入口](runner.py)从两个主配置派生新配置，只替换输出位置、正则强度或读出列表。沿用原始数据清单、冻结分数、评测样本及检查点格式。Multi-depth Fisher 的矩阵见 [TRACE](../trace-native-ce-seed11/report/inkling-trace/ours-rank8.json) 和 [CRG](../trace-native-ce-seed11/report/inkling-crg/ours-rank8.json)。新训练使用[通过数值重放的单卡加载器](../trace-native-ce-seed11/inkling-storage.md)，每次核对所有 693 个张量。各阶段检查主监督量、历史分支及摘要不变性、实际观测次数和罚项。首阶段没有历史约束，24 个投影的低秩因子须与同一任务流 Multi-depth Fisher 逐位匹配。

开发集预检覆盖每个新增配置和任务流的前两个阶段。每阶段最多 32 条训练样本、1 个 epoch、2 条标定样本，每个测试单元取 2 个开发集样本，核验训练和 vLLM 逐阶段读出。开发集独立存放，正式实验不从预检检查点初始化。6 条正式轨迹对应 54 个训练阶段、492 个阶段与测试任务单元和 307,056 条预测。上述计数均不含冻结阶段和两条已报告的主轨迹。

两阶段预检的 12 个训练检查点和 24 个开发集评测单元均通过检查。相同任务流的三组对照与 Multi-depth Fisher 的首阶段 24 对低秩因子逐位一致。无 Fisher 的两个阶段均没有标定和正则罚项，另两组的历史罚项只在第二阶段大于零。 [预检配置](preflight/dev-configs.json) · [开发集回执](preflight/dev-receipt.json) · [正式配置](preflight/test-configs.json) · [正式 Multi-depth Fisher 的首阶段参数摘要](preflight/main-anchors.json)

## 复现

在项目根目录按[原始实验环境](../trace-native-ce-seed11/README.md#inkling-trace-与-crg)设置 `inkling_python` 和对应环境变量，准备两套已核验的 Multi-depth Fisher、[单卡重放与位置偏置回执](../trace-native-ce-seed11/inkling-storage.md#在正式训练中使用)。输出在 `/data0/ziyi/looplora/inkling-fisher-ablation-seed11`。所有 GPU 工作进程通过原调度器获取单卡独占锁，只允许物理卡 0 至 3。

~~~bash
study=experiments.inkling-fisher-ablation-seed11
out=/data0/ziyi/looplora/inkling-fisher-ablation-seed11
export LOOPLORA_INKLING_SNAPSHOT=/data0/ziyi/looplora/models/inkling-2-mini-base
# 在另一台机器上完整复训时，使用独立的发布目录保存新计时、日志和文件摘要。
export LOOPLORA_INKLING_ABLATION_BUNDLE="$out/reproduction"
"$inkling_python" -m "$study.runner" prepare
"$inkling_python" -m "$study.runner" preflight --gpus 0 1 2 3
"$inkling_python" -m "$study.evidence"
"$inkling_python" -m "$study.runner" train --gpus 0 1 2 3
~~~

另开终端在相同的输出目录监听正式训练和生成结果。追踪进程使用已登录的账号，项目名为 `loora`。

~~~bash
/root/.cache/looplora/swanlab-venv/bin/python -m experiments.swanlab_tracking "$out" --mode online
~~~

### 正式生成与逐题复核

[联合调度入口](pipeline.py) 可在完成训练后串联全量生成、逐题复核和漂移测量。按可用卡数分配生成和漂移任务，CPU 计分进程不分配显卡。另一种做法是逐项执行本节与下一节中的命令。两种方式共用相同的阶段锁、检查点和输出。

~~~bash
"$inkling_python" -m "$study.pipeline" --gpus 0 1 2 3
~~~

以下命令在训练后执行。用 `--bench trace` 或 `--bench crg` 和 `--arm` 指定已完成的一条轨迹，可在其他训练期间评测。原生生成器在一个引擎上顺序切换相邻 3 或 4 个检查点。首先核验[TRACE](../trace-native-ce-seed11/report/efficiency/inkling-trace-reuse.json) 和 [CRG](../trace-native-ce-seed11/report/efficiency/inkling-reuse.json) 的逐题一致性记录，固定推理引擎、任务顺序、输入标识和批量设置。各阶段都保存逐条文本和终止原因。合并后从预测文件重新计分，校验每项指标与每个单元对应的检查点和计分文件。

~~~bash
"$inkling_python" -m "$study.evaluation" run --gpus 0 1 2 3
"$inkling_python" -m "$study.results" audit
"$inkling_python" -m "$study.results" verify
~~~

### 预测和细化漂移

沿用[主结果固定的测试输入](../refinement-drift-seed11/README.md#从归档复现)。每个对照单独保存输入摘要和各检查点摘要，保留既有 Multi-depth Fisher 的原始测量。首次运行前检查相同模型、词表、参考答案、生成预算、分批和度量代码。每组正式测量包含同一检查点的自比较、独立的原生第 2 和第 3 轮读出检查，以及首任务从首阶段到末阶段的 3 条记录全词表 CPU 双精度重放。

~~~bash
"$inkling_python" -m "$study.drift" check-reference
"$inkling_python" -m "$study.drift" run --gpus 0 1 2 3
~~~

完整生成和漂移数据通过校验后，用以下命令重新汇总。

~~~bash
"$inkling_python" -m "$study.summary"
~~~

每条对照新增 28 个 TRACE 或 45 个 CRG 旧任务与后续阶段的配对。配对差以 Fisher(2,3) 为参照，在任务内按相同题目同步重采样 2,000 次，计算 95% 百分位区间，另按完全相同的提示 token 聚类重采样。该区间以固定任务、训练种子和检查点为条件。首任务方向检查在 24 个投影上，分别用三种启用 Fisher 的首阶段摘要度量所有配置在后续阶段的累计位移。 [定义与旋转参照](../refinement-drift-seed11/README.md#位移大小与方向的补充检查)

## 首阶段生成复测

各基准的三组对照在首阶段具有相同的预测文件摘要。TRACE 上与 Multi-depth Fisher 的原始输出比较，MeetingBank、Py150 和 20Minuten 分别有 443、178、114 条文本不同。额外启动一个 vLLM 进程，直接加载原始 Multi-depth Fisher 的首阶段检查点，校验 24 个投影并重测 7,794 条输入。复测输出与三组对照的预测文件逐一匹配。将复测结果代入 Multi-depth Fisher 矩阵，最终 OP、即时分数、净习得、BWT、FWT 均不变。CRG 的首阶段 4,000 条记录在正式评测中已逐条一致。 [TRACE 复测与计分核验](report/retest/trace-first-stage.json)

~~~bash
"$inkling_python" -m "$study.first_stage" run --gpus 0 1 2 3
"$inkling_python" -m "$study.first_stage" audit
~~~

## 末阶段生成复测

TRACE 的 Fisher(2) 首阶段与 Multi-depth Fisher 具有相同的低秩因子及 CPU 重建投影，两次独立评测在 3 项任务上的分数有差异。为量化末阶段的解码变化，在首份新增完整矩阵计分前固定下列复测协议。正式分数一律采用各组首次完整评测的结果。

1. 六份正式评测归档齐全后，每套任务流另开两个独立 vLLM 进程。复测 A 依次加载 Multi-depth Fisher、无 Fisher、Fisher(3)、Fisher(2) 的末阶段检查点，复测 B 以相反的配置顺序加载。两个进程内的**评测任务顺序和样本顺序不变**。不调整模型精度、生成预算、分组或解码方式。
2. 每次切换都从原底座和该配置所有分支恢复权重。将分支的低秩因子拼接后，独立计算共享增量，逐个对比推理引擎内的 24 个 Q/V 投影。每组生成前后的权重摘要、同组两个进程的摘要须一致。每份得分文件绑定对应配置和检查点，并记录预测文件的哈希。
3. 每个配置每次生成 TRACE 7,794 条或 CRG 4,000 条。合计 94,352 条额外生成，均独立重算分数。报告主评与两次复测、两次复测之间的文本、终止原因和逐题分数变化。复测只描述固定权重下的解码变化。进程、设备和加载顺序可能同时变化，两次复测沿用同一训练种子。

两个基准上，每次复测的全部预测文件与对应主评文件的 SHA-256 一致。TRACE 两次复测使用 GPU 1 和 3，CRG 两次使用 GPU 2。 [逐配置表](report/overview.md#末阶段固定权重复测) · [TRACE 完整记录](report/retest/trace.json) · [CRG 完整记录](report/retest/crg.json)

~~~bash
"$inkling_python" -m "$study.retest" run --gpus 0 1 2 3
"$inkling_python" -m "$study.retest" audit
~~~

## 生成表格与核验归档

汇总和复测都完成后执行下列命令。生成表格只使用归档文件，不需要 GPU。核对主分支上的表格时，取消设置 `LOOPLORA_INKLING_ABLATION_BUNDLE`，直接运行 `"$inkling_python" -m "$study.report" --manuscript --check`。

~~~bash
"$inkling_python" -m "$study.report"
"$inkling_python" -m "$study.report" --check
~~~

图表只读取 `report/summary.json` 和 `report/cells.csv`。在有 NumPy 和 Matplotlib 的 Python 环境中运行 `python -m experiments.inkling-fisher-ablation-seed11.figures`。在单独的复现目录中用 `--directory "$LOOPLORA_INKLING_ABLATION_BUNDLE/report"` 指定结果目录。

## SwanLab

2026 年 12 月 18 日，六条训练与评测记录、两条测量记录均为 `FINISHED`。训练与评测回读 18,354 个标量点，另核对 42 个进度计数器的最终值。漂移、方向与重复生成的记录回读 756 个标量点。全部步数与取值通过核验。

[上传与回读记录](logs/swanlab-verified.json) · [训练日志 TRACE](logs/trace/) · [训练日志 CRG](logs/crg/) · [TRACE 漂移与复测](https://swanlab.cn/@ziyiwang/loora/runs/looplora_2501e9e0c150b3ba67d8) · [CRG 漂移与复测](https://swanlab.cn/@ziyiwang/loora/runs/looplora_9efaa5661b9fe7b1da18)

训练与生成由实时追踪进程记录。完成漂移、方向和末阶段复测核验后，执行 `"$swanlab_python" -m "$study.tracking" send-drift` 上传汇总统计。用 `"$swanlab_python" -m "$study.tracking" verify` 回读训练、评测和漂移的标量值及其步数。这里的 `swanlab_python` 是上述 SwanLab 环境的 Python 路径。训练曲线以日志行号为横轴，`train/optimizer_update` 给出累计更新步，评测曲线按训练阶段对齐。末阶段额外记录正式分数、复测分数和文本差异计数。进度计数器核对最后一次取值。

| 训练配置 | TRACE | CRG |
| --- | --- | --- |
| 无 Fisher | [TRACE 记录](https://swanlab.cn/@ziyiwang/loora/runs/looplora_bca70429b443cb7406b1) | [CRG 记录](https://swanlab.cn/@ziyiwang/loora/runs/looplora_f31fd750b7b71a281c5f) |
| Fisher(3) | [TRACE 记录](https://swanlab.cn/@ziyiwang/loora/runs/looplora_a42b495f6f870ca30336) | [CRG 记录](https://swanlab.cn/@ziyiwang/loora/runs/looplora_59960795e608c1398aea) |
| Fisher(2) | [TRACE 记录](https://swanlab.cn/@ziyiwang/loora/runs/looplora_ef1973b7e046b9428db5) | [CRG 记录](https://swanlab.cn/@ziyiwang/loora/runs/looplora_e6da4d50c94051662206) |
