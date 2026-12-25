# 同一 token 的跨轮 Q/V 适配实验

[方法](../../docs/studies/cross-loop-operators/method.md) · [宿主规则](../../docs/studies/cross-loop-operators/cooperation.md) · [研究计划](../../docs/studies/cross-loop-operators/protocol.md) · [工程验收](../../docs/studies/cross-loop-operators/checks.md)

## 固定预算结果

[40 张完整矩阵](report/overview.md) · [分数 CSV](report/scores.csv) · [3,280 个阶段与评测任务组合](report/matrices.csv) · [逐步日志](report/logs/) · [完整预算](report/budget.csv) · [开发审计](report/audits.csv)

| 分析 | 入口 |
|---|---|
| 对比任意已配对的两种方法 | [离线交互页](report/trajectories.html)下载后用浏览器打开，选择底座、基准、方法和参照，可按格查看逐任务成绩及各次切换对最终分差的贡献 |
| 即时分、末分与净遗忘 | [旧任务保留图](report/old-task-retention.pdf) · [分差与 95% 区间图](report/paired-effects.pdf) · [逐题配对](report/paired.md) · [116 个方法对的区间](report/intervals.csv) |
| 哪些题失答、哪些题恢复 | [按题分解与逐项剔除](report/stability.md) · [最后一次切换](report/final-switch.md) · [首尾空白敏感性](report/whitespace.md) · [计分对比图](report/trace-whitespace.pdf) · [旧九项共同答对题](report/crg-retention.csv) |
| CRG 的两项矩阵题 | [逐阶段保留图](report/matrix-retention.pdf) · [正确、格式无效、错误照抄和其他错误](report/matrix-errors.md) · [原始计数](report/matrix-errors.csv) |
| SD-LoRA 在什么阶段变化 | [旧方向范数及旧题分差](report/sd-switches.pdf) · [原生、保护、联合三组数据](report/optimization-sd-directions.csv) · [SD-LoRA 的逐次干预](report/sd-interventions.md) |
| 推理开销 | [四卡进程分配](report/queue-timing.md) · [设备利用率图](report/gpu-utilization.pdf) · [正式测试中 1,023,520 次请求](report/timing.md) · [vLLM 设备利用率与调度设置](../../docs/studies/cross-loop-operators/throughput.md) |
| 固定权重换请求队列 | [12 组配对图](report/queue-comparison.pdf) · [完整计时](report/throughput.md) · [调度与判分](report/scheduling.md) · [逐任务变化](report/scheduling-tasks.csv) |

![四组设置下旧项刚学完和末阶段均分](report/old-task-retention.png)

## SD-LoRA 的开发集干预

[SD-LoRA 32 次切换及配对区间](report/sd-interventions.md) · [贡献图 PDF](report/sd-effects.pdf)

![两个模型与两个基准逐次切换的旧幅度和新方向贡献](report/sd-effects.png)

蓝色和橙色分别为改变已有方向的幅度和加入新方向的贡献，两者按两种先后顺序求平均。菱形为旧题在该阶段的总变化。每行以当时正在训练的新任务命名。

## 2026-12-25 执行记录

- [x] 低秩历史项与真实宿主映射。将数值及各因子梯度逐项与显式小矩阵核对。
- [x] 原生前向和反向、无任务号的缓存、真实输入统计。核对检查点重算与保存恢复。
- [x] 复用原数据清单、批次、原生末轮 CE 和原有三种方法的训练规则，核算逐步样本及 token。
- [x] vLLM eager 按物理 Q/V 投影注入，校验预填充、逐 token 解码、混批和换权重。
- [x] 全新独立审查者检查实现、协议、数据、报告与运行脚本，关闭阻断问题后做真实网络验收。
- [x] 按下表完成标准预算训练，封存 180 个阶段权重和逐步日志。20 条轨迹通过匿名开发审计。
- [x] 按同权重生成全任务矩阵，复算逐题变化。
- [x] 归档运行清单、实际预算、例外、失败、配对结果及完整矩阵。

[完整预检与独立审查](report/preflight.md)覆盖 4 项拟合、20 条三阶段短训和 40 次独立恢复重放，比较 14,976 个张量。28 组权重条件共 16,128 个位置，首选命中 15,743 个，前十命中 16,127 个。六条轨迹触发至少一个需要追加复核的告警。原始观测、物理读写、单例与混批、EOS 前后统计及独立结论分别保留。训练和推理实现的 CPU 检查通过 166 项。

## 首批固定配方

2026-12-24 16:54（北京时间）在 GPU 0–3 启动正式队列。启动前固定了 [20 份训练配置签名、20 份基线记录和预检摘要](report/release-3e45fa01222cca47.json)，对应代码版本 `aa3bf44`。规范化 JSON 的 SHA-256 为 `4179021372953de1aaabdeaf75dc31c929f9a2a470599ae75514f022ccf8c0ea`。训练、审计和测试运行时均核对相同的配置与来源。

2026-12-25 10:48（北京时间）全部训练和匿名开发审计完成，正式测试开始。[训练复核](report/optimization.md)汇总 52,200 步的优化记录和 160 次切换的历史项。[固定输入测量](report/fixed-inputs.md)对比 5,760 个投影的实际变化与统计估计。[相对变化校准](report/calibration.md)在相同提示上再核对局部变化与入口能量之比。[分支变化](report/local-sources.md)进一步区分旧题和当期新题。

2026-12-25 15:57（北京时间）正式队列整批验收完成，16:02 完成逐题复核。累计测试生成 2,047,040 条，其中新增轨迹 1,023,520 条、本轮重测 307,056 条、同模式历史输出 716,464 条。新轨迹各阶段内部计时之和为训练 69.159 GPU 小时、匿名开发审计 0.476 GPU 小时、正式测试 16.825 GPU 小时，不含模型启动、预检、基线和干预。

独立复核从矩阵重算 40 组指标，核对 52,200 步日志及预算、20 份基线归档、18 项任务的数据文件和 696 个区间点估计。另抽查 40,194 条测试与 2,856 条开发审计预测。按提示聚类时，CPU 端 Transformers 4.57.6 发出分词正则提示。保持相同 Inkling 快照，在该环境及服务端 Transformers 5.25.1 对两个基准全部 11,794 行测试输入单独编码并按任务复算截断后 token 序列摘要，18 项均相同。离线交互页在 320、390、736、1160 像素宽度各核对了 116 个配对。

**运行环境。** 本机 A800 40 GB，每条轨迹单卡。首批 Inkling TRACE 四个训练进程在 C-STANCE 第 234–253 步期间开始调整 CPU 亲和性。GPU 0–3 位于 NUMA 0，先让这四个进程在本地节点运行，再在节点内分组，17:18 起允许各进程使用 CPU 29–32、34–37、105–108、110–113。20:37 起正式队列父进程及之后启动的进程使用本地节点的 CPU 29–37、105–113。未更改线程数设置、训练批次、数值选项或 GPU 归属，其他任务保留原调度。训练时长包含共享机器负载影响。

| 处理 | 学习的映射 | 对照 |
|---|---|---|
| Lag + SD-LoRA | 共享跨轮模块与原生 SD-LoRA 同训 | SD-LoRA、只保护 SD-LoRA |
| Lag | 独立共享跨轮模块 | 普通 LoRA |
| Lag + LoRA | 模块与普通 LoRA 同训 | 普通 LoRA |
| Lag + InfLoRA | 模块与原生 InfLoRA 同训 | InfLoRA |
| 仅保护 SD-LoRA | 不增加适配器，只约束原生总映射 | SD-LoRA、Lag + SD-LoRA |

主线均对两路总映射施加 Joint。每行各跑 Ouro 四轮和 Inkling 三轮 × TRACE 顺序 1 与 CRG 发布顺序。种子 11，使用预登记中心值，新增模块秩 5、学习率 0.0003、缩放 1、历史系数 1。首次使用零输出初始化，跨阶段不清零。每段按原设定重建优化器并用该段 128 条以内的标定样本更新统计。普通 LoRA 秩 8，组合组另计原有方法参数。前向和生成均无任务路由。

标准预算 TRACE 每项 5 遍，CRG 每项 3 遍。每行共 10,440 步，历史对齐解码每行 204,704 次生成，固定用每段最后一次更新。四条主线合计 41,760 步、818,816 次生成。加入只保护 SD-LoRA 的控制组，共 20 条训练轨迹、180 个阶段、52,200 步、1,023,520 次生成。另对 54 个原有阶段权重重测 307,056 次。所有比较按模型和数据集拆分。单种子固定配方、开发网格、解释性消融和长程扩展分开登记。不能从前者推断已调优、跨种子稳定或长程遗忘已解决。

## 审查记录

- 独立复算了当前映射和历史目标，覆盖显式输入协方差、SD 旧幅度、当前方向、InfLoRA 局部零可用秩、带宿主和无宿主状态。FP32 梯度最大绝对误差 2.79e−8，FP64 为 2.43e−17。入口近相消时使用一次 FP64 低秩收缩。按形状分组前检查全部 SD 幅度对象，额外拒绝损坏或非有限的因子和错误广播的掩码。
- 训练审查中增加两次真实的独立重放。推理审查中增加双向换权与分片摘要校验。两位没有参与实现的审查者分别核对真实底座源码，同意启动受控预检。首轮签名与执行记录见数据盘 preflight 目录，正式运行须另查实测回执。
- 旧 SD-LoRA 对照使用各切换历史权重，四格外额外真实重放一次入口以核对恢复。按题绑定输出、原生停止、全词表同前缀 KL 和答案 NLL，另报 2,000 次配对重抽的条件区间。

## 实现与复核

采用 PyTorch 和单卡 vLLM。正式启动前在仓库根目录执行 `python -m pytest -q tests/test_shared_loop*.py`。训练与推理环境沿用 [WM 实验](../working_memory/README.md)，无提示编码和任务路由。权重、预测和大日志存放在数据盘。SwanLab 项目为 `loora`。仅使用本机空闲 GPU 0–3。

## 运行与验收约定

研究方案中的五点完整调参网格，单独对独立版四格及 Single 就需约 302 GPU 小时。本批执行四条主线、只保护 SD-LoRA 的对照和[旧 SD-LoRA 的逐次干预](report/sd-interventions.md)，固定中心配方，不用测试结果决定权重、超参或后续条件。将单种子固定配方结果与后续网格、重复、全测试集匿名解码、长程曲线严格分开。首次固定配方沿用原评测器按任务预留 12–192 token，只能检验模型内部无编号。覆盖全部任务的生成不等同于匿名解码。每个方法均按任务等权，保留每个阶段的每个任务成绩。

- **数据**　[panel.py](panel.py) 在两种分词器下对相同开发题重算历史提示与统一预留 192 个 token 的提示。隔离与训练、标定、测试或候选开发题有任一冲突的成员，剩余题按任务、成对输入摘要排序交替分片。TRACE 调参 469、审计 468，CRG 各 640，原面板额外排除均为 0。审计片仅对本批调试留出，这些题[曾用于历史开发](../loop-interventions-seed11/README.md)。调试、干预和短预检只读取调参片和训练来源。本批固定超参，没有从审计片或测试挑选候选。
- **训练**　[train.py](train.py) 复用历史清单和按长度分组的批次，逐段复核训练题量、暴露量、每轮目标 token、含 padding 的 token、更新数和可训练参数量。每个有效批只加一次保护项，任务内每次更新均记录逐步摘要。在更新 1、2、75%、87.5% 和末步分别记 CE、保护梯度、合并前后梯度和实际步长。分段入口仍使用上段末值。SD-LoRA 幅度在不同宽度的所有 Q/V 间共享。InfLoRA 提交后同一遍前向收集 DualGPM 和共享统计。
- **数值路径**　FP32 适配器在 Q/V 实际输入精度下完成前向，与基线一致。训练时把上一轮两份 $z$ 放进非重入检查点的输入，返回新 $z$，反传不读取批次游标。原始矩和每段一次的入口能量内积用 FP64 累计，统计存储和逐步代价用 FP32。每个投影的三项统计依次是当前平方、交叉内积、上轮平方。样本等权、样本内非填充 token 等权、循环等权、历史各段等权。
- **预检**　[fit.py](fit.py) 在每个底座和基准分别选第一项的两个短样本及第三项的一个最长样本，比较原始 LoRA 与 Lag 在固定训练批上 32 次更新。需 CE 下降、第一步参数位移比在 0.1–10，短批第二次更新后检查真实非零分支的重算误差。Ouro 关闭全部循环核重算，Inkling 只关闭第 6 层（从 0 计）的三轮重算，其余 11 个核层保持重算。若同时关闭全部核层，仅训练反向保留的解压专家矩阵就约 68 GiB。首次启动在 Inkling 加载时中断，改后重新执行四项预检。另对每个组合做三阶段、每段 32 条训练及至多 8 条标定的独立预检，在两次分界分别从上一段权重新建训练器并完整重放下一段，与不中断路径逐张量比较。正式训练从头初始化。
- **推理核验**　[probe.py](probe.py) 每任务按调参提示长度取 8 条，跨任务混批。单独检验零、固定非零干预，各组再检验实训权重。vLLM 贪心连续生成 8 个 token，HF 使用相同已生成前缀复算所有位置，前一步不同也保留。受控生成后按第 3、1、3 段依次换权，检查首尾输出、重复提示及单题和混批的差异。记录首选命中率、训练端前十覆盖和最大 logit 差，零与非零间还比较首位置倒数排名变化向量。前十以外、同选低于 85%、最大差超过 1 或干预方向余弦低于 0.5 均暂停相应验收并检查。数值差异与实现错误分开记录。
- **生成**　每个循环核层使用对应的 Q、V 输入。Ouro 在 QKV 拆分后和旋转编码前注入，Inkling 在原生投影函数内对独立 Q/V 输入注入。仅同一物理投影相邻两轮保留压缩状态，每次原生末轮释放。关闭前缀缓存，单卡 TP1、eager。逐层核对原方法 BF16 合并权重摘要、共享矩阵值及跨轮调用计数。
- **判断量**　$I$ 取即时分等权平均，$F$ 取最后一行平均，$L$ 取前 $T-1$ 项的即时分减末分的等权平均。另列旧任务 $I_{old}$、$F_{old}$。每个指标均在同底座、同基准、同任务顺序、同推理口径下配对。单种子结果不应用三种子门槛。
- **SD-LoRA 诊断**　沿用归档 SD-LoRA，按真实发生的每次切换恢复或保留旧幅度，开启或关闭当前方向。四格共用相同的旧题和新题调参样本。诊断不回传、不在训练进程访问旧题、不改写归档权重。

## 复现命令

从仓库根目录执行。需有已校验的模型、原始数据清单、上次去重开发面板和原始基线阶段权重。默认输出在数据盘 `/data0/ziyi/looplora/shared-loop-seed11`，可用 `LOOPLORA_SHARED_ROOT` 设置新的复现实验目录。训练与评测可分别从已提交阶段及已完成的评分文件恢复。预检和正式轨迹在不同目录。日志进程在单独的终端运行，只同步标量到已有私有项目。

```bash
export OMP_NUM_THREADS=3 MKL_NUM_THREADS=3 OPENBLAS_NUM_THREADS=1
export PYTHONPATH="$PWD:/root/.cache/looplora/vendor:/data0/ziyi/looplora/crg-deps"
export LOOPLORA_INKLING_SNAPSHOT=/data0/ziyi/looplora/models/inkling-2-mini-base
py=/root/miniconda3/envs/sea/bin/python
ink=/data0/ziyi/looplora/envs/inkling-mini-vllm035/bin/python
CUDA_VISIBLE_DEVICES="" "$py" -m pytest -q tests/test_shared_loop*.py
CUDA_VISIBLE_DEVICES="" "$py" -m experiments.shared_loop.panel ouro
CUDA_VISIBLE_DEVICES="" PYTHONPATH="$PWD" "$ink" -m experiments.shared_loop.panel inkling
CUDA_VISIBLE_DEVICES="" "$py" -m experiments.shared_loop.panel join
"$py" -m experiments.shared_loop.runner queue --phase sd
"$py" -m experiments.shared_loop.runner queue --phase preflight
# 预检需要下列各项补证和独立审查，首次执行会在未验收时退出
"$py" -m experiments.shared_loop.runner queue --phase layers
"$py" -m experiments.shared_loop.runner queue --phase recheck
"$py" -m experiments.shared_loop.runner queue --phase batch
```

先检查每组都已完成短训、解码和原生对照，复核追加检查。训练错误需先修复。执行 `CUDA_VISIBLE_DEVICES="" "$py" -m experiments.shared_loop.acceptance` 会在数据盘生成 `preflight/reviews-draft.json`。这份草稿用证据摘要绑定每个告警，默认不通过。由未参与实现的审查者逐项核对双端证据，记录审查者、实际理由与是否通过，完整结论存入 `preflight/reviews.json`。证据变化需要重新独立审查。没有告警的运行不需要填写结论。完成后执行以下命令。

```bash
"$py" -m experiments.shared_loop.runner queue --phase preflight
set -o pipefail
"$py" -m experiments.shared_loop.runner queue --phase formal --arms lag-sd-lora protect-sd-lora lag-inflora lag-lora lag | tee -a "${LOOPLORA_SHARED_ROOT:-/data0/ziyi/looplora/shared-loop-seed11}/formal.queue.log"
```

正式队列包含四条主线和只保护 SD-LoRA 的对照。启动正式队列前锁定配置集合、源码、模型和分词器文件摘要、20 份基线记录、开发面板摘要和验收回执。同一套审计名单在每条轨迹完整训练结束后用末阶段权重独立评估一次，先在全部任务中按提示 token 摘要混排，每题统一预留 192 个生成 token，再按外部任务归属计分。这里的摘要顺序是提交顺序。Inkling 服务端内部仍按长度分批、还原提交顺序，分批不读取任务编号。整批 20 条轨迹全部写入审计回执、逐阶段核对采样与有效预算、逐步复算 CE、核对权重摘要和梯度探针、确认同一设置五组的训练批次顺序一致后才开始历史对齐的测试和基线复测。未根据任何留出或测试输出选择配方。

[同模式基线](controls.py)以原始检查点补测 Ouro 的 SD-LoRA、Final Fisher 和 Multi-depth Fisher，按 TRACE 每两行、CRG 每五行重建 vLLM。普通 LoRA 和 InfLoRA 的 Ouro 同模式结果复用[既有 eager 复测](../working_memory/report/ouro-eager/README.md)。Inkling 基线使用既有 eager 结果。完成后对全矩阵校验文件、原始样本 ID 和结束原因，再从逐题预测独立计分。

五组的检查与正式发布不可拆分。后续追加对照另行登记，不参与本批测试前的固定配置选择。

```bash
CUDA_VISIBLE_DEVICES="" /root/.cache/looplora/swanlab-venv/bin/python -m experiments.shared_loop.tracking --sd
```

SwanLab 主曲线使用已封存阶段的标量，尚在进行的阶段以单独的 attempt 编号显示。SD-LoRA 的诊断记录只上传各切换的新旧题汇总指标。

[SwanLab 读回检查](tracking_audit.py)在记录结束后按训练签名定位私有项目中的记录，使用全分辨率导出逐个比对指标名、步号和数值。正式曲线只统计封存阶段，试运行中的 attempt 曲线不计入。[24 条在线回执](report/swanlab.csv)共核验 52,592 个封存事件和 640,400 个标量，含[四条原生 SD-LoRA 干预](report/sd-swanlab.csv)的 5,628 个标量。初次并行导出有曲线点数缺失，重新分批串行导出后所有点均一致。每批最多 16 列，只有整批为空才重试，单条缺点、重复步号或值不同均报错。复核命令在原有 SwanLab 环境执行，不会创建新实验。

```bash
track=/root/.cache/looplora/swanlab-venv/bin/python
CUDA_VISIBLE_DEVICES="" "$track" -m experiments.shared_loop.tracking_audit --sd-only
# 全部训练和评测日志上传完成后，复核 24 条记录
CUDA_VISIBLE_DEVICES="" "$track" -m experiments.shared_loop.tracking_audit
```

## 弱干预的方向检查与追加诊断

Inkling TRACE 的独立 Lag 预检在 64 个首位置的零到非零倒数秩变化余弦为 0.07419，低于既定 0.5。原始回执保留失败标记。零、非零、短训三种条件的 512 个位置分别有 495、501、501 个首选相同，全部在对方前十之内（按训练端前十核对 vLLM 选词）。首个生成位置训练端有 2 条受固定扰动影响而更换首选，vLLM 有 0 条。零扰动下两引擎已有 49 条的前十排序不同。两次权重切换的首尾重放、同批重复、单条提示及 24 个物理投影的调用数均通过。先保留该告警，检查连续响应和实际写入。

**2026-12-24 16:11（北京时间），追加检查前登记。** 沿用调参提示、同一批零增量、同一批种子 517 的固定非零因子和短训权重，另将固定干预中的两个 B 同时精确放大 8 倍。放大只用于暴露方向或错位，不改训练、正式推理或原始回执。覆盖两底座和两基准四组独立 Lag，全部条件共用短训模型生成的后缀做教师强制前向。诊断脚本为 [layer_probe.py](layer_probe.py)。原始跨引擎八位置比较仍使用各自 vLLM 生成的前缀。

1. vLLM 按完整 token 流核对打包后的绝对位置和提示归属，原生端逐条复算。每次原生前向独立按物理投影重新计算当前输入的压缩表示和上轮应传入的值。逐元素检查每个位置的压缩、历史输入、两路输出及最终 Q/V 写回，保存因子摘要和各层各轮首个预测位置的压缩表示。测试还要能够检出错行和漏写。
2. 对每种条件，跨引擎首位置压缩表示的全局余弦至少 0.95，各投影各轮在所有请求上展平的最小余弦至少 0.70。记录各组相对于零条件的逐请求全词表中心化 logits 变化，其跨引擎余弦要求固定小扰动与短训权重均为正，固定强扰动至少 0.80。强扰动的首位置倒数秩变化仍需达到原 0.50 门槛。
3. 只有单独方向统计触发的告警才进入这项诊断。首选、前十、最大间隔、重放任一失败需另查。上述证据均通过并经独立审查后才判断能否放行。按本次分析的时间顺序报告初始失败和追加检查。运行命令为 `"$py" -m experiments.shared_loop.runner queue --phase layers`。仅处理已经有接收记录的独立版，若同时运行预检，待预检完成再执行一次可补齐四组。队列共享相同的物理设备独占锁。

## 长批重放与单位置大间隔的检查

- Ouro TRACE 的 Lag + SD-LoRA 在 MeetingBank 短训重放比较出现阶段损失差异。原始权重留在数据盘，前两段签名和分批顺序已核对。暂停尚未运行的训练预检，原四项拟合、已运行的数据及失败日志均保留。用 [replay_probe.py](replay_probe.py) 在第 2 段封存状态复算第 3 段首批训练，分别在默认和严格确定性下记录逐微批损失、各参数组梯度差和实际注意力算子。诊断不更新参数。
- Inkling CRG 的 Lag + SD-LoRA 预检有一个位置生成词在训练端排第三，logit 差 1.23835。使用 [gap_probe.py](gap_probe.py) 对全体间隔大于 1 或前十之外的位置重演原生带缓存的混批生成。重放须与原始请求、首选 token 序列、异常点前十排序及调用记录一致。逐个异常点固定到该位置的完整前缀，比较训练端和服务端的无缓存前向，保留原始结果、只关上轮和关闭全部新增分支三格。每格检查物理输入与写回。记录首选排名和原服务端候选的 log 概率。
- 排查命令为 `"$py" -m experiments.shared_loop.runner queue --phase recheck`。仅在相应预检数据已经存在时运行。诊断与原始记录分开保存，队列成功只表明采集与重演完成，不能自动批准任何例外。
- 单条和混批的差异单独复验。使用 `"$py" -m experiments.shared_loop.runner queue --phase batch` 重现原先的四条混批和单条请求，核对完整输出、重复请求、实际缓存写入、共同前缀及第一次分歧处的前十对数概率。额外的共同前缀强制输入重新预填充四条请求，其活跃行与原缓存解码可能不同。两种路径分开记录。

### 2026-12-24 16:36（北京时间）复算

- 在同一份第 2 段 Ouro 权重上，4 个 MeetingBank 微批分别重复三次反传。两批使用带掩码的高效注意力，两批使用无填充的 Flash Attention。各批重复计算时损失均相同，默认设置下梯度最大绝对差依次为 1.99e−5、2.07e−5、2.09e−5、3.29e−5。开启严格确定性后，重复与算子追踪两种复算的每个训练参数梯度均逐位一致。该实验没有单独替换某一算子。
- 新 Ouro 轨迹统一在 CUDA 初始化前设定 CUBLAS_WORKSPACE_CONFIG=:4096:8，并对拟合检查、短训和正式训练启用 PyTorch 严格确定性模式。旧基线沿用归档训练权重，其训练没有追加这一开关。批次、损失、学习率、优化器与更新数保持原配方。完整重做两项 Ouro 拟合及每一条三阶段预检。正式训练的启动记录绑定发布摘要、训练签名和数值选项，拒绝接续无记录的来源。Inkling 保持原有数值模式。
- Inkling TRACE 和 CRG 的强干预首位置倒数排名变化余弦分别为 0.700 和 0.772，连续响应余弦为 0.883 和 0.942。固定小干预的连续响应余弦为 0.249 和 0.239。弱干预的原始排名报警分别为 0.074 和 0.316。原始比较使用实时解码，追加实验使用相同后缀的整段预填充。两次记录保留。通过层检查并不意味着两引擎逐题等价。

### 2026-12-24 16:51（北京时间）原生停止后的单点例外

在看到短训预检失败后追加这一判定。Ouro CRG 的 Lag + InfLoRA 在第 80 个请求首位，两端均选原生 EOS 0。原始 8 位置探针对所有请求忽略 EOS，所以继续生成。该请求第 2 个位置，缓存 vLLM 选 0，原生端把 0 排在第 12，差 2.75。原始首选 616/640、前十 639/640，保留失败标记。按原生停止规则，同一提示第 3、1、3 段真实重放均只生成一个 0 后停止。包括首个 EOS 的 341 个位置有 330 个首选相同，前十 341/341，最大差 0.5。

独立审查者分别复算原始词序、停止和双端张量。缓存重放核验 2,155,200 个投影位置，重放间隔 0.25。共同前缀重新预填充时，两端首选 19，0 分别排在第 12 和第 2。关闭上轮分支时两端首选 19 和 0，关闭两路后均选 0。原始差异不能归因于单一算子。

例外仅限原生实训权重上严格晚于首个 EOS 的强制续写。同一提示的原生停止输出必须在换权前后与强制生成截至首个 EOS 逐词相同，且两引擎在 EOS 位置同选。出现前十漏选的条件下，截至首个 EOS 的前十必须全部命中、最大差不超过 1、首选命中至少 85%。所有漏选位置逐条绑定缓存重放、物理写入证据和独立审查意见。保留全体位置的原始结果和失败标志。上述恢复、双端验证、原生停止和独立审查均在正式训练前完成。

## 归档及复算

另有[固定底座输入的局部近似检查](../../docs/studies/cross-loop-operators/fixed-inputs.md)，在正式训练之前登记。使用离线冻结输入，与真实推理评测分开。

- [acceptance.py](acceptance.py) 逐题核对原始 8 个位置、前十、首选、差值、实际 Q/V 调用及换权。原始记录中的失败标记不能改写。已有报警的运行必须保留原始诊断、对应双端复测与独立审查说明。层核验同时比较未压缩物理输入，压缩值及输出写回需在本端与显式重算逐元素一致。层证据由两个独立运行的原始张量及各自摘要重算。单独复核某个位置时使用带缓存生成的前十 log 概率与无缓存两端同列概率。
- [sd_report.py](sd_report.py) 从逐次干预的预测重算旧题和新题分数。旧题先在每个旧任务内取均值，再对旧任务等权，最后对切换等权。跨切换区间对同一道题始终复用相同的重抽权重。旧幅度和新方向各自的贡献对调换两因素的先后顺序取平均，二者之和为段末减段初。
- [report.py](report.py) 复核训练与匿名开发审计、原有权重及所有阶段的历史对齐解码，将完整矩阵、训练日志和证据摘要写入本目录的 report 子目录。每项训练核对逐步样本批次、优化器步、epoch、目标 token 数和 CE。外部历史对齐的评分器依然知道生成长度上限。
- [paired.py](paired.py) 读取上一步的矩阵。以相同分词结果及截断后的提示为簇，在任务内重抽 2,000 次，共享各方法和时点的样本索引。重算单题得分、区间、任务对差值的贡献及 CRG 共同即时答对题在末阶段的去向。这些区间不包含训练种子不确定性。
- [stability.py](stability.py) 对刚学完到末阶段的每一题分开统计曾经失答、后来恢复、最终失答、新增正确，以及连续分数的正负部分。另列去空白、格式与按评测列逐项剔除。训练数据和最终检查点保持不变。
- [final_switch.py](final_switch.py) 在看到 TRACE 的 SD-LoRA 切换结果后补充。复算最后一次切换前共同答对的题，在两种方法上分别统计双方保留、仅一方保留与双方失答的数量。分差仍覆盖含连续评分的全部旧任务。
- [whitespace.py](whitespace.py) 对四个整串匹配列只去除首尾空白，独立复算 20 张 TRACE 矩阵的即时、末阶段、净遗忘和末次切换指标。同一提示簇跨方法共用配对权重，分别输出严格、去空白、两种分差之差的区间。第 7 段共同正确集固定为严格计分结果。
- [result_view.py](result_view.py) 复核 40 张矩阵、116 个方法对与 928 个旧题切换分差，按[逐次切换分解](../../docs/studies/cross-loop-operators/cooperation.md#5从完整矩阵拆解旧题变化)重建每个方法对的最终差值。生成可离线查看的 `report/trajectories.html` 和 `report/switch-contributions.csv`。在已安装 Node.js 和 Playwright 的环境中，执行 `node tests/shared_loop_browser.cjs` 可按四种屏幕宽度核对页面中的逐项数值和切换规则。
- [optimization.py](optimization.py) 在固定输入复核后独立重建每次切换的实际保护项，包括入口统计、阻尼及分母。逐步核对裁剪判断，按参数组复算梯度及实际位移。另用相同的方向内积定义测量原生、仅保护、组合三种 SD-LoRA 的旧方向合成范数和余弦。详见[训练复核](../../docs/studies/cross-loop-operators/checks.md#6固定配方的训练复核)。
- [local_sources.py](local_sources.py) 对旧任务和本段新任务分别复算同一冻结输入上的输出变化。报告共享分支相对原方法的幅度，以及 SD-LoRA 内部新增方向与旧幅度的分量。此项[探索性检验](../../docs/studies/cross-loop-operators/fixed-inputs.md#扩展到当期任务的分支变化)在看到部分训练权重后补充，独立于测试和选参。
- [paper_figures.py](paper_figures.py) 使用同一批结果画三组图，分别呈现前 T−1 项刚学完与末阶段的分差、9 个重点方法对的配对区间，以及三种 SD-LoRA 在每次切换中的旧题分数与旧方向范数。前两张图中的净遗忘 L 与减少的遗忘 −ΔL 符号不同。

使用上文相同的环境，从仓库根目录执行下列 CPU 复核。先完成 SD 干预，再运行前两条命令。独立审查通过后运行预检报告。固定输入检验须等正式训练全部完成，主报告及配对分析须等全部正式轨迹及同模式对照完成。

```bash
CUDA_VISIBLE_DEVICES="" "$py" -m experiments.shared_loop.sd_report
CUDA_VISIBLE_DEVICES="" "$py" -m experiments.shared_loop.figures --sd
CUDA_VISIBLE_DEVICES="" "$py" -m experiments.shared_loop.preflight_report
CUDA_VISIBLE_DEVICES="" "$py" -m experiments.shared_loop.fixed_inputs --workers 4
CUDA_VISIBLE_DEVICES="" "$py" -m experiments.shared_loop.optimization
CUDA_VISIBLE_DEVICES="" "$py" -m experiments.shared_loop.local_sources
CUDA_VISIBLE_DEVICES="" "$py" -m experiments.shared_loop.calibration
CUDA_VISIBLE_DEVICES="" "$py" -m experiments.shared_loop.report
CUDA_VISIBLE_DEVICES="" "$py" -m experiments.shared_loop.timing
CUDA_VISIBLE_DEVICES="" "$py" -m experiments.shared_loop.queue_timing
CUDA_VISIBLE_DEVICES="" "$py" -m experiments.shared_loop.paired
CUDA_VISIBLE_DEVICES="" "$py" -m experiments.shared_loop.stability
CUDA_VISIBLE_DEVICES="" "$py" -m experiments.shared_loop.matrix_errors
CUDA_VISIBLE_DEVICES="" "$py" -m experiments.shared_loop.diagnostic_figures matrices
CUDA_VISIBLE_DEVICES="" "$py" -m experiments.shared_loop.final_switch
CUDA_VISIBLE_DEVICES="" "$py" -m experiments.shared_loop.whitespace
CUDA_VISIBLE_DEVICES="" "$py" -m experiments.shared_loop.result_view
CUDA_VISIBLE_DEVICES="" "$py" -m experiments.shared_loop.paper_figures
CUDA_VISIBLE_DEVICES="" "$py" -m experiments.shared_loop.diagnostic_figures trace
CUDA_VISIBLE_DEVICES="" "$py" -m experiments.shared_loop.system_figures
```

[主队列计时复核](queue_timing.py)需要完整的 `formal.queue.log`。本次主实验没有重启任务，复核会拒绝缺少封存记录、失败、重试、顺序错误或同一张 GPU 同时分配给多个进程的日志。输出仅包含从发布时刻起算的相对时间和合计，不含进程号。

## 补充的开发集分支回退

[全部结果](report/rollback.md) · [末阶段干预图](report/rollback-dependence.pdf) · [各条件逐任务得分](report/rollback-tasks.csv) · [运行回执](report/rollback-receipts.json) · [在线日志核验](report/rollback-swanlab.csv)

2026-12-25 17:39（北京时间）完成 20 条轨迹的生成。两次运行进程退出后，使用原计划和相同四卡从已写完的阶段恢复，未完成的阶段重新生成。最终验收核对 132 个完整阶段文件、247,078 次计分生成、46,754 次重放、3,956 个分任务条件、256 个按新旧项计的切换结果和 40 个末阶段关闭对照。按任务等权，另对切换等权。每次重放均与相应的真实阶段输出一致。训练及正式测试权重保持原样。

[实验协议与计数](../../docs/studies/cross-loop-operators/rollback.md) · [权重操作](rollback.py) · [固定队列](rollback_runner.py) · [分数复核](rollback_report.py) · [标量复核](rollback_tracking.py)

复用主队列的已封存检查点。每次切换分别撤回原方法与共享模块的本段变化，SD-LoRA 还拆开旧方向幅度和新增方向。在末阶段分别关闭原方法、整个共享模块或上轮读取，比较同一批开发提示。只读调参片，和主测试、匿名开发审计分开。主队列完成后，沿用前述环境，按以下顺序执行。GPU 队列与主队列共用锁。跟踪进程只上传各切换的汇总分和末阶段分差。私有项目和主训练相同。

启动前核对主队列日志 `formal.queue.log` 的发布摘要与最终验收标志。日志若另存，给第一条命令加 `--formal-log /path/to/formal.queue.log`。每次切换原子写入全部组合、各分支证据及内容摘要，恢复时逐阶段核验。每个模型和基准上传一条汇总记录，TRACE 570 个标量，CRG 710 个。四条记录共 2,560 个标量。

```bash
"$py" -m experiments.shared_loop.rollback_runner queue
CUDA_VISIBLE_DEVICES="" "$py" -m experiments.shared_loop.rollback_report
CUDA_VISIBLE_DEVICES="" "$py" -m experiments.shared_loop.diagnostic_figures endpoints
CUDA_VISIBLE_DEVICES="" "$track" -m experiments.shared_loop.rollback_tracking --upload
CUDA_VISIBLE_DEVICES="" "$track" -m experiments.shared_loop.rollback_tracking
```

## 单检查点 vLLM 请求调度

2026 年 12 月 25 日完成八个检查点、40 段计时与 88,720 个请求的复核。[生成耗时与设备采样](report/throughput.csv)按同一检查点两次计时合并。[判分复核](report/scheduling-scores.csv)保留跨调度和同调度两类对照。相同调度同一位置的 44,360 对重放均一致。合并对原始的 35,488 对中，7,454 对改变文本，2,930 对改变得分。开发调参片负载中每题复制四遍。[同题副本差异](report/scheduling-copies.csv)分别检查每种调度第一轮的四份文本与分数，每个检查点的每道题最多计一次。正式结果继续使用原队列。

[计时协议](../../docs/studies/cross-loop-operators/throughput.md) · [逐请求上限与还原](../../looplora/shared_loop/serving.py) · [执行](throughput.py) · [复核](throughput_report.py)

在主队列日志末行成功验收后执行。工程测量[附加判分复核](scheduling_audit.py)需要全部 8 份完整计时回执，核对 53,232 个跨调度配对和 44,360 个同调度重复配对。每条轨迹只用开发集调参片。保留所有历史方法的主表调度，独立实测连续提交和跨任务合并队列。使用与回退实验相同的单卡锁。日志和逐题摘要在数据盘的 `throughput` 目录中。SwanLab 每个底座和基准一条结果，步骤编号依次对应原始、逐任务补位（仅 Inkling）、合并补位。

```bash
"$py" -m experiments.shared_loop.throughput_runner queue
CUDA_VISIBLE_DEVICES="" "$py" -m experiments.shared_loop.throughput_report
CUDA_VISIBLE_DEVICES="" "$py" -m experiments.shared_loop.scheduling_audit
CUDA_VISIBLE_DEVICES="" "$py" -m experiments.shared_loop.system_figures --queues
CUDA_VISIBLE_DEVICES="" "$track" -m experiments.shared_loop.throughput_tracking --upload
CUDA_VISIBLE_DEVICES="" "$track" -m experiments.shared_loop.throughput_tracking
```
