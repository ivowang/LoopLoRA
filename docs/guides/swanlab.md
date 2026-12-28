# 用 SwanLab 查看 TRACE 与 CRG 实验日志

项目 `loora` 中已归档的 72 条[种子 11 训练记录](../results.csv)均已结束。持续学习主表含 48 条记录，其中 12 条使用[跨轮工作记忆](#跨轮工作记忆)。另外还有 20 条额外对照和 [4 条普通 LoRA 离线混合训练](../../experiments/mixed-lora-seed11/README.md#swanlab)。另有[逐轮混合的离线评测](#相邻阶段的逐轮混合)、[旧状态续算与失答](#旧状态续算与失答)、[旧任务漂移测量记录](#预测与细化漂移)、[冻结检查点干预](#冻结检查点干预)和[长程训练的旧任务保留](#长程训练的旧任务保留)。下方链接按[顺序训练主表与消融](../README.md#主结果与阶段矩阵)的顺序排列。每格打开一条独立记录。可从[基线和容量对照汇总](../../experiments/trace-native-ce-seed11/report/comparison.md)查阅此前九种配置的五项指标和训练资源。

2026 年 12 月 16 日核对时，38 条在线运行的状态均为 `FINISHED`。本轮 27 条轨迹的 1,920 项指标最新值及步数与本地日志一致。另 11 条 Ouro CRG 记录的最终 pass@1 和 BWT 与归档矩阵一致。

2026 年 12 月 17 日核对时，四条混合训练记录的状态均为 `FINISHED`。每条 TRACE 记录包含 39 个指标、3,094 个标量点，每条 CRG 记录包含 67 个指标、4,237 个标量点。合计 14,662 个标量点的步数和值通过[逐点核验](../../experiments/mixed-lora-seed11/README.md#swanlab)。训练和评测曲线使用累计优化步数，`final/*` 的横坐标是原生推理深度。

## 相邻阶段的逐轮混合

2026 年 12 月 28 日，私有项目 `loora` 的分组 `adjacent-ouro-crg-101` 归档了一条 [depth-mix-lora-adam-256k](../../experiments/depth_mix/records/swanlab.json) 离线评测记录。状态为 `FINISHED`，API 逐点核对 204 项指标、1,148 个标量的值与步数。

沿用 [Ouro × CRG 顺序 LoRA](../../experiments/loop_adam/README.md) 的累计训练步数。第 2 阶段对应 3,200 步，此后每 1,600 步一条记录，至第 10 阶段 16,000 步。`new/`、`old/`、`previous/` 对应当前、此前和紧邻上一项的得分。`kept/`、`rescued/`、`broken/` 分别是保留的新题新增正确数、救回的旧题数、改错的旧题数。19 种安排按名称区分，`rank8/` 单列 U75-r8。云端只上传汇总量，主评测和补测分别计时。

[19 种安排的完整结果](../../experiments/depth_mix/report/README.md) · [补充对照](../../experiments/depth_mix/report/rank/README.md) · [匿名逐题档案](../../experiments/depth_mix/records/README.md) · [核对程序](../../experiments/depth_mix/tracking.py)

## 共享跨轮 Q/V 适配

2026 年 12 月 25 日在私有项目 `loora` 中核对了 20 条新增训练及评测记录和 4 条原生 SD-LoRA 开发干预记录。这 24 条记录独立于上面的 72 条历史训练。按分组 `shared-loop-seed11`、实验名前缀 `Shared QV` 或 [CSV 中的运行 ID](../../experiments/shared_loop/report/swanlab.csv) 定位。状态均为 `FINISHED`，52,592 个封存事件、640,400 个标量的步号和数值与本地记录一致。未封存的临时曲线不并入训练统计。

[复现与日志核对](../../experiments/shared_loop/README.md) · [每步本地日志](../../experiments/shared_loop/report/logs/) · [同模式参照](../../experiments/shared_loop/report/overview.md) · [四条原生干预记录](../../experiments/shared_loop/report/sd-swanlab.csv)

同日补充了[四条开发集分支回退记录](../../experiments/shared_loop/report/rollback-swanlab.csv)，状态均为 `FINISHED`。每个底座的 TRACE 记录含 570 个标量，CRG 含 710 个。2,560 个标量的步号和值经在线回读一致。逐题分数与按任务的分解见[本地报表](../../experiments/shared_loop/report/rollback.md)。

[四条 vLLM 调度记录](../../experiments/shared_loop/report/throughput-swanlab.csv)均为 `FINISHED`。两个底座在 TRACE 和 CRG 各一条。Inkling 每条含 120 个标量，Ouro 每条含 80 个标量。合计 400 个汇总标量的步号与数值在线回读一致。[计时、批量和判分](../studies/cross-loop-operators/throughput.md#已完成的调度对照)另附本地逐任务表。在线记录不含逐题文本和 token。

## 旧状态续算与失答

2026 年 12 月 28 日，私有项目 `loora` 的 `continuation-ouro-crg-101` 分组归档了四条离线诊断。每条各 78 项指标、238 个数值。共 952 个数值的步号和记录值经 API 逐点读回核对，状态均为 `FINISHED`。[实验报告](../../experiments/loop_continuation/report/README.md) · [标定和诊断成本](../../experiments/loop_continuation/report/compute.md) · [记录程序](../../experiments/loop_continuation/tracking.py)

| 已有训练轨迹 | 实验名与回执 |
|---|---|
| LoRA | [continuation-lora-adam-256k](../../experiments/loop_continuation/records/lora-adam-swanlab.json) |
| LoRA + 历史响应 | [continuation-lora-penalty-256k](../../experiments/loop_continuation/records/lora-penalty-swanlab.json) |
| InfLoRA | [continuation-inflora-adam-256k](../../experiments/loop_continuation/records/inflora-adam-swanlab.json) |
| InfLoRA + 历史响应 | [continuation-inflora-penalty-256k](../../experiments/loop_continuation/records/inflora-penalty-swanlab.json) |

横轴对应原训练的累计步数。退出标定在每项结束时记一次，下一项完成后的历史风险记在下一边界。第 16,000 步还含终点失答、跨阶段留出预警、逐轮恢复、数值精度和计时汇总。云端只同步汇总量。逐题数值和选择候选的补充计算见 [Git 数值包](../../experiments/loop_continuation/records/README.md)与[复算清单](../../experiments/loop_continuation/report/verified.json)。

另有一条[全词表相加对照记录](../../experiments/loop_continuation/records/addition-swanlab.json)，名称为 `continuation-addition-256k`，状态 `FINISHED`。四条轨迹共用该条记录，按轨迹前缀区分。第 16,000 步共 160 个读回核验值，含首次与终点的三种位置分组、首选类型及额外前向时间。四条主记录的 `offline/all_seconds` 保持原值，新增时间只计入补充记录。五条共核验 1,112 个标量点。[分项计时](../../experiments/loop_continuation/report/compute.md)

## 跨轮优化器

2026 年 12 月 28 日核对了私有项目 `loora` 的 `loop-adam-ouro-crg-101` 分组。10 条训练记录和 2 条评测记录的状态均为 `FINISHED`。记录对应 Ouro-1.4B、CRG 开发集、原生四轮、种子 101、每组 256k 训练题次。训练与生成独立记录，累计优化步数作为横轴。

| 宿主 | 训练记录数 | 训练标量数 | 评测记录 | 评测标量数 |
|---|---:|---:|---|---:|
| 顺序 LoRA | 5 | 138,060 | [loop-adam-lora-scores-256k](../../experiments/loop_adam/records/scores-lora.json) | 645 |
| InfLoRA | 5 | 138,372 | [loop-adam-inflora-scores-256k](../../experiments/loop_adam/records/scores-inflora.json) | 645 |

训练记录名为 `loop-adam-<宿主>-<方式>-256k`。方式为 `adam`、`loop`、`penalty`、`global` 和 `sample`，分别对应原生 Adam、跨轮重组、历史正则、全空间转向和按样本分组。每项首步及每十步上传训练标量。每条训练记录的全部 16,000 步另存于 [Git 日志](../../experiments/loop_adam/records/logs/)。[各组标量数与成本](../../experiments/loop_adam/report/costs.csv)

每条评测记录含 65 个指标。每种更新有十项任务的开发分数和三条汇总曲线。`immediate` 是截至当前阶段各任务刚学完时的平均分，`seen` 是当前模型对这些任务的平均分，`forgetting` 是此前各项相对刚学完时的平均净下降，从第二阶段开始计算。第一阶段只有前两条曲线。所有分数均以百分制计。十组训练与两条评测记录共 277,722 个标量，已逐点从云端读回核对。[逐阶段数值](../../experiments/loop_adam/report/stage-scores.csv) · [完整矩阵](../../experiments/loop_adam/report/matrices.md) · [核验命令](../../experiments/loop_adam/README.md#swanlab)

## 跨轮梯度重组

在私有项目 `loora` 中选择 `lgr-ouro-crg-101` 分组。训练名称为 `lgr-fork-方法-256k` 或 `lgr-stream-方法-256k`。前者只训练第九项，后者复用本机第一项的普通 LoRA 模型，并完成后续任务。全局步号从 12,801 或 1,601 开始。每个断点提交后记录首步、每十步和末步的标量。没有历史约束的对照组不产生求解器指标。

训练分类下的 gain 和 tied_gain 比较同一参数状态、同一批数据上的一阶下降量，scale 为训练实际使用的缩步系数。历史分类下的 risk 是更新前的旧训练题平均锚定距离。正式分数使用 [vLLM 评测矩阵](../../experiments/lgr/report/matrices.md)，训练标量不替代生成评测。项目仅接收配置与标量。训练内容、位置信息、梯度和模型均保存在本地。

每套配对结果审计完成后，`lgr-fork-pass1-256k` 与 `lgr-stream-pass1-256k` 分别记录固定起点切换和完整流的任务分数。各指标以方法名开头。seen 取已见任务均值，old8 固定取前八项。instant 是截至当前的对角均值，net_forgetting 排除当前项。Mixed LoRA 只有第 16,000 步。发布与在线回读分别使用 `bash experiments/lgr/run.sh cpu outcomes fork` 和 `bash experiments/lgr/run.sh cpu outcomes fork --verify`。将 fork 换为 stream 可核验完整流。

[第八至九项生成核验](../../experiments/lgr/records/256000/outcomes-fork.json)覆盖同一 InfLoRA 前缀的八组评测。云端回读 96 条指标序列、192 个标量，与本地归档一致。

[十任务生成核验](../../experiments/lgr/records/256000/outcomes-stream.json)覆盖七个顺序训练模型的全部阶段及 Mixed LoRA 终点，合计 102 条指标序列、914 个标量。单独的[训练记录](../../experiments/lgr/report/training.md)含七组第九项更新和四组完整训练的后九项，分别为 16,422 与 86,460 个标量。以上 11 条训练记录和 2 条评测记录均为 `FINISHED`。共用的历史权重不重复上传训练曲线。

## 历史冲突下的分轮校正

[逐条已核验的训练记录](../../experiments/loop_correction/report/swanlab.csv) · [分组结果及运行链接](../../experiments/loop_correction/report/README.md#训练日志) · [复算与追踪命令](../../experiments/loop_correction/README.md#生成复核与日志)

项目 loora 的 loop-correction-seed101 组记录独立分轮校正。训练器从已提交断点按优化步号记录 CE、梯度范数、冲突行数、局部收益、余量与分轮系数等统计。云端完成后逐序列核验标量，表中给出实际回读的数量。逐题开发集得分和逐步日志在主仓库的数值归档中。

## 跨轮工作记忆

[方法](../studies/working-memory/method.md) · [三组实验协议](../studies/working-memory/README.md) · [复现与追踪命令](../../experiments/working_memory/README.md)

2026 年 12 月 24 日复核了 `loora` 中的 12 条运行。远端状态均为 `FINISHED`，按运行分别核对 472 个指标序列，41,628 个标量点的步数与数值均与本地日志一致。 [逐运行核验记录](../../experiments/working_memory/report/swanlab.csv) · [完整结果](../../experiments/working_memory/report/overview.md)

每条训练轨迹独立记录。`train/` 使用累计优化步，记录每阶段第 1 步及其后每 10 步的训练损失、梯度范数、历史预算和投影情况。`stage/` 汇总每项任务的训练统计。`eval/` 和 `test/` 按训练阶段记录末轮生成分数。阶段训练日志在相应轨迹训练结束后导出，完整的评测指标在全部阶段的推理完成后写齐。

| 方法 | Ouro TRACE | Ouro CRG | Inkling TRACE | Inkling CRG |
| --- | ---: | ---: | ---: | ---: |
| Ours | [SwanLab](https://swanlab.cn/@ziyiwang/loora/runs/looplora_831498794046b2f95a23) · [训练日志](../../experiments/working_memory/report/ouro-trace/wm-training.csv) | [SwanLab](https://swanlab.cn/@ziyiwang/loora/runs/looplora_f877d35e37dbb3b91d15) · [训练日志](../../experiments/working_memory/report/ouro-crg/wm-training.csv) | [SwanLab](https://swanlab.cn/@ziyiwang/loora/runs/looplora_c31f931654eb4438a448) · [训练日志](../../experiments/working_memory/report/inkling-trace/wm-training.csv) | [SwanLab](https://swanlab.cn/@ziyiwang/loora/runs/looplora_570c9587b7c7d686998f) · [训练日志](../../experiments/working_memory/report/inkling-crg/wm-training.csv) |
| Ours + LoRA | [SwanLab](https://swanlab.cn/@ziyiwang/loora/runs/looplora_9d6c5b913a4cfa82bba7) · [训练日志](../../experiments/working_memory/report/ouro-trace/wm-lora-training.csv) | [SwanLab](https://swanlab.cn/@ziyiwang/loora/runs/looplora_d6872360719b3fa5943d) · [训练日志](../../experiments/working_memory/report/ouro-crg/wm-lora-training.csv) | [SwanLab](https://swanlab.cn/@ziyiwang/loora/runs/looplora_34f24b7df0e1c2c8878d) · [训练日志](../../experiments/working_memory/report/inkling-trace/wm-lora-training.csv) | [SwanLab](https://swanlab.cn/@ziyiwang/loora/runs/looplora_8dd70fa2992f6082ca2b) · [训练日志](../../experiments/working_memory/report/inkling-crg/wm-lora-training.csv) |
| Ours + InfLoRA | [SwanLab](https://swanlab.cn/@ziyiwang/loora/runs/looplora_ae29f50e002300eed068) · [训练日志](../../experiments/working_memory/report/ouro-trace/wm-inflora-training.csv) | [SwanLab](https://swanlab.cn/@ziyiwang/loora/runs/looplora_c0f1dd6b72a98d2d644e) · [训练日志](../../experiments/working_memory/report/ouro-crg/wm-inflora-training.csv) | [SwanLab](https://swanlab.cn/@ziyiwang/loora/runs/looplora_35948df412e9d67c7b60) · [训练日志](../../experiments/working_memory/report/inkling-trace/wm-inflora-training.csv) | [SwanLab](https://swanlab.cn/@ziyiwang/loora/runs/looplora_21f21a155c54649b80d5) · [训练日志](../../experiments/working_memory/report/inkling-crg/wm-inflora-training.csv) |

## 主实验

| 方法 | Ouro TRACE | Ouro CRG | Inkling TRACE | Inkling CRG |
| --- | --- | --- | --- | --- |
| LoRA | [TRACE 4 轮](https://swanlab.cn/@ziyiwang/loora/runs/looplora_a42749db63793751ef7d) | [CRG 4 轮](https://swanlab.cn/@ziyiwang/loora/runs/looplora_654b61e10f26afce6e6c) | [TRACE 3 轮](https://swanlab.cn/@ziyiwang/loora/runs/looplora_1afca6108951d1dcccbe) | [CRG 3 轮](https://swanlab.cn/@ziyiwang/loora/runs/looplora_ef551fbc36a5d3ebb43b) |
| O-LoRA | [TRACE 4 轮](https://swanlab.cn/@ziyiwang/loora/runs/looplora_523dd114fdc31607ddc8) | [CRG 4 轮](https://swanlab.cn/@ziyiwang/loora/runs/looplora_29574400aa9b043603cd) | [TRACE 3 轮](https://swanlab.cn/@ziyiwang/loora/runs/looplora_617826ee74d2be749b64) | [CRG 3 轮](https://swanlab.cn/@ziyiwang/loora/runs/looplora_6f128fb9207fd7448463) |
| SD-LoRA | [TRACE 4 轮](https://swanlab.cn/@ziyiwang/loora/runs/looplora_51a97e6a42cb17a87f39) | [CRG 4 轮](https://swanlab.cn/@ziyiwang/loora/runs/looplora_b9530ede6fcc8ae62abd) | [TRACE 3 轮](https://swanlab.cn/@ziyiwang/loora/runs/looplora_86c2043a446c3a1094d6) | [CRG 3 轮](https://swanlab.cn/@ziyiwang/loora/runs/looplora_b610e7e1754583f2b098) |
| InfLoRA | [TRACE 4 轮](https://swanlab.cn/@ziyiwang/loora/runs/looplora_a81fb5f60d588093ad4a) | [CRG 4 轮](https://swanlab.cn/@ziyiwang/loora/runs/looplora_41bb533a8152bf2555e6) | [TRACE 3 轮](https://swanlab.cn/@ziyiwang/loora/runs/looplora_538ee10b258e02482b74) | [CRG 3 轮](https://swanlab.cn/@ziyiwang/loora/runs/looplora_72fe9f589eabc19023ef) |
| HiDe-Prompt | [TRACE 4 轮](https://swanlab.cn/@ziyiwang/loora/runs/looplora_ddb58872b234caed77bc) | [CRG 4 轮](https://swanlab.cn/@ziyiwang/loora/runs/looplora_4da892181e895677716b) | [TRACE 3 轮](https://swanlab.cn/@ziyiwang/loora/runs/looplora_6757c2cf995ebdf77cd8) | [CRG 3 轮](https://swanlab.cn/@ziyiwang/loora/runs/looplora_90ecf30e3245abef907b) |
| CODA-Prompt | [TRACE 4 轮](https://swanlab.cn/@ziyiwang/loora/runs/looplora_d12e8f438fdd60bd60f4) | [CRG 4 轮](https://swanlab.cn/@ziyiwang/loora/runs/looplora_1564ead3013d581d2713) | [TRACE 3 轮](https://swanlab.cn/@ziyiwang/loora/runs/looplora_601b5550121bfacdbfb8) | [CRG 3 轮](https://swanlab.cn/@ziyiwang/loora/runs/looplora_460b07d3f5b85b9e5d82) |
| Final Fisher，秩 8 | [TRACE 4 轮](https://swanlab.cn/@ziyiwang/loora/runs/looplora_45bf3555b1cb5a0a0309) | [CRG 4 轮](https://swanlab.cn/@ziyiwang/loora/runs/looplora_eaafd1f060636e8589b3) | [TRACE 3 轮](https://swanlab.cn/@ziyiwang/loora/runs/looplora_a42b495f6f870ca30336) | [CRG 3 轮](https://swanlab.cn/@ziyiwang/loora/runs/looplora_59960795e608c1398aea) |
| Multi-depth Fisher，秩 8 | [TRACE 4 轮](https://swanlab.cn/@ziyiwang/loora/runs/looplora_2c721439843039735de9) | [CRG 4 轮](https://swanlab.cn/@ziyiwang/loora/runs/looplora_45ea5a7c2e5fbc5befab) | [TRACE 3 轮](https://swanlab.cn/@ziyiwang/loora/runs/looplora_6e6b472f4b35d88ff312) | [CRG 3 轮](https://swanlab.cn/@ziyiwang/loora/runs/looplora_12a312aeb90badc03a72) |
| Multi-depth Fisher，秩 32 | [TRACE 4 轮](https://swanlab.cn/@ziyiwang/loora/runs/looplora_863a39803ffb960c49e0) | [CRG 4 轮](https://swanlab.cn/@ziyiwang/loora/runs/looplora_d63b82a753b6c464ff9a) | [TRACE 3 轮](https://swanlab.cn/@ziyiwang/loora/runs/looplora_64d2781a1467a1cab567) | [CRG 3 轮](https://swanlab.cn/@ziyiwang/loora/runs/looplora_a30c08adfc00569f052e) |

## 秩 8 标定读出对照

两种秩 8 Fisher 基线复用上表中的运行。这里仅列出额外训练的八条记录。

| 方法 | Ouro TRACE | Ouro CRG | Inkling TRACE | Inkling CRG |
| --- | --- | --- | --- | --- |
| 无 Fisher | [TRACE 4 轮](https://swanlab.cn/@ziyiwang/loora/runs/looplora_baf4d08e10085574f412) | [CRG 4 轮](https://swanlab.cn/@ziyiwang/loora/runs/looplora_0912e2aa33eca27baea2) | [TRACE 3 轮](https://swanlab.cn/@ziyiwang/loora/runs/looplora_bca70429b443cb7406b1) | [CRG 3 轮](https://swanlab.cn/@ziyiwang/loora/runs/looplora_f31fd750b7b71a281c5f) |
| Fisher(2,4) | [TRACE 4 轮](https://swanlab.cn/@ziyiwang/loora/runs/looplora_217aaa8fc7704cfbb616) | [CRG 4 轮](https://swanlab.cn/@ziyiwang/loora/runs/looplora_dfad0934bfb0462f5541) | — | — |
| Fisher(2) | — | — | [TRACE 3 轮](https://swanlab.cn/@ziyiwang/loora/runs/looplora_ef1973b7e046b9428db5) | [CRG 3 轮](https://swanlab.cn/@ziyiwang/loora/runs/looplora_e6da4d50c94051662206) |

[统一末轮监督的 27 条记录](../../experiments/trace-native-ce-seed11/swanlab-runs.json)涵盖 Ouro TRACE、Inkling TRACE 和 Inkling CRG。另 11 条来自使用相同末轮监督的 [Ouro CRG 归档](../../experiments/trace-crg-shared-fisher-seed11/report/summary.json)。旧版 TRACE 辅助监督和历史谱分段实验收录在[历史研究线](../archive.md)。

### Inkling 记录来源

[六条训练与评测轨迹](../../experiments/inkling-fisher-ablation-seed11/README.md#swanlab) 分别记录 TRACE 和 CRG 上的无 Fisher、Final Fisher 和 Fisher(2)。Final Fisher 的两条记录已列入[主实验](#主实验)。 [配置及训练入口](../../experiments/inkling-fisher-ablation-seed11/README.md)

2026 年 12 月 18 日，六条记录均为 `FINISHED`。TRACE 三条记录的 7,580 个标量点和 CRG 三条记录的 10,774 个标量点通过逐点核验，另核对了 42 个进度计数器的最终值及步数。 [回读记录](../../experiments/inkling-fisher-ablation-seed11/logs/swanlab-verified.json)

## 循环梯度与预测保留消融

每个配置的链接均指向该轨迹的在线记录。漂移行包括同一设置下的六个秩 8 配置、首任务摘要上的权重更新方向和两次独立的末阶段复测。

| 配置 | Ouro TRACE | Ouro CRG | Inkling TRACE | Inkling CRG |
| --- | --- | --- | --- | --- |
| Final Local | [TRACE · 4 轮](https://swanlab.cn/@ziyiwang/loora/runs/looplora_71347c9df18f838316df) · [本地](../../experiments/fisher-paths-seed11/logs/ouro/trace/final-local.jsonl) | [CRG · 4 轮](https://swanlab.cn/@ziyiwang/loora/runs/looplora_017a92a38340ecb1f854) · [本地](../../experiments/fisher-paths-seed11/logs/ouro/crg/final-local.jsonl) | [TRACE · 3 轮](https://swanlab.cn/@ziyiwang/loora/runs/looplora_ebe48e91df9efd5f8425) · [本地](../../experiments/fisher-paths-seed11/logs/inkling/trace/final-local.jsonl) | [CRG · 3 轮](https://swanlab.cn/@ziyiwang/loora/runs/looplora_5bec996b3af13e1bb4d5) · [本地](../../experiments/fisher-paths-seed11/logs/inkling/crg/final-local.jsonl) |
| Multi-depth Local | [TRACE · 4 轮](https://swanlab.cn/@ziyiwang/loora/runs/looplora_1a584e564c45c55d8fb1) · [本地](../../experiments/fisher-paths-seed11/logs/ouro/trace/multi-local.jsonl) | [CRG · 4 轮](https://swanlab.cn/@ziyiwang/loora/runs/looplora_04abc52705b16d9e0a9b) · [本地](../../experiments/fisher-paths-seed11/logs/ouro/crg/multi-local.jsonl) | [TRACE · 3 轮](https://swanlab.cn/@ziyiwang/loora/runs/looplora_4da43373b37dbcb7dc76) · [本地](../../experiments/fisher-paths-seed11/logs/inkling/trace/multi-local.jsonl) | [CRG · 3 轮](https://swanlab.cn/@ziyiwang/loora/runs/looplora_b56a8c0a0be473d6b5d9) · [本地](../../experiments/fisher-paths-seed11/logs/inkling/crg/multi-local.jsonl) |
| Prediction-only | [TRACE · 4 轮](https://swanlab.cn/@ziyiwang/loora/runs/looplora_5a8d5d8e7c41a3804bba) · [本地](../../experiments/fisher-paths-seed11/logs/ouro/trace/prediction-only.jsonl) | [CRG · 4 轮](https://swanlab.cn/@ziyiwang/loora/runs/looplora_d02211d3b084a0da9c20) · [本地](../../experiments/fisher-paths-seed11/logs/ouro/crg/prediction-only.jsonl) | [TRACE · 3 轮](https://swanlab.cn/@ziyiwang/loora/runs/looplora_2c87e86827810f12d6ce) · [本地](../../experiments/fisher-paths-seed11/logs/inkling/trace/prediction-only.jsonl) | [CRG · 3 轮](https://swanlab.cn/@ziyiwang/loora/runs/looplora_674c7d40683822cffe3c) · [本地](../../experiments/fisher-paths-seed11/logs/inkling/crg/prediction-only.jsonl) |
| 漂移与复测 | [TRACE · 4 轮](https://swanlab.cn/@ziyiwang/loora/runs/looplora_395eb1de3a7ed486350c) · [本地](../../experiments/fisher-paths-seed11/logs/drift/ouro-trace.jsonl) | [CRG · 4 轮](https://swanlab.cn/@ziyiwang/loora/runs/looplora_d96bbf04dbb097caef49) · [本地](../../experiments/fisher-paths-seed11/logs/drift/ouro-crg.jsonl) | [TRACE · 3 轮](https://swanlab.cn/@ziyiwang/loora/runs/looplora_29a7226429514b52e446) · [本地](../../experiments/fisher-paths-seed11/logs/drift/inkling-trace.jsonl) | [CRG · 3 轮](https://swanlab.cn/@ziyiwang/loora/runs/looplora_06a7b8adde9395b45797) · [本地](../../experiments/fisher-paths-seed11/logs/drift/inkling-crg.jsonl) |

12 条训练与评测记录、4 条漂移与复测记录均为 `FINISHED`。前者回读 37,212 个标量点和 84 项最终进度，后者回读 3,000 个标量点，均按步号与本地值核对。复测得分 `terminal_score_*` 使用百分制，`terminal_*_text` 和 `terminal_*_finish` 是变化题数。 [回读核验](../../experiments/fisher-paths-seed11/logs/swanlab-verified.json) · [复测结果](../../experiments/fisher-paths-seed11/report/terminal.md) · [复现协议](../../experiments/fisher-paths-seed11/README.md)

## 预测与细化漂移

[四项漂移实验的 SwanLab 入口](../../experiments/refinement-drift-seed11/README.md#swanlab)依次列出 Ouro TRACE、Ouro CRG、Inkling TRACE 和 Inkling CRG。

2026 年 12 月 17 日，四条测量运行均为 `FINISHED`。[在线逐点核验](../../experiments/refinement-drift-seed11/swanlab-runs.json)覆盖 364 条指标序列、2,912 个标量点。各组依次有 882、1,134、392 和 504 个点。所有步数及指标值与[本地汇总](../../experiments/refinement-drift-seed11/report/overview.md)一致。

2026 年 12 月 18 日，[Inkling 消融的两条测量记录](../../experiments/inkling-fisher-ablation-seed11/README.md#swanlab)均为 `FINISHED`。TRACE 记录 336 个标量点，CRG 记录 420 个，合计 140 条序列。记录包含两种秩 8 Fisher 基线及两组额外对照、首任务位移方向和生成复测。各序列的取值和步数均已[回读核验](../../experiments/inkling-fisher-ablation-seed11/logs/swanlab-verified.json)。

每个链接覆盖同一底座和任务流在该批次测量的各方法。横轴为训练阶段 $k$，首个可比较阶段为 2。对每项旧任务，将学完该任务时的读出与阶段 $k$ 的读出逐题比较，再对 $k-1$ 项旧任务等权平均。每种方法在该阶段全部旧任务测完后写入。

查看 `R/<方法>` 可比较细化漂移，`M/<方法>` 是深度平均预测的漂移，两者之和为 `J/<方法>`。末轮 KL 在 Ouro 为 `L4/<方法>`，在 Inkling 为 `L3/<方法>`。这里的漂移单位是 nat，论文表格使用 $10^{-3}$ nat。Ouro 的 `direction_*` 和 `weight_norm_squared` 由首阶段权重与历史摘要独立计算。[测量定义与复算程序](../../experiments/refinement-drift-seed11/README.md)

## 冻结检查点干预

在项目 loora 中另有四条[冻结检查点干预](../../experiments/loop-interventions-seed11/report/overview.md)记录。每一步对应学完任务 $i+1$ 的阶段编号。TRACE 从 2 至 8，CRG 从 2 至 10。记录包含旧 KL、新题增益、完整步长与逐轮导数、五档生成、旧方向重合、位移移植、方法对排序与数值核查。Ouro 另含同一引擎内的生成复测。四条记录均为 FINISHED，10,336 个标量的横轴和值均已与本地表格逐项核对。 [记录摘要](../../experiments/loop-interventions-seed11/swanlab-runs.json) · [记录和回读](../../experiments/loop-interventions-seed11/README.md#记录与回读)

| 设置与运行链接 | 相邻切换 | 指标数 | 标量点数 |
| --- | ---: | ---: | ---: |
| [Ouro TRACE](https://swanlab.cn/@ziyiwang/loora/runs/looplora_89d855e3912062cff08b) | 7 | 331 | 2,317 |
| [Ouro CRG](https://swanlab.cn/@ziyiwang/loora/runs/looplora_065805cf63466978cba8) | 9 | 331 | 2,979 |
| [Inkling TRACE](https://swanlab.cn/@ziyiwang/loora/runs/looplora_caf4f67aa114dd18641c) | 7 | 315 | 2,205 |
| [Inkling CRG](https://swanlab.cn/@ziyiwang/loora/runs/looplora_518e4d551b251c654d4f) | 9 | 315 | 2,835 |

## 长程训练的旧任务保留

2026 年 12 月 23 日，[长程训练研究](../studies/long-training-retention/README.md)的 9 条测量记录均为 `FINISHED`。共计 663 条指标序列、3,106 个标量点。已按横轴和数值[逐点回读核验](../../experiments/long_training_retention/report/swanlab.json)。这些记录使用开发集与种子 101，独立于前述 72 条训练记录。

每个链接为一组预算曲线。横轴为监督样本暴露次数。对照[预算与阶段表](../../experiments/long_training_retention/report/overview.md)读取 `mean/A`、`mean/P` 和 `mean/F`，分别表示刚学完的均分、终点均分及净遗忘。前两列来自同一批本机复测。第三列是原机上的独立完整阶段评测。

| 设置 | Multi-depth Fisher | 静态 InfLoRA | 静态 InfLoRA 原机 128k 与 256k |
| --- | ---: | ---: | ---: |
| Ouro × TRACE | [508 点](https://swanlab.cn/@ziyiwang/loora/runs/looplora_d946487322aad892ef40) | [120 点](https://swanlab.cn/@ziyiwang/loora/runs/looplora_e83e488f9aabd47f543b) | — |
| Inkling × TRACE | [432 点](https://swanlab.cn/@ziyiwang/loora/runs/looplora_6f83f840577a47465c35) | [80 点](https://swanlab.cn/@ziyiwang/loora/runs/looplora_372a276bb110919d89e3) | — |
| Ouro × CRG | [570 点](https://swanlab.cn/@ziyiwang/loora/runs/looplora_a27c296597dcb90b67d4) | [322 点](https://swanlab.cn/@ziyiwang/loora/runs/looplora_293ba243667d21de994c) | [274 点](https://swanlab.cn/@ziyiwang/loora/runs/looplora_90b43ecac9f96621e5e8) |
| Inkling × CRG | [570 点](https://swanlab.cn/@ziyiwang/loora/runs/looplora_65ba874d3191ec1411ec) | [230 点](https://swanlab.cn/@ziyiwang/loora/runs/looplora_6c1664a5396bc4dff680) | — |

## 记录口径

TRACE 主表的最终 OP 读取 `final/trace_macro`，CRG 的宏平均 pass@1 读取 `final/pass_at_1_macro`，两者均以百分制记录。TRACE 的 `final/pass_at_1_macro` 只汇总其中适用的准确率任务。

下表列出顺序训练的图表区和横轴。

| 图表区 | 记录内容 | 横轴 |
| --- | --- | --- |
| Training | 主损失、辅助损失、历史惩罚、梯度范数和累计优化步 | 训练日志位置，保留重试的观测 |
| Training stages / Joint Fisher / InfLoRA / HiDe-Prompt calibration | 阶段训练摘要及各方法可用的标定统计 | 训练阶段 |
| Inference depth | TRACE OP 或 CRG pass@1、逐任务分数及适用的格式有效率 | 训练阶段，冻结底座记为 0 |
| Final scores by depth | 终点成绩、即时分数、BWT 和 pass@1 | 推理深度 |
| Progress | 预检、冻结参考、训练和评测的已完成数量 | 完成数量累计 |

评测作业可以乱序完成。某阶段的全部测试任务及前序阶段数据齐备后，得分曲线补上该阶段。Ouro 主比较在深度 4，Inkling 主比较在深度 3。跨方法比较每阶段的监督 token 总量时使用 `stage/tokens`。`train/target_tokens` 在顺序训练的低秩方法中按阶段累计，在 prompt 方法中按当前优化步记录。

离线混合 LoRA 的 `train/target_tokens` 记录当前一步的监督 token，`train/cumulative_target_tokens` 记录从训练开始到当前步的总量。`train/batch_loss` 是当前有效批的交叉熵，`train/loss` 是截至当前步按监督 token 数加权的累计平均。混合训练没有任务到达顺序，评测曲线按累计优化步数对齐，不记录 BWT 或 FWT。

## 启动追踪

离线混合训练使用[独立追踪器与核验命令](../../experiments/mixed-lora-seed11/README.md#swanlab)。顺序训练从仓库根目录使用装有 SwanLab 0.10.7 的 Python，传入已经准备好的实验输出目录。追踪器启动时读取已有的配置。选参完成后可追踪整个主实验目录，也可使用 `--trajectory trace/hide-prompt` 跟踪指定轨迹。

~~~bash
output=/data0/ziyi/looplora/trace-native-ce-seed11/ouro
swanlab_python=/root/.cache/looplora/swanlab-venv/bin/python
"$swanlab_python" -m experiments.swanlab_tracking "$output" --trajectory trace/ours-rank8
~~~

追踪器读取当前终端的 SwanLab SDK 登录会话。使用 `--mode offline` 可将 SwanLab 原生日志写在 `$output/swanlab/offline`。登录后，用相同输出目录重新启动在线追踪即可读取之前的原始指标，运行 ID 保持一致。在线重启沿用同一运行并保留已有记录。 [SwanLab 初始化与恢复](https://docs.swanlab.cn/en/api/py-init.html) · [SwanLab 登录](https://docs.swanlab.cn/en/api/cli-swanlab-login.html)

`--once` 记录当前快照并退出。持续追踪在对应的全部评测完成后结束。批量启动时，每条轨迹的终端输出存为相应目录下的 `tracker.log`。直接使用 `--trajectory` 时，进度打印在当前终端。
