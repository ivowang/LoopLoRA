# 同一 token 的跨轮 Q/V 适配实验

[方法](../../docs/studies/cross-loop-operators/method.md) · [宿主规则](../../docs/studies/cross-loop-operators/cooperation.md) · [研究计划](../../docs/studies/cross-loop-operators/protocol.md) · [工程验收](../../docs/studies/cross-loop-operators/checks.md)

## 2026-12-24 执行记录

- [x] 低秩历史项与真实宿主映射。将数值及各因子梯度逐项与显式小矩阵核对。
- [x] 原生前向和反向、无任务号的缓存、真实输入统计。核对检查点重算与保存恢复。
- [ ] 复用原数据清单、批次、原生末轮 CE 和原有三种方法的训练规则，核算逐步样本及 token。
- [ ] vLLM eager 按物理 Q/V 投影注入，校验预填充、逐 token 解码、混批和换权重。
- [ ] 全新独立审查者检查实现、协议、数据、报告与运行脚本，关闭阻断问题后做真实网络验收。
- [ ] 按下表完成标准预算训练，封存阶段权重和逐步日志。按同权重生成全任务矩阵，复算逐题变化。
- [ ] 归档运行清单、实际预算、例外、失败、配对结果及完整矩阵。

## 首批固定配方

| 处理 | 学习的映射 | 对照 |
|---|---|---|
| Lag + SD-LoRA | 共享跨轮模块与原生 SD-LoRA 同训 | SD-LoRA、只保护 SD-LoRA |
| Lag | 独立共享跨轮模块 | 普通 LoRA、Single、Now2 |
| Lag + LoRA | 模块与普通 LoRA 同训 | 普通 LoRA、Single |
| Lag + InfLoRA | 模块与原生 InfLoRA 同训 | InfLoRA、只保护 InfLoRA |

主线均对两路总映射施加 Joint。每行各跑 Ouro 四轮和 Inkling 三轮 × TRACE 顺序 1 与 CRG 发布顺序。种子 11，使用预登记中心值，新增模块秩 5、学习率 0.0003、缩放 1、历史系数 1。首次使用零输出初始化，跨阶段不清零。每段按原设定重建优化器并用该段 128 条以内的标定样本更新统计。普通 LoRA 秩 8，组合组另计原有方法参数。前向和生成均无任务路由。

标准预算 TRACE 每项 5 遍，CRG 每项 3 遍。每行共 10,440 步，历史对齐解码每行 204,704 次生成，固定用每段最后一次更新。四行合计 41,760 步、818,816 次生成。所有比较按模型和数据集拆分。单种子固定配方、开发网格、解释性消融和长程扩展分开登记。不能从前者推断已调优、跨种子稳定或长程遗忘已解决。

## 审查记录

- 独立复算了当前映射和历史目标，覆盖显式输入协方差、SD 旧幅度、当前方向、InfLoRA 局部零可用秩、带宿主和无宿主状态。FP32 梯度最大绝对误差 2.79e−8，FP64 为 2.43e−17。入口近相消时使用一次 FP64 低秩收缩。按形状分组前检查全部 SD 幅度对象，额外拒绝损坏或非有限的因子和错误广播的掩码。
- 训练审查中增加两次真实的独立重放。推理审查中增加双向换权与分片摘要校验。两位没有参与实现的审查者分别核对真实底座源码，同意启动受控预检。首轮签名与执行记录见数据盘 preflight 目录，正式运行须另查实测回执。
- 旧 SD-LoRA 对照使用各切换历史权重，四格外额外真实重放一次入口以核对恢复。按题绑定输出、原生停止、全词表同前缀 KL 和答案 NLL，另报 2,000 次配对重抽的条件区间。

## 实现与复核

采用 PyTorch 和单卡 vLLM。正式启动前在仓库根目录执行 `python -m pytest -q tests/test_shared_loop*.py`。训练与推理环境沿用 [WM 实验](../working_memory/README.md)，无提示编码和任务路由。权重、预测和大日志存放在数据盘。SwanLab 项目为 `loora`。仅使用本机空闲 GPU 0–3。

## 运行与验收约定

研究方案中的五点完整调参网格，单独对独立版四格及 Single 就需约 302 GPU 小时。先执行四条主线、SD-LoRA 的逐次干预和成对对照，固定中心配方，不用测试结果决定权重、超参或后续条件。将单种子可行性结果与后续网格、重复、匿名解码、长程曲线严格分开。首次固定配方沿用原评测器按任务预留 12–192 token，只能检验模型内部无编号。覆盖全部任务的生成不等同于匿名解码。每个方法均按任务等权，保留每个阶段的每个任务成绩。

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
export PYTHONPATH="$PWD:/root/.cache/looplora/vendor:/data0/ziyi/looplora/crg-deps"
export LOOPLORA_INKLING_SNAPSHOT=/data0/ziyi/looplora/models/inkling-2-mini-base
py=/root/miniconda3/envs/sea/bin/python
ink=/data0/ziyi/looplora/envs/inkling-mini-vllm035/bin/python
CUDA_VISIBLE_DEVICES="" "$py" -m pytest -q tests/test_shared_loop*.py
CUDA_VISIBLE_DEVICES="" "$py" -m experiments.shared_loop.panel ouro
CUDA_VISIBLE_DEVICES="" PYTHONPATH="$PWD" "$ink" -m experiments.shared_loop.panel inkling
CUDA_VISIBLE_DEVICES="" "$py" -m experiments.shared_loop.panel join
"$py" -m experiments.shared_loop.runner queue --phase preflight
"$py" -m experiments.shared_loop.runner queue --phase sd
"$py" -m experiments.shared_loop.runner queue --phase formal
```

主队列默认四条主线。启动正式队列前锁定配置集合、源码、模型和分词器文件摘要、20 份基线记录、开发面板摘要和验收回执。同一套审计名单在每条轨迹完整训练结束后用末阶段权重独立评估一次，先在全部任务中按提示 token 摘要混排，每题统一预留 192 个生成 token，再按外部任务归属计分。整批 16 条轨迹全部写入审计回执、统一复核通过后才开始历史对齐的测试和基线复测。未根据任何留出或测试输出选择配方。

[同模式基线](controls.py)以原始检查点补测 Ouro 的 SD-LoRA、Final Fisher 和 Multi-depth Fisher，按 TRACE 每两行、CRG 每五行重建 vLLM。普通 LoRA 和 InfLoRA 的 Ouro 同模式结果复用[既有 eager 复测](../working_memory/report/ouro-eager/README.md)。Inkling 基线使用既有 eager 结果。完成后对全矩阵校验文件、原始样本 ID 和结束原因，再从逐题预测独立计分。

追加对照时在预检和正式命令末尾都指定相同 `--arms` 列表，例如 `--arms protect-sd-lora single now2 protect-inflora`。首批已完成的 fit 检查在实现签名相同时复用。

```bash
CUDA_VISIBLE_DEVICES="" /root/.cache/looplora/swanlab-venv/bin/python -m experiments.shared_loop.tracking --sd
```

SwanLab 主曲线使用已封存阶段的标量，尚在进行的阶段以单独的 attempt 编号显示。SD-LoRA 的诊断记录只上传各切换的新旧题汇总指标。
