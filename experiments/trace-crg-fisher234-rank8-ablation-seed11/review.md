# 总秩 8 消融核验

三位新独立评审在启动前核对了六项对照的干预、数据对齐和执行策略。评审后明确保留逐段 QR 对照的全局非负降序投影，并在全共享对照中同时报告单轮秩和逐轮范数。随后复核了训练和 vLLM 的路由与恢复路径、摘要计算、调度租约及具体运行回执。 [方法设计](../../docs/studies/fisher234-rank8-ablation/README.md) · [四种变体的实卡预检](preflight/)

共 11 条重训轨迹和一条完整训练检查点重放。TRACE Fisher(2,4) 的八个历史检查点逐个核对 SHA-256，并使用本轮 vLLM 重新评测。12 组的种子、任务顺序、目标 token 数、优化器更新次数、训练参数预算、每阶段测试样本 ID 均与对应的 Rank 8 主实验匹配。去掉 Fisher 的两条轨迹每阶段的加权历史惩罚均为零。 [锁定配方](configurations/) · [TRACE 重放回执](logs/trace-fisher24-replay.json)

报告核对了 108 个阶段检查点与其四轮评测分片，覆盖 TRACE 的 384 个分数及 CRG 的 600 个分数。CRG 共逐题复算 240,000 个阶段预测，另按各对照各复算 4,000 个冻结预测。TRACE 保留逐任务分数与测试样本 ID 摘要。 [精确分数与文件摘要](report/summary.json) · [TRACE 完整矩阵](report/trace-matrices.md) · [CRG 完整矩阵](report/crg-matrices.md)

六个 TRACE 对照同用本批次生成的冻结四轮参考，宏平均比 Rank 8 主实验高 0.045 点，变化主要来自 MeetingBank 的 +0.413 点。CRG 的两个批次冻结分数与主实验一致。迁移统计使用同一 Rank 8 主实验阶段零。最终、即时和 BWT 由训练完成后的各阶段分数计算。

去掉 Fisher、逐轮 Fisher 和 Fisher(2,4) 在两套任务流上的首阶段适配因子与参照逐张量相同。它们的独立四轮评测在单项任务上观察到至多 0.40 点的 TRACE 分差和 0.50 点的 CRG 分差。独立核验还从 126 份日志复算了生成耗时与 token 数。 [记录的生成工作量](report/summary.md)

按相同检查点和历史锚点对照联合与逐轮二次式。两套任务流的第二阶段在浮点精度内相等。Rank 8 主方法的末阶段联合二次式分别比删去交叉项的值低约 3.6% 和 2.2%。诊断基于保存后的权重位移。训练时的热身和过渡也参与历史正则。 [逐锚点数值与正式生成日志摘要](report/summary.json)

正式调度限制在物理 GPU 0–3。原始评测日志、检查点和逐题生成位于 `/data0/ziyi/looplora/trace-crg-fisher234-rank8-ablation-seed11`。归档保留两批准备回执、调度和十一条训练日志。 [初始调度日志](logs/initial-scheduler.log) · [正式调度日志](logs/complete-scheduler.log) · [SwanLab](swanlab-runs.json)
