# 双秩主实验核验

Rank 8 和 Rank 32 使用同一份 `looplora/` 运行源码。两条 Rank 32 轨迹都从冻结 Ouro-1.4B 开始。独立核对了两种秩的锁定配置、数据清单、运行源码摘要和阶段零评测。除秩和输出路径外，配置逐项相同。两个 benchmark 的冻结阶段零文件字节一致，CRG 的十个冻结预测文件也逐个核对了 SHA-256。 [Rank 32 配置与日志](README.md) · [Rank 8 核验](../trace-crg-fisher234-rank8-seed11/review.md)

每个谱分段配置适配 48 个 Q/V 投影。总秩 8 的每阶段可训练参数为 1,573,248，总秩 32 为 6,292,992。两者使用同一批监督和标定样本，联合 Fisher 探针宽度为 8，摘要秩为 24。训练使用种子 11，评测由四轮 vLLM 0.18.0 贪心生成。

CRG 的 Rank 32 轨迹完成 3,000 次更新和 865,647 个监督目标 token，逐阶段与 Rank 8 一致。核对了全部 10 个正式检查点，并进行了 2,160 次历史分支及 Fisher 摘要的逐张量比较。480 个新分支均保有 32 个正谱分量，每轮 8 个。核验覆盖完整 10×10 矩阵、测试样本 ID 和检查点摘要，并逐题复算了 40,000 个阶段预测与 4,000 个冻结预测。 [训练日志](logs/crg-train.log) · [检查点核验](logs/crg-training-audit.json)

TRACE 的 Rank 32 轨迹完成 2,220 次更新和 2,199,155 个监督目标 token，逐阶段与 Rank 8 一致。核对了 8 个正式检查点，并进行了 1,344 次历史分支及 Fisher 摘要的逐张量比较。1,536 个谱段中，1,535 个含 8 项正谱分量，FOMC 有一个第四轮的谱段含 7 项。全部标定读出的目标 token 数逐阶段与 Rank 8 一致。 [训练日志](logs/trace-train.log) · [检查点核验](logs/trace-training-audit.json)

主结果汇总用同一冻结参考重算迁移指标。汇总测试核查了新增一组 Ours 后的两套矩阵计数、模型与 vLLM 标识、配置对齐、训练预算和峰值可训练参数。 [主结果及溯源](report/main-summary.json) · [六个基线的归档核验](../trace-crg-seven-methods-seed11/review.md)

Rank 32 的完整评测日志、检查点与 CRG 逐题预测位于 `/data0/ziyi/looplora/trace-crg-fisher234-rank32-seed11`。调度日志记录 GPU 0–3 上的启动和退出。 [调度日志](logs/scheduler.log) · [准备回执](logs/rank32-preparation.json)
