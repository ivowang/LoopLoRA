# Ouro 的同一引擎复测

[实验总览](overview.md) · [复测协议](../README.md#补充检查--在同一次生成中复测全部幅度) · [首次生成与匹配](score-matching.md)

Ouro TRACE 的七次相邻切换已完成逐题复核，CRG 仍在运行。每次切换在同一引擎进程中完成 165 个状态和两个重复端点。TRACE 复测共 270,206 条输出，含 3,236 条首尾重复记录。重复记录的文本、停止原因及得分均一致。

复测使用原教师强制曲线和新生成的逐题结果重新估计匹配概率。联合干预的旧 KL 低于原更新的次数在 50% 新任务增益时为 7/7，在 80% 时为 5/6。相应旧题净分差为 +0.31 和 −0.78 个百分点。

[生成核验](replication/ouro-trace/verification.json) · [逐条差异](replication/ouro-trace/changes.csv) · [匹配](replication/ouro-trace/score_matched.csv) · [拟合敏感性](replication/ouro-trace/sensitivity.csv)
