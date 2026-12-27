# 已隔离的门控查表试跑

[动机实验](../../../../../../README.md) › [历史实验](../../../../../README.md)

[代码版本](https://github.com/ivowang/LoopLoRA/tree/65f935b/experiments/peft_replication)对应这批记录。两组均在单卡完成了混合、两阶段串行和长输入生成预检。早期 CRG 混合训练另跑到第 60 步。TRACE 混合训练在第一个保存点前中止。两者均未对开发集计分，所有权重、优化器状态和预检记录都与正式训练隔离。

试跑使用官方分组矩阵乘法、仓库相对位置偏置索引与本地门控查表。下表为一张 RTX 5090 上 PyTorch 实际分配显存的峰值，单位 MiB。

| 试跑 | 混合预检 | 串行预检 | 生成压力检查 | 全开发集分批数 |
| --- | ---: | ---: | ---: | ---: |
| [B · CRG](../../../../../../../../experiments/peft_replication/diagnostics/inkling/lookup/inkling-crg/dependencies.json) | [29,512](../../../../../../../../experiments/peft_replication/diagnostics/inkling/lookup/inkling-crg/mixed.json) | [29,368](../../../../../../../../experiments/peft_replication/diagnostics/inkling/lookup/inkling-crg/cl.json) | [29,801](../../../../../../../../experiments/peft_replication/diagnostics/inkling/lookup/inkling-crg/prefill.json) | 28 |
| [C · TRACE](../../../../../../../../experiments/peft_replication/diagnostics/inkling/lookup/inkling-trace/dependencies.json) | [30,008](../../../../../../../../experiments/peft_replication/diagnostics/inkling/lookup/inkling-trace/mixed.json) | [30,663](../../../../../../../../experiments/peft_replication/diagnostics/inkling/lookup/inkling-trace/cl.json) | [28,967](../../../../../../../../experiments/peft_replication/diagnostics/inkling/lookup/inkling-trace/prefill.json) | 41 |

TRACE 串行第 21,428 批的监督位置分为 850、940、511、1,682 和 664 个 token。首次两阶段预检在第 4 个微批反传时显存不足。改用 `save_on_cpu` 在软截断后暂存反传所需的 FP32 张量，保留全部监督项，原先失败的完整批次重新执行通过。其余三个预检的微批均未触发该条件。以上显存数据仅描述此处的试跑版本。
