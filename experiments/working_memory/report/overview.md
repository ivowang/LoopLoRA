# 跨轮工作记忆的阶段结果

[方法](../../../docs/studies/working-memory/method.md) · [实验协议](../../../docs/studies/working-memory/README.md) · [SwanLab 与日志](../../../docs/guides/swanlab.md#跨轮工作记忆) · [预检](preflight.md)

本页只收录完成全部训练和全量推理并逐题复算的轨迹。当前已核验 7/12 张矩阵，共 369,408 条生成。各方法名链接到对应的完整矩阵、原始精度分数和训练摘要。

TRACE 为严格 OP，CRG 为 pass@1，均为百分制。即时分取对角线平均。BWT 取旧任务最终分减任务刚学完时分数的平均，不计最后一项任务。

| 模型和基准 | 方法 | 最终 | 即时 | 净习得 | BWT | FWT | 生成数 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Ouro TRACE | [Ours + InfLoRA](ouro-trace/wm-inflora.md) | 55.98 | 56.42 | +35.59 | -0.50 | +12.53 | 62,352 |
| Inkling TRACE | [Ours](inkling-trace/wm.md) | 30.32 | 30.73 | +19.97 | -0.47 | +0.34 | 62,352 |
| Inkling TRACE | [Ours + LoRA](inkling-trace/wm-lora.md) | 25.85 | 65.38 | +36.80 | -45.18 | +20.72 | 62,352 |
| Inkling TRACE | [Ours + InfLoRA](inkling-trace/wm-inflora.md) | 63.59 | 63.47 | +47.24 | +0.13 | +6.60 | 62,352 |
| Inkling CRG | [Ours](inkling-crg/wm.md) | 16.050 | 16.150 | +8.775 | -0.111 | +8.194 | 40,000 |
| Inkling CRG | [Ours + LoRA](inkling-crg/wm-lora.md) | 28.750 | 46.950 | +37.050 | -20.222 | +11.000 | 40,000 |
| Inkling CRG | [Ours + InfLoRA](inkling-crg/wm-inflora.md) | 48.325 | 48.225 | +38.275 | +0.111 | +11.056 | 40,000 |
