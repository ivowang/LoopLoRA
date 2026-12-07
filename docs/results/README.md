# TRACE 实验结果索引

所有结果使用 Ouro-1.4B 和种子 11。打开实验条目可查阅对应的模型方法、训练顺序和评测口径。

| 比较 | 训练范围 | 结果 |
| --- | --- | --- |
| 逐轮残差 InfLoRA 与静态 InfLoRA，vLLM | 两顺序各八任务 | [总表](trace-inflora-residual-vllm-seed11/README.md) · [顺序 1 阶段矩阵](trace-inflora-residual-vllm-seed11/order-1-stage-task-matrices.md) · [顺序 2 阶段矩阵](trace-inflora-residual-vllm-seed11/order-2-stage-task-matrices.md) · [顺序敏感性](trace-inflora-residual-vllm-seed11/order-sensitivity.md) |
| 谱分段 LoopLoRA 与顺序 LoRA、O-LoRA、InfLoRA、SD-LoRA | 两顺序各八任务 | [顺序 1](trace-order1-seed11.md) · [顺序 2](trace-order2-seed11.md) |
| 谱分段 InfLoRA 与静态 InfLoRA | 两顺序各八任务 | [结果](trace-spectral-inflora-seed11.md) |
| 可学习谱路由、全共享与逐轮整体增益 | 两顺序各八任务 | [结果](trace-learned-routing-seed11.md) |
| 部分共享谱路由与读出敏感的历史保护 | 两顺序各前两个任务 | [结果](trace-inflora-mechanisms-seed11.md) |
| SD-LoRA 移植与检查点诊断 | 五方法对照中的 SD-LoRA | [审计](sd-lora-audit.md) |
