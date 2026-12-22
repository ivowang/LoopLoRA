# 静态 InfLoRA 与混合 LoRA 的长程训练实验

[实验方案、两条横轴与配对清单](../../docs/studies/inflora-scaling/README.md) · [旧曲线归档](../../docs/studies/inflora-scaling/archive.md)

本目录独立于主实验。运行目录由 INF_ROOT 指定，按方法、底座、基准、完整暴露量或任务前缀分开。模型和数据沿用[已核验的原生环境](../peft_replication/README.md#输入与环境)。设置 REP_DATA、LOOPLORA_OURO_SNAPSHOT、INKLING_SNAPSHOT 与 REP_CACHE。复核原始 Ouro CRG 开发题时同时设置 E1_INPUT_ROOT。每个训练或生成进程只使用指定的一张卡。

在仓库根目录先做 CPU 核对。protocol 读取主实验正式配置，锁定静态方法与数据预算。prefix 检查每个前缀模型在两个预算下的样本顺序、批宽直方图和训练量。

```bash
python -m experiments.inflora_scaling.protocol
python -m experiments.inflora_scaling.prefix
```
