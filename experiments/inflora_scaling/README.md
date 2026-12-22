# 静态 InfLoRA 与混合 LoRA 的长程训练实验

[实验方案、两条横轴与配对清单](../../docs/studies/inflora-scaling/README.md) · [旧曲线归档](../../docs/studies/inflora-scaling/archive.md)

本目录独立于主实验。运行目录由 INF_ROOT 指定，按方法、底座、基准、完整暴露量或任务前缀分开。模型和数据沿用[已核验的原生环境](../peft_replication/README.md#输入与环境)。设置 REP_DATA、LOOPLORA_OURO_SNAPSHOT、INKLING_SNAPSHOT 与 REP_CACHE。复核原始 Ouro CRG 开发题时同时设置 E1_INPUT_ROOT。每个训练或生成进程只使用指定的一张卡。

在仓库根目录先做 CPU 核对。protocol 读取主实验正式配置，锁定静态方法与数据预算。prefix 检查每个前缀模型在两个预算下的样本顺序、批宽直方图和训练量。

```bash
python -m experiments.inflora_scaling.protocol
python -m experiments.inflora_scaling.prefix
```

## 原生训练

使用 Python 3.11、PyTorch 2.14.0+cu130、Ouro Transformers 4.57.6 或 Inkling Transformers 5.25.1。切换模型时切换对应的环境。沿用已验证的快照、无损冻结权重存储和 TRACE 的 Inkling 词表暂存。原生上下文上限 2,048。Ouro 的每个前向最多 8,192 个补齐位置，CRG 的初始有效批含 15、16 或 17 行，保持原单次前向。Inkling 每个前向最多 2,080 个补齐位置，CRG 至多 16 行，TRACE 至多 8 行。按有效批总监督 token 数归一后再累积梯度。

每套模型与基准先做两次独立预检。每条命令在新进程执行，同一张卡串行。预检训练的结果不用于正式训练。检查包括真实模型的梯度、任务内 AdamW 恢复、InfLoRA 任务切换、零初始化与历史因子保护、长上下文及独立权重合并。LoRA 预检使用仅前三任务的实际混合批。长输入探针用到最长输入及最长答案，不覆盖所有可能的微批组合。预检后固定源码与依赖摘要。

```bash
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=4
export OMP_NUM_THREADS=3 MKL_NUM_THREADS=3 CUBLAS_WORKSPACE_CONFIG=:4096:8
export PYTORCH_ALLOC_CONF=expandable_segments:True HF_HUB_OFFLINE=1
export INF_ROOT=/path/to/new-run
study=experiments.inflora_scaling
tag=ouro-crg
python -B -m "$study.preflight" "$tag" --method inflora
python -B -m "$study.preflight" "$tag" --method lora
python -B -m "$study.train" "$tag" --budget 128000
python -B -m "$study.train" "$tag" --prefix 2
```

四个 tag 分别为 ouro-crg、ouro-trace、inkling-crg、inkling-trace。第一条训练命令按 [budgets.csv](../../docs/studies/inflora-scaling/budgets.csv) 中的九档总预算分别执行。第二条按 [prefixes.csv](../../docs/studies/inflora-scaling/prefixes.csv) 中 reused 为 0 的每个不同 k 执行一次，CRG 为 1 至 9，TRACE 为 1 至 7。同时生成 128k 和 256k 的两个匹配快照。

- InfLoRA 的恢复件包含已合并的历史因子、DualGPM 基底、未完成任务的固定输入和可训练输出、优化器、随机数状态与标定记录。每 128 步及所有阶段末原子提交。训练内核不调用 Fisher。每次标定时单独核对每层的非补齐循环输入总数、方向正交性、历史投影以及更新后的能量覆盖率。
- 普通 LoRA 在同一 k 上只创建一次 AdamW。保存 128k 匹配点后继续，既不重新初始化也不重复计入这段训练量。日志中的 k 是固定任务集合大小，优化器阶段一直是 1。
- 重复执行相同命令时，只从最后一次提交的恢复件继续。可用 --stop 指定一次主动暂停的全局步数。模型快照仅含推理用的低秩因子。每次评测使用独立进程重新加载底座，不读取下一阶段的参数或优化器。
