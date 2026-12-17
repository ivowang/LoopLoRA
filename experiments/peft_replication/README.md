# 跨模型与基准的 PEFT 数据量实验

[三组对照与预算](../../docs/studies/peft-scaling-replication/README.md)给出固定数据、任务次序和三份机器可读清单。程序只读原有实验的模型配方和数据。输出一律写到独立的 `REP_ROOT`。运行状态与最终复核结果分开记录。

## 输入与环境

使用 Python 3.11，PyTorch 2.14.0+cu130，Triton 3.8.0。Ouro 使用 Transformers 4.57.6，Inkling 使用 5.25.1 与 Accelerate 1.13.0。评分使用 rouge 1.0.1 和 sacrebleu 2.6.0。各自加载仓库固定版本的本地快照。每个工作进程只向 CUDA 暴露一张分配到的物理卡。

```bash
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUBLAS_WORKSPACE_CONFIG=:4096:8
export PYTORCH_ALLOC_CONF=expandable_segments:True HF_HUB_OFFLINE=1
# REP_DATA 下含 crg/ 和 extension/trace/。REP_ROOT 单独存放本次的训练和评测。
# LOOPLORA_OURO_SNAPSHOT、INKLING_SNAPSHOT 与 REP_CACHE 由本地环境提供。
study=experiments.peft_replication
python -m "$study.protocol"
CUDA_VISIBLE_DEVICES=5 python -m "$study.preflight" ouro-trace mixed
CUDA_VISIBLE_DEVICES=6 python -m "$study.preflight" ouro-trace cl
CUDA_VISIBLE_DEVICES=4 python -m "$study.precision"
CUDA_VISIBLE_DEVICES=5 python -m "$study.train" ouro-trace mixed
CUDA_VISIBLE_DEVICES=6 python -m "$study.train" ouro-trace cl001
```

预检独立验证初始化、历史冻结、优化器恢复和合并推理，使用的权重全部丢弃。正式训练的混合轨迹取十个点，串行运行编号依次为 `cl001 cl002 cl004 cl008 cl016 cl032 cl064 cl128 cl256 cl512`，各自从底座开始。只读开发集选择规则与原实验一致。每个运行在任务末尾、目标档位和每 128 步保存恢复状态及记录，原子更新最新位置。中断后使用同一命令恢复。

## Ouro 的执行路径

固定四轮、24 层循环核、秩 8。对长短差异大的 TRACE 样本，训练使用 Torch 的变长因果 FlashAttention。每条序列独立设置位置和注意力边界，去掉末端没有下一个预测目标的输入位置，完整保留 EOS 损失。共享 Fisher 仍使用原评分梯度、采样、读出和压缩逻辑，按完整序列和原标定微批计算。序列较长时启用激活重算。

监督更新遵守 16 行和 8,192 补齐位置的微批上限，并在同一微批内进一步限制真实激活长度至 3,840。维持样本顺序，整批只做一次归一化后的梯度累积、一次历史惩罚和一次裁剪更新。两种方法共用同一条确定性计算路径。与原始补齐实现存在浮点归约、注意力内核和微批拆分差异，单独保留数值对照，不能声称两条路径逐位一致。
