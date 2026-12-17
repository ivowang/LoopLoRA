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

## 评测与证据

```bash
python -m experiments.peft_replication.dependencies ouro-trace
python -m pytest -q experiments/peft_replication/test_protocol.py
CUDA_VISIBLE_DEVICES=4 python -m experiments.peft_replication.decode
```

评测只读取 `latest.json` 已确认的记录。每次查看一档时核对当前提交链、批次、监督 token、历史分支和评测模型哈希。仍在写入的档位在下次执行时补齐。主评经 AdapterBank 合并，用同一批 1,683 道开发题，按长度稳定排序，在 64 行和 24,576 个位置的约束内分批。重放重新载入冻结底座，在每个目标上独立计算 FP32 的 B@A 并加回原权重，经 `generate_batched` 重做原生四轮贪心解码。每个任务保存原文、题号、分数和哈希。报告只采用通过重放核对的模型。

### 初始数值核对

[两阶段预检](preflight/ouro-trace/cl.json)与[混合预检](preflight/ouro-trace/mixed.json)均验证了同一初始化、恢复后的下一步梯度与参数、独立合并及生成。[环境与依赖](preflight/ouro-trace/dependencies.json)记录了固定快照和源代码摘要。

比较[同一初始化的四个真实批次](preflight/ouro-trace/precision.json)。序号均指相应的完整 512k 训练日程。两种实现都监督完整答案和 EOS。下表中的分数为更新前的 token 平均交叉熵，仅用于数值核验。

| 批次 | 原生补齐 | 原生同微批 | 正式去补齐 | 两实现梯度余弦 | 去补齐重复梯度余弦 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 串行 1 | 5.227171 | 5.227171 | 5.238684 | 0.9985 | 1 |
| 串行 20,981 | 1.447028 | 1.447028 | 1.447320 | 0.8704 | 1 |
| 混合 1 | 2.022464 | 2.022464 | 2.023396 | 0.6019 | 1 |
| 混合 16,144 | 1.173810 | 1.174421 | 1.173850 | 0.9070 | 1 |

混合第 1 步的原生和去补齐实现均拆为 5、4、4、3 行。即便交叉熵相近，梯度也可能明显不同，单靠拆批无法解释差异。两次正式路径的损失和梯度逐位相同。互换两个样本的前后次序以及仅改写前一条输入，后一条隐藏状态逐位不变。两个独立样例的第 4 轮随机评分探针相对原生路径的梯度余弦为 0.9974 和 0.9819。以上数值限于检查点所列的输入，不能用来保证整条训练轨迹不受实现影响。

### 首个混合批次的逐项复核

在同一初始化下，把 16 行按正式的 5、4、4、3 分组。只反传，不更新。下表每一行沿用上一行的改动，全部用原批的监督 token 数作分母。[程序](precision_layers.py)与[逐微批结果](diagnostics/ouro-trace/mixed-1.json)列出所有两两对照。

| 实现 | 平均交叉熵 | 对原生梯度余弦 | 对正式梯度余弦 |
| --- | ---: | ---: | ---: |
| 原生补齐 SDPA | 2.022464 | 1 | 0.6019 |
| 仅注意力改用独立变长序列，忽略无后继的末尾位置 | 2.022223 | 0.6118 | 0.9829 |
| 所有层均去补齐，保留原生 HF 块 | 2.021934 | 0.5939 | 0.9841 |
| 合并投影并用自定义旋转和门控，保留原生 RMSNorm 公式 | 2.021934 | 0.5945 | 0.9843 |
| 正式路径，含融合 RMSNorm | 2.023396 | 0.6019 | 1 |

保留原生块、仅改变注意力时，四个微批相对原生梯度余弦依次为 0.8845、0.2875、0.9972、0.9548。第二个微批的梯度范数从 0.277 变为 0.089。差异在换注意力这一步已经出现。此处同时涉及不同的掩码表示、有效长度、计算内核和 BF16 舍入，未单独分解这几项原因。两臂均固定使用相同的训练实现，推理仍使用原生后端。结果只支持当前实现下的对照。

```bash
CUDA_VISIBLE_DEVICES=4 python -m "$study.precision_layers"
```
