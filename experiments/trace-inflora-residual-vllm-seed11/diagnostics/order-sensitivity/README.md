# TRACE 四轮顺序敏感性诊断

本目录保存宏均分分解、适配器检查点统计，以及 NumGLUE-cm 的独立推理回放。正式阶段表沿用原评测，加上同协议下缺失的任务补评。 [分析正文](../../../../docs/results/trace-inflora-residual-vllm-seed11/order-sensitivity.md) · [总表](../../../../docs/results/trace-inflora-residual-vllm-seed11/README.md)

| 文件 | 数据 |
| --- | --- |
| [cross-order-summary.json](cross-order-summary.json) | 两种方法的换序差、各任务贡献、检查点几何统计与按题配对重抽样 |
| [evidence/order-1/](evidence/order-1/) | 顺序 1 的两种方法在第五至第八阶段的四轮回放 |
| [evidence/order-2/](evidence/order-2/) | 顺序 2 的两种方法从冻结底座至第八阶段的四轮回放 |
| [first-task-native-shared-control.json](evidence/order-2/first-task-native-shared-control.json) | 顺序 2 首阶段用同一个原生 vLLM 引擎评测两种共享更新 |
| [probe.py](probe.py) | 检查点回放、逐轮系数干预及答案 token NLL |

换序差采用顺序 2 减顺序 1。几何统计用 48 个 Q/V 投影，联合范数为所有投影平方和的平方根。首任务输入基在顺序 1 可用空间中的能量，用前五项训练后保存的 DualGPM 状态求投影并按输入基平方范数归一化。每个投影分别计算，再取均值。

回放沿用四轮推理、NumGLUE-cm 的 24 token 生成上限和原有评分函数。开发集排除与完整测试集提示重复的条目。回放的记分含答对的样本 ID、原始准确率、标准答案 token NLL 及忽略大小写和外围空白的计数。NLL 排除 EOS。顺序 2 的正式第一阶段，两路单任务回放各比正式评分多答对一题，程序在 `official_score_difference` 记录差异。

`full` 保留全部分支。`no_residual` 将所有逐轮系数置零。`own_only` 只保留 NumGLUE-cm 的逐轮系数。`other_only` 只保留其他任务的逐轮系数。四组共享更新及形状固定为同一检查点。

可在一张空闲 GPU 上重跑每个顺序和方法组合。下例为顺序 1 的 Ours。在归档的环境中运行，`artifacts.json` 提供已保存检查点的位置及校验和。

~~~bash
export PYTHONPATH="$PWD:/root/.cache/looplora/vendor"
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=2
bundle=experiments/trace-inflora-residual-vllm-seed11
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0 \
  python "$bundle/diagnostics/order-sensitivity/probe.py" \
  --order order1 --method inflora_residual --output /tmp/trace-order-1-residual-probe.json
~~~

对照共享更新时，使用顺序 2 的首阶段。探针核对两组输入基逐位相同，将两个已保存的共享输出因子分别载入原生 vLLM。输出中的 `full` 对应静态组，`ours_native_shared` 对应 Ours 的共享更新。

~~~bash
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0 \
  python "$bundle/diagnostics/order-sensitivity/probe.py" \
  --order order2 --method inflora --first-task-shared-control \
  --output /tmp/trace-first-task-shared-control.json
~~~
