# 冻结检查点上的方向与跨轮干预

本研究使用 [主实验](../../paper.md) 和 [循环梯度消融](../fisher-paths-seed11/README.md) 的旧检查点。固定底座、已有适配器、任务顺序与原生读出，所有新增操作都在训练结束后完成。没有优化器，也没有新训练轨迹。

## 预先确定的比较

研究对象为种子 11 的 Ouro（4 轮）和 Inkling（3 轮），每套底座各有 7 个 TRACE Order 1 和 9 个 CRG 发布顺序的相邻切换。每次以学完任务 $i$ 的检查点 $W_i$ 为锚，取 $E=W_{i+1}-W_i$。主方向实验统一选用无 Fisher 的逐任务分支轨迹。该轨迹冻结历史分支，所以 $E$ 恰为新增秩 8 分支。旧任务是 $i$，新任务是 $i+1$。到末阶段的累计更新作为压力测试，同一阶段对只计算一次。各个切换的结果依赖同一训练轨迹，不能作为独立训练种子或一条新策略的 BWT。

1. **选择方向**　对每个 Q/V 投影估计 8 个输入方向。比较旧输入因子、激活、末轮局部、末轮逐次平方和、末轮完整、多读出局部、多读出联合、平均预测。每项与自身四个条件随机旋转比较。主要输出为旧任务末轮前向 KL 与新任务参考答案 NLL 增益，还要检查 vLLM 贪心生成。一个干预在旧题和新题上完全相同。
2. **跨轮效应**　同一更新只在一次调用注入或在所有调用注入，所有层同时生效。使用同一个末轮读出，分别度量微小扰动的二阶项及完整更新的实测行为。另取原始 LoRA、O-LoRA、SD-LoRA、InfLoRA 与 Ours 秩 8 各自轨迹比较，保留各自真实检查点间的全部位移。跨轨迹比较是描述性的。
3. **统计单位**　先在参考答案内平均，再按题平均，最后每次切换等权。列表同时保留每个切换、随机旋转重复、配对按题重采样与逐项剔除结果。汇报原始单位，避免合并两种基准的生成分数。

## 数据

[筛选记录](eligible.csv)来自运行前固定的面板。使用两个分词器分别校验，检查 NFKC 与空白归一化后的文本、最大长度 2048 下实际评测前缀、训练及标定截断前缀。排除同基准训练、标定和测试提示后，开发集按 SHA-256 对字符串“3417”加冒号与样本 ID 的拼接排序，跨任务去重，每项取前 128 条。NumGLUE-cm 仅 41 条，其余各取 128 条。分词后未替换题目。每个底座 TRACE 旧侧和新侧各 809 条，CRG 各 1,152 条。相邻切换的两侧会复用同一任务的同一批题。该面板曾用于开发，独立于本次方向估计，结论限于固定训练轨迹上的探索性诊断。

沿用原评测的每任务生成上限及提示截断。教师强制只使用参考答案正文，截到同一上限，不补额外 EOS，保留从提示末位置预测的首 token。方向标定独立使用任务 $i$ 原有的 128 条标定样本，包括原有的 EOS。标定只读取 $W_i$ 和历史任务 $i$。

## 标定

[实现](directions.py)直接在与评测相同的折叠检查点上读每个线性投影的输入和输出。每次调用单独加一个初值为零的临时探针。每个样本、投影和观测独立抽取 8 个输出 Rademacher 探针，所有调用共享同一组符号。只对探针求导，前向状态逐元素与无探针时核对。Inkling 根据每层注意力内部的 cache_offset 记录轮次，包括反向重算。Ouro 和 Inkling 保持各自的原生最终归一化及输出头。

对每个投影，令 $G_{d,t}$ 是读出 $d$ 对调用 $t$ 的 log 概率梯度（经输出符号投影），令 $H_d=\sum_{t\le d}G_{d,t}$。读出集 $S=\{2,\ldots,D\}$。

| 方向 | 输入侧矩阵或定义 |
| --- | --- |
| 自身 A | 上一任务新增的输入因子 $A_i$ 的行空间 |
| 激活 | 全部调用上所有有效位置的输入外积之和，未中心化，Q 与 V 分开 |
| 末轮局部 | $G_{D,D}^\top G_{D,D}$ |
| 末轮逐次平方和 | $\sum_t G_{D,t}^\top G_{D,t}$ |
| 末轮完整 | $H_D^\top H_D$ |
| 多读出局部 | 在 $S$ 中等频取 $d$，计算 $G_{d,d}^\top G_{d,d}$ |
| 多读出联合 | 在 $S$ 中等频取 $d$，计算 $H_d^\top H_d$ |
| 平均预测 | 对 $m=\sum_d p_d/|S|$ 抽样，以同一个 token 在各深度按 $p_d(y)/\sum_j p_j(y)$ 合并得分梯度再取二阶矩 |

每个 Fisher 估计器每个有效目标位置有 6 次观测。三种末轮估计器完全复用相同梯度，保留早期调用的自身项并移除交叉项的对照是逐次平方和。各读出均逐位置抽样。独立按题累积二阶矩，在 FP32 累加完整 Gram，逐投影用 FP64 特征分解得到前 8 维。该诊断采用共同锚点及统一的离线求解，训练中的在线秩 24 压缩与历史正则保持原记录。激活方向仅比较统计量，未实现 InfLoRA 的累积子空间与优化约束。

## 原机复算标定

仓库根目录下使用主实验相同环境。GPU 命令只接受物理卡 0 至 3，对每个进程分别加锁。大型文件在 /data0/ziyi/looplora/loop-interventions-seed11。首次运行先执行以下命令。

~~~bash
d=experiments/loop-interventions-seed11
m=experiments.loop-interventions-seed11
base=/data0/ziyi/looplora
export PYTHONPATH="$PWD:$HOME/.cache/looplora/vendor:$base/crg-deps"
export LOOPLORA_INKLING_SNAPSHOT="$base/models/inkling-2-mini-base"
export HF_HUB_OFFLINE=1 USE_HUB_KERNELS=NO TOKENIZERS_PARALLELISM=false
py=/root/miniconda3/envs/sea/bin/python
"$py" -m "$m.inputs" verify
"$py" -m "$m.inputs" ouro
PYTHONPATH="$PWD" "$base/envs/inkling-mini-vllm035/bin/python" -m "$m.inputs" inkling
"$py" -m "$m.inputs" assemble
"$d/launch.sh" 0 inkling calibrate trace-3 trace-5 --smoke
"$d/launch.sh" 1 ouro calibrate trace-3 crg-1 --smoke
"$d/launch.sh" 0 inkling calibrate
"$d/launch.sh" 1 ouro calibrate
~~~

可在 calibrate 后传入指定切换（如 trace-2 crg-3）分片。重复执行只提交尚未完成的分片，已完成条目使用离线校验。每份方向记录包括输入检查点、代码摘要、标定样本分批、有效 token 数、各投影谱、迹和临时张量文件摘要。
