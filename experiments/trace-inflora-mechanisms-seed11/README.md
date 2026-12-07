# TRACE 的谱路由与历史记忆机制对照

在 Ouro-1.4B 上使用种子 11 和 TRACE 两条官方顺序的前两项。顺序 1 是 C-STANCE → FOMC，顺序 2 是 NumGLUE-cm → NumGLUE-ds。沿用冻结模型快照、48 个 Q/V 投影、秩 8、五遍训练、学习率 \(5\times10^{-4}\)、有效批 16、标定上限 128 和四轮 CE 加 0.2 倍两轮 CE。保持官方八阶段 DualGPM 阈值日程。 [方法设计](../../docs/studies/inflora-mechanisms/method.md) · [已有组合配方](../trace-spectral-inflora-seed11/README.md)

| 对照 | 三臂 | 相同起点 | 主要比较 |
| --- | --- | --- | --- |
| 谱路由 | 共享 0、部分共享 0.5、硬分段 1 | 同一冻结底座，匹配热身与谱优化器 | 首任务两轮开发 NLL 和任务得分，四轮表现作约束 |
| 历史保护 | 激活、逐轮 Fisher、共享权重 Fisher | 同一静态 InfLoRA 首任务检查点，匹配每投影实际保护秩 | 两轮、四轮旧任务 KL，结合新任务即时习得 |

每个深度使用相同的开发样本，最多 256 条，用原评测种子 3417 采样，过滤与测试集规范化提示重复的行。生成用原评分器和任务长度上限。教师强制仅计算有效目标 token 的 NLL 和全词表正向 KL。每个深度以首任务提交状态为教师，在同一批金标签前缀评估第二任务更新后的模型。保留样本级 token 数和损失总量，配对区间按同提示成组抽样。BWT 是两任务前缀中的旧任务得分变化。两条顺序按固定训练种子分别解读。

谱路由报告首任务的两轮改善是否伴随四轮退化，以及第二任务之后的性能与旧任务漂移。额外用各顺序的首阶段硬路由谱做固定权重范数读出对照，记录两个深度的开发 NLL。历史保护报告共享 Fisher 相对两个对照的 KL 差值、第二任务即时得分和归一化的权重增量范数。KL 降低而新任务习得更弱时按保持和可塑性的折衷解读。保留所有对照和负结果。

## 实现与验收顺序

1. 路由扩展沿用谱因子与训练。用 CPU 测试三个终点、谱切换、软归档恢复、等范数干预和旧格式。
2. 实现同批输出探针的逐轮与共参统计、匹配维数的历史替换、首任务归档校验和开发集读出。用 CPU 单测验证跨轮相消、投影有效维数、不可变历史权重与 KL 一致性。
3. 独立审查实现在正式计算前执行。锁定源码、配方和各臂配置。使用同一物理卡依次执行同一对照的三臂。完成后核对训练预算、样本 IDs、保护秩、祖先检查点和指标来源。

## 在原主机运行

在仓库根目录执行。每条命令使用一张卡，组内三臂依次执行。将输出目录指向同一数据盘目录。

~~~bash
source /root/miniconda3/etc/profile.d/conda.sh
conda activate sea
export PYTHONPATH="$PWD:/root/.cache/looplora/vendor"
export CUDA_DEVICE_ORDER=PCI_BUS_ID OMP_NUM_THREADS=2 TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1
study_out=/data0/ziyi/looplora/trace-inflora-mechanisms-seed11-20261205

CUDA_VISIBLE_DEVICES=0 python -m looplora.inflora_study --study routing --order order1 --output "$study_out" &
CUDA_VISIBLE_DEVICES=1 python -m looplora.inflora_study --study routing --order order2 --output "$study_out" &
CUDA_VISIBLE_DEVICES=2 python -m looplora.inflora_study --study memory --order order1 --output "$study_out" &
CUDA_VISIBLE_DEVICES=3 python -m looplora.inflora_study --study memory --order order2 --output "$study_out" &
wait
CUDA_VISIBLE_DEVICES='' python experiments/trace-inflora-mechanisms-seed11/report.py \
  "$study_out" --output "$study_out/summary.json"
~~~

阶段检查点和配对读出保存在数据盘。组目录记录运行配方与源码摘要，可在相同提交和配置下重用提交后的阶段。历史组检查首任务原始归档的 SHA-256，保留实际匹配维数和数值支撑。汇总器复算配对区间，核对有效更新计数、样本身份、阶段摘要及相同历史权重。更新范数按投影计，采用各投影 Frobenius 范数的均方根。

## 结果与归档

训练代码提交为 `6b98a2f`。`reference/` 保留每组的运行配方、各臂阶段得分、逐样本读出和机制诊断。四张卡的进程退出状态及运行日志位于 `logs/`。索引记录数据盘检查点位置、训练提交及两个阶段的 SHA-256。 [机制结果](../../docs/studies/inflora-mechanisms/README.md) · [结构化汇总](report/summary.json) · [检查点索引](artifacts.json) · [评审记录](review.md)
