# TRACE 顺序 2，种子 11

本组使用 TRACE 原论文附录表 26 的任务顺序。NumGLUE-cm → NumGLUE-ds → FOMC → 20Minuten → C-STANCE → Py150 → MeetingBank → ScienceQA。五个方法分别从同一冻结 Ouro-1.4B 快照开始顺序训练。 [TRACE 原论文](https://arxiv.org/html/2310.06762#:~:text=Different%20Order) · [数据清单](../trace-order1-seed11/trace-manifest.json)

配置逐项继承顺序 1 主表。运行配置改变任务顺序和归档路径，五种方法沿用选定的学习率和各自的算法设置。每任务训练五遍，有效批 16，输入最长 2,048 token，每微批最多 8,192 个填充后 token。监督目标为深度 4 的 CE 加 0.2 倍深度 2 的 CE。各方法使用相同的 48 个 Q/V 投影和每任务每投影秩预算 8。 [配置](configs/) · [配置与数据摘要](provenance.json) · [顺序 1 设置](../../docs/experiments.md)

训练阶段随机数沿用 `seed * 1009 + stage`。同顺序的五个方法逐阶段共享种子与批次，跨顺序的阶段位置变化会改变样本分组和填充量。两个顺序共用训练、标定和测试切分，以及同一冻结参考。 [冻结参考](../trace-order1-seed11/frozen-reference.json)

四张卡分别启动谱分段 LoopLoRA、SD-LoRA、O-LoRA 和 InfLoRA。顺序 LoRA 在首张空闲卡启动。其余空闲卡评测已提交检查点。深度 4 保留完整测试，深度 2 使用既有配对面板。每种方法评测 65 个训练阶段得分单元。

在仓库根目录和已准备的模型、数据环境中运行。下列配置记录原实验路径。 [环境与数据准备](../../docs/reproduction.md)

```bash
export PYTHONPATH="$PWD:${PYTHONPATH:-}"
python experiments/trace-order2-seed11/launch.py
```
