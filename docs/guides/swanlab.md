# 用 SwanLab 查看 TRACE 与 CRG 实验日志

主实验新训的五条轨迹已同步到项目 `loora`，包括 TRACE 的两个 prompt 方法，以及 CRG 的两个 prompt 方法和普通 LoRA。每条轨迹有独立的运行链接，同一个实验输出的运行归在一组。论文分数和历史复用记录以实验归档为准。 [五条 SwanLab 运行](../../experiments/trace-crg-seven-methods-seed11/swanlab-runs.json) · [训练与评测日志](../../experiments/trace-crg-seven-methods-seed11/logs/)

## 记录口径

| 图表区 | 记录内容 | 横轴 |
| --- | --- | --- |
| Training | 主损失、辅助损失、历史惩罚、梯度范数和累计优化步 | 训练日志位置，保留重试的观测 |
| Training stages / Joint Fisher / InfLoRA / HiDe-Prompt calibration | 阶段训练摘要及各方法可用的标定统计 | 训练阶段 |
| Inference depth 4 | TRACE OP 或 CRG pass@1、逐任务分数及适用的格式有效率 | 训练阶段，冻结底座记为 0 |
| Final scores by depth | 终点成绩、即时分数、BWT 和 pass@1 | 推理深度 |
| Progress | 预检、冻结参考、训练和评测的已完成数量 | 完成数量累计 |

评测 worker 可以乱序完成。某阶段的全部测试任务及前序阶段数据齐备后，得分曲线补上该阶段。进度区同时统计已完成的分片。追踪器读取本地训练日志和评测分片，早期多深度实验也会为各自的评测深度记录曲线。

## 启动追踪

从仓库根目录使用装有 SwanLab 0.10.7 的 Python，传入已经准备好的实验输出目录。追踪器启动时读取已有的配置。选参完成后可追踪整个主实验目录，也可使用 `--trajectory trace/hide-prompt` 跟踪指定轨迹。

~~~bash
output=/data0/ziyi/looplora/trace-crg-seven-methods-seed11
swanlab_python=/root/.cache/looplora/swanlab-venv/bin/python
"$swanlab_python" -m experiments.swanlab_tracking "$output"
~~~

追踪器读取当前终端的 SwanLab SDK 登录会话。使用 `--mode offline` 可将 SwanLab 原生日志写在 `$output/swanlab/offline`。登录后，用相同输出目录重新启动在线追踪即可读取之前的原始指标，运行 ID 保持一致。在线重启沿用同一运行并保留已有记录。 [SwanLab 初始化与恢复](https://docs.swanlab.cn/en/api/py-init.html) · [SwanLab 登录](https://docs.swanlab.cn/en/api/cli-swanlab-login.html)

`--once` 记录当前快照并退出。持续追踪在对应的全部评测完成后结束。批量启动时，每条轨迹的终端输出存为相应目录下的 `tracker.log`。直接使用 `--trajectory` 时，进度打印在当前终端。
