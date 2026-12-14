# 用 SwanLab 查看 TRACE 与 CRG 实验日志

项目 `loora` 按实验输出目录归组，每条轨迹有独立链接。

| 实验 | 追踪范围 |
| --- | --- |
| Ouro 共享 LoRA | 两套任务流各两档 Ours 和三条消融，共十条 [运行链接](../../experiments/trace-crg-shared-fisher-seed11/swanlab-runs.json) |
| Ouro 基线比较 | 六个基线的 TRACE 与 CRG 运行 [运行链接](../../experiments/trace-crg-seven-methods-seed11/swanlab-runs.json) |
| Inkling 2 Mini Base | TRACE 与 CRG 各含两档 Ours 和六个基线，共十六条 [运行链接](../../experiments/inkling-mini-trace-crg-seed11/swanlab-runs.json) |

历史谱分段的训练与消融仍可由各实验归档打开。 [历史主实验](../../experiments/trace-crg-fisher234-seed11/README.md) · [历史谱分段消融](../../experiments/trace-crg-fisher234-rank8-ablation-seed11/swanlab-runs.json)

## 记录口径

| 图表区 | 记录内容 | 横轴 |
| --- | --- | --- |
| Training | 主损失、辅助损失、历史惩罚、梯度范数和累计优化步 | 训练日志位置，保留重试的观测 |
| Training stages / Joint Fisher / InfLoRA / HiDe-Prompt calibration | 阶段训练摘要及各方法可用的标定统计 | 训练阶段 |
| Inference depth | TRACE OP 或 CRG pass@1、逐任务分数及适用的格式有效率 | 训练阶段，冻结底座记为 0 |
| Final scores by depth | 终点成绩、即时分数、BWT 和 pass@1 | 推理深度 |
| Progress | 预检、冻结参考、训练和评测的已完成数量 | 完成数量累计 |

评测作业可以乱序完成。某阶段的全部测试任务及前序阶段数据齐备后，得分曲线补上该阶段。Ouro 主比较在深度 4，Inkling 主比较在深度 3。跨方法比较每阶段的监督 token 总量时使用 `stage/tokens`。`train/target_tokens` 在低秩方法中按阶段累计，在 prompt 方法中按当前优化步记录。

## 启动追踪

从仓库根目录使用装有 SwanLab 0.10.7 的 Python，传入已经准备好的实验输出目录。追踪器启动时读取已有的配置。选参完成后可追踪整个主实验目录，也可使用 `--trajectory trace/hide-prompt` 跟踪指定轨迹。

~~~bash
output=/data0/ziyi/looplora/trace-crg-shared-fisher-seed11
swanlab_python=/root/.cache/looplora/swanlab-venv/bin/python
"$swanlab_python" -m experiments.swanlab_tracking "$output"
~~~

追踪器读取当前终端的 SwanLab SDK 登录会话。使用 `--mode offline` 可将 SwanLab 原生日志写在 `$output/swanlab/offline`。登录后，用相同输出目录重新启动在线追踪即可读取之前的原始指标，运行 ID 保持一致。在线重启沿用同一运行并保留已有记录。 [SwanLab 初始化与恢复](https://docs.swanlab.cn/en/api/py-init.html) · [SwanLab 登录](https://docs.swanlab.cn/en/api/cli-swanlab-login.html)

`--once` 记录当前快照并退出。持续追踪在对应的全部评测完成后结束。批量启动时，每条轨迹的终端输出存为相应目录下的 `tracker.log`。直接使用 `--trajectory` 时，进度打印在当前终端。
