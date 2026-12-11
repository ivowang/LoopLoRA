# 用 SwanLab 查看 TRACE 实验日志

在线和离线追踪都使用项目 `loora`。每条顺序与方法建立一条 SwanLab 运行，同一个实验输出的运行归在一组。追踪进程从 `train.log`、已提交阶段的 JSON 和逐深度评测分片读取指标。GPU 调度、训练和本地归档仍按原入口运行。

## 记录口径

| 图表区 | 记录内容 | 横轴 |
| --- | --- | --- |
| Training | 主损失、辅助损失、历史惩罚、梯度范数和累计优化步 | 训练日志位置，保留重试的观测 |
| Training stages / Joint Fisher / InfLoRA | 提交阶段的训练摘要、标定 token、Fisher trace 与子空间统计 | 训练阶段 |
| Inference depth 1–8 | 全量 TRACE 宏平均、各任务分数和五项准确率任务的 pass@1 | 训练阶段，冻结底座记为 0 |
| Final scores by depth | 终点成绩、即时分数、BWT 和 pass@1 | 推理深度 |
| Progress | 预检、冻结参考、训练和评测的已完成数量 | 完成数量累计 |

评测 worker 可以乱序完成。每个深度的图表在该阶段八项任务齐全且前序阶段已到齐时补上成绩。进度区同时统计已完成的所有评测分片。SwanLab 使用一组明确选取的实验配置和指标。原始日志及结果数据继续保存在本地实验目录。

## 启动追踪

从仓库根目录用装有 SwanLab 0.10.7 的 Python 运行，参数为已准备的实验输出目录。SDK 可安装在独立虚拟环境中。本机用于追踪的 Python 在 `/root/.cache/looplora/swanlab-venv/bin/python`。

~~~bash
python -m pip install swanlab==0.10.7
python -m experiments.swanlab_tracking "$output"
~~~

追踪器读取当前终端的 SwanLab SDK 登录会话。使用 `--mode offline` 可将 SwanLab 原生日志写在 `$output/swanlab/offline`。登录后，用相同输出目录重新启动在线追踪即可读取之前的原始指标，运行 ID 保持一致。在线重启沿用同一运行并保留已有记录。 [SwanLab 初始化与恢复](https://docs.swanlab.cn/en/api/py-init.html) · [SwanLab 登录](https://docs.swanlab.cn/en/api/cli-swanlab-login.html)

`--once` 记录当前快照并退出。持续追踪在对应的全部评测完成后结束。每个追踪进程的日志记在该方法和顺序下的 `tracker.log`。
