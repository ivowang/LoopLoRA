# 自由生成对照的设备差异与本机复验方案

2027-01-02。[原始验收条件](generation-protocol.md)保持不变。使用 RTX 5090 归档权重和两份原始生成，在 A800 上的第一组测试为 16k、字符串同构、第 8 → 9 项。`0000` 与原机的 256 题均一致。`1111` 有 2 题的 token、预测和正确性不同，原机的主评及重放对这两题一致。原来的跨机逐题验收未通过，回执与差异保留在原目录，脚本按设计停止。此时尚未运行任何中间掩码的自由生成。

[接手机器的复评](../../studies/motivation-handoff/replication/README.md)已经记录同一套权重在不同设备上的解码差异。为区分本机切换程序引入的变化与机器间的差异，在观察新掩码结果前，另立本机内的对照，单独保存数据和结论。

1. 仍逐题重建原机主评和原机重放，校验权重、分词、批次、掩码和全部评分。各任务各预算保留同一组完整题目。先复验上述两端点，检查 A800 独立重跑是否复现相同差异。
2. 在 A800 上每一对权重的每个端点分别执行一次静态原生解码。直接装入合并投影，不注册逐轮选择钩子。保留原生计数钩子。对每个端点另行独立合并两份相同投影，按 `1010` 切换，作空对照。第三种执行使用真正不同的两套投影，运行端点 `0000` 或 `1111`。要求三种本机生成的逐批输出 token、布局和重新评分结果完全一致。若不一致，保留证据，停止该项，不统计中间掩码。
3. 两个端点均通过本机检验后，同一张卡完成该项余下掩码。后续更新测满 16 个，学习本项测四个。解码模式、题目和区间算法均保持原方案。每个掩码包括两个端点，分析全部使用本机输出，不能把原机分数和本机分数拼成差值。
4. 同时公布两个端点各自跨机的生成变化数、对错转移和总分差。另列两端在两台机器上逐题输出都一致的子集，复查前半减后半的差值。子集用端点事后筛选，不能替代全部题的结果。跨机差异不能单独归因于某一数值算子。

## 执行与复核

在与[历史复核](generation-reproduction.md)相同的环境下执行。首组原始两份回执 SHA 已固定。程序每次先从该机的原始 token 在 CPU 复核原始匹配与失败的两份记录，再复核本机对应端点。首组首次运行限生成原记录的 GPU 3。其他任务沿用同卡完成每组实验的规则。私有路径 `$OS_ROOT/local-generation/{later,acquisition}`，按角色、预算、任务划分。原始 `switch-generation` 保持只读。所有跨机比较都使用已核验的历史记录，单独保存两份静态与空对照，比较输出的摘要基于相同的生成。

```bash
job=experiments.recurrent_switch.local_run
CUDA_VISIBLE_DEVICES='' "$py" -B -m "$job" later --check-inputs
CUDA_VISIBLE_DEVICES='' "$py" -B -m "$job" acquisition --check-inputs
CUDA_VISIBLE_DEVICES=3 "$py" -B -m "$job" later --task isomorphic_strings --budget 16000 --endpoints-only
CUDA_VISIBLE_DEVICES=3 "$py" -B -m "$job" later
CUDA_VISIBLE_DEVICES=3 "$py" -B -m experiments.recurrent_switch.acquire teacher
CUDA_VISIBLE_DEVICES=3 "$py" -B -m "$job" acquisition
CUDA_VISIBLE_DEVICES='' "$py" -B -m "$job" later --verify
CUDA_VISIBLE_DEVICES='' "$py" -B -m "$job" acquisition --verify
CUDA_VISIBLE_DEVICES='' "$py" -B -m experiments.recurrent_switch.evidence --from-files --local-device
CUDA_VISIBLE_DEVICES='' "$py" -B -m experiments.recurrent_switch.joint --from-files --local-device
```

原先未加 `--local-device` 的历史核验保留原判据。公开表 `proofs.csv` 的 `endpoints` 列区分观测来源。没有私有原始材料时只能复核公开汇总与匿名轨迹。
