# TRACE 两顺序源码对齐核验

五种方法沿用顺序 1 各自的正式训练配方。十份配置的 SHA-256 均与索引一致。方法内两份配置的差异为任务顺序、输出目录和冻结参考的文件路径。实际使用的数据清单和冻结参考的 SHA-256 分别为 `dc7b6f9002898510a68ff990957d3cc79d914a3667448c23b205813102be0531` 和 `e10a803686658b96d7d360066ba7ebec33d6f2538c8854fd3d9b0c17ce2b5371`，两顺序逐字节相同。 [顺序 1 原归档](../../../trace-order1-seed11/artifacts.json) · [顺序 2 配置摘要](../../provenance.json)

## 源码

顺序 2 锁定 `d9a89b90e3f396d04343d56a29b3b41df4470c99`。其 `looplora/` 与顺序 1 主表归档提交 `c6b5c15361ff539857d0918ec3b74036f604fa99` 一致。通过 Git 对象重算的包源码 SHA-256 为 `d8d8c5822bcab80f525317a077104db5f04a06fe3674e66723a75cca1b6ca877`。

| 顺序 1 的方法 | 实际正式训练提交 | 相对顺序 2 的核对 |
|---|---|---|
| 谱分段 LoopLoRA | `2bbd3e204aa75672f38082f806bbe16cef6d32c3` | 保留降序谱路由和联合历史 Fisher。Fisher 标定文件一致，历史惩罚仍按已学任务数归一。清理移除了正式配方未启用的循环 dropout 路径。 |
| SD-LoRA | `2bbd3e204aa75672f38082f806bbe16cef6d32c3` | 适配器拆为独立类。保留初始化、冻结旧方向、重训共享幅度、乘积 Frobenius 范数及静态合并。 |
| O-LoRA 与 InfLoRA | `7e4ba7c093c2b30ec448a2a39fbc22a2e7109051` | 各自适配器、InfLoRA 标定与 DualGPM、Ouro 后端、数据编码和评测核心文件一致。训练与运行入口新增顺序 LoRA 注册和 rank 校验，现有正 rank 配方的路径不变。 |
| 顺序 LoRA | `38f17bf973a0bdfc6cd6ec88eb74475d9fbfa91f` | 整个 `looplora/` 一致，固定 rank 和跨任务同一对因子的更新路径一致。 |

原两臂的 Ouro Q/V 目标、两深度读出、生成缓存和 TRACE 评分计算保持同义。配置校验、文件校验和重放入口有扩充。两顺序使用同样的 rank 8、五遍训练、有效批 16、最大长度 2,048，以及深度 4 CE 加 0.2 倍深度 2 CE。各方法的学习率和正则系数逐项沿用。

## 跨版本 CPU 等价核验

将 `2bbd3e2` 和 `d9a89b9` 的模块直接从 Git 对象读入内存，使用相同的 BF16 toy 循环模型对谱分段 LoopLoRA 和 SD-LoRA 各跑三阶段。每阶段 8 条合成样本、五遍、有效批 4、微批 2，共 10 次更新。沿用正式的 rank 8、各方法学习率和权重、深度 4 训练及 0.2 倍深度 2 辅助损失。种子为 `11 * 1009 + stage`。LoopLoRA 的 Fisher 使用每阶段 8 条合成样本、标定微批 4、probe 宽度 8 和摘要 rank 24，标定种子为训练阶段种子加 7。第三阶段从第二阶段导出的适配器状态恢复。

| 核对项 | 结果 |
|---|---|
| 每阶段适配器与标定状态 | 两版本的张量类型、形状和字节摘要一致 |
| 训练和标定统计 | 除耗时外逐项一致，LoopLoRA 第二、三阶段历史惩罚均非零 |
| 推理输出 | 深度 2 和 4 的折叠路径及未折叠路径，各自在两版本间的 logits 逐位一致 |

## 真实 Ouro 证据与范围

顺序 1 的原两臂已有 C-STANCE 首阶段的真实 Ouro 从头重训。各训练五遍、315 次更新，分别核对 240 和 432 个适配器及标定张量和训练统计。随后对两臂的 16 个原始阶段检查点完成整套重放，每方法 65 个得分单元的分数、样本数、样本 ID 和面板得分一致。O-LoRA 与 InfLoRA 的版本还重放了原两臂的 20 个单元，全部匹配。真实从头重训的证据覆盖首阶段，完整八阶段的推理证据来自检查点重放。 [首阶段重训](../../../trace-order1-seed11/logs/validation/reproduction-stage1-retrain.log) · [完整重放](../../../trace-order1-seed11/logs/validation/reproduction-checkpoint-replay.json) · [更新版评测重放](../../../trace-order1-seed11/logs/validation/baselines-old-checkpoint-replay.json)

在 `2026-12-05 04:40:23 UTC` 核对顺序 2 的 `started.json`，LoopLoRA、SD-LoRA、O-LoRA 和 InfLoRA 分别使用 GPU 0、1、2、3。四臂记录的提交和包源码摘要与锁定值一致，均使用 Ouro-1.4B 修订 `574fa66cb8bf5abdc979642d01cf2b79b16bfab1` 和 Torch `2.10.0+cu128`。四臂已分别提交 2、2、2、3 个阶段。顺序 LoRA 当时仍在队列，评测日志尚未产生。运行中的四臂证据覆盖训练启动与已经归档的阶段。

已归档的 NumGLUE-cm 和 NumGLUE-ds 在两顺序分别有 50、280 次更新和 2,615、14,880 个监督 token。随机种子按阶段位置派生，因此任务换位也会改变批次分组。NumGLUE-ds 的 padding 计数由 192,282 变为 192,268。SD-LoRA 同一任务所见的可训练历史幅度数也随阶段位置变化。
