# TRACE 谱分段与 InfLoRA，种子 11

本组在 TRACE 两条官方任务顺序各训练一个新方法。主要对照为同顺序归档的静态 InfLoRA。已有谱分段＋Fisher 作为参照，两者的基础学习率分别沿用此前配方。 [方法设计](../../docs/studies/spectral-inflora/method.md) · [顺序 1](../trace-order1-seed11/README.md) · [顺序 2](../trace-order2-seed11/README.md)

## 实验配方

- Ouro-1.4B 固定模型快照、两条八任务顺序、种子 11、48 个 Q/V 投影。每任务每投影最多 8 个学习方向，按谱序分成四段。校准切分、每投影四轮汇总规则、DualGPM 日程和基础学习率 \(5\times10^{-4}\) 沿用静态 InfLoRA。
- 每任务训练五遍，使用同一训练集样本、排序与批次种子。有效批 16，最长 2,048 token，微批至多 8,192 个填充后 token。使用 BF16 前向、激活检查点和 FP32 适配因子，训练目标为 \(\mathrm{CE}_4+0.2\,\mathrm{CE}_2\)。
- 谱热身与过渡各约 10%，奇异值学习率倍率 5，沿用正式谱分段配置。旋转与幅度参数在热身期间不参与前向。保护规则使用 DualGPM，Fisher 权重为零。
- 深度 4 使用原完整测试，深度 2 使用原配对样本。复用同一冻结参考、阶段评测计划、生成缓存、解码上限和评分器。每条顺序核对 8 个检查点和原计划的 65 个已训练阶段得分单元。

训练主比较按顺序和读出深度分别呈现。最终均分、即时习得及 BWT 均从阶段矩阵重算，检查对应评测单元的有序样本 ID、计数和面板签名。跨深度比较使用同一测试样本面板。这里报告两条配对轨迹，共用一个种子。

## 实现与验收计划

1. 在 CPU 构造固定输入空间的谱分支，覆盖共享热身至软过渡的连续性、硬分段的零响应、可用秩不足及检查点恢复。
2. 在正常训练入口复用 InfLoRA 的四轮校准与记忆更新，以及 LoopLoRA 的谱阶段调度和逐轮缓存。用 toy 模型核对训练、校准、导出、续训与两深度读出。
3. 锁定两份正式配置。核对配置与静态 InfLoRA 仅在方法、超出训练深度的延续规则和路径上有差异，使用相同数据与评测签名。由全新独立评审检查方法实现、归档与对齐。
4. 在实际 Ouro 上做短程开发集验证后，运行两条正式轨迹。核对逐阶段训练计数、方向约束、结果矩阵和检查点摘要，再归档。

## 运行

在仓库根目录执行。首次复现使用新的输出目录；迁移主机时在两份配置中同时替换数据清单、模型缓存、冻结参考和输出路径。 [环境和固定快照](../../docs/guides/reproduce-spectral-looplora.md#环境与输入)

~~~bash
source /root/miniconda3/etc/profile.d/conda.sh
conda activate sea
export PYTHONPATH="$PWD:/root/.cache/looplora/vendor"
python -m looplora.baseline_runner \
  --config experiments/trace-spectral-inflora-seed11/configs/order1.json \
           experiments/trace-spectral-inflora-seed11/configs/order2.json \
  --gpus 0 1 2 3
~~~

调度器为每条顺序保留一张独立训练卡，并用空闲卡评测已保存的阶段。检查点保存在配置指定的数据盘。两次正式运行都从冻结底座初始化。

## 结果与证据

两条顺序各完成 8 个训练阶段和 65 个已训练得分单元。 [逐阶段结果](../../docs/studies/spectral-inflora/README.md) · [配对报告](report/paired.md) · [配对数据](report/paired.json)

每条顺序的原始得分、训练记录和评测日志分别保存在 [顺序 1](reference/order1/) 与 [顺序 2](reference/order2/)。检查点仍在数据盘，文件名和 SHA-256 见 [检查点索引](artifacts.json)。在相同配置下可用 `python -m looplora.deferred evaluate --config 配置路径 --depth 2` 或 `--depth 4` 核验并继续阶段评测，然后用 `python -m looplora.deferred finalize --config 配置路径` 汇总。 [启动前核验](logs/validation/preflight.md) · [断点恢复](logs/validation/runtime.md) · [正式调度记录](logs/scheduler/formal.log)
