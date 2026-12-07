# TRACE 可学习谱路由，种子 11

在冻结的 Ouro-1.4B 上运行 TRACE 两条官方八任务顺序。每条顺序从底座独立训练全共享、逐轮整体增益和逐分量路由三个分支。按同一顺序、同一深度比较三个分支。已有静态 InfLoRA、硬谱分段加 InfLoRA 和谱分段 LoopLoRA 提供参考。 [方法](../../docs/studies/learned-spectral-routing/method.md) · [已有谱分段结果](../../docs/studies/spectral-inflora/README.md)

## 配方

- 配置继承正式谱分段加 InfLoRA 实验的模型快照、数据与评测签名。每条顺序的八个任务各训练五遍，使用固定训练清单，每任务最多 1,000 个训练样本和 128 个校准样本。预期每臂 2,220 次有效更新和 2,199,155 个监督 token。
- 使用 48 个 Q/V 投影。每个任务、每个投影使用至多八个谱分量，每轮均可访问全部有效分量。BF16 前向、FP32 适配因子、激活检查点、有效批 16、最大长度 2,048、微批填充后至多 8,192 token。监督为四轮 CE 加 0.2 倍两轮 CE。
- InfLoRA 用四轮激活统计和同一阈值日程选择与维护历史子空间。首任务各臂从同一模型选择输入方向。随后各臂按自己的训练轨迹更新记忆。既有方法可用于同顺序参照，新三臂用于匹配路由机制对照。
- 共享热身约占每任务更新数的 10%。三臂统一采用谱因子切换与动量重置，无固定路由过渡。基础学习率为 \(5\times10^{-4}\)，总体强度学习率为 \(1.25\times10^{-3}\)。新强度参数在均匀路由下乘 \(1/2\)，与旧参数乘 \(1/4\) 及其幅度学习率的设定相对应。两条可训练路由都使用 \(10^{-2}\) 的 logit 学习率。路由只在热身后接入前向，logit 起点为零。
- 四轮使用完整测试，二轮使用既有配对测试面板。每臂归档八个阶段，二轮和四轮分别有 43、22 个已训练阶段任务得分。最终均分、即时习得和 BWT 按原指标计算。跨深度差采用相同样本的配对面板，按任务和训练顺序分开观察。

## 核验

1. 在 CPU 核对谱切换、跨轮能量、可学习系数的梯度、历史子空间零响应和检查点恢复。用 toy 模型走通两阶段训练、断点续训和两深度评测。
2. 独立审阅谱路由定义、训练和推理实现、六份配置及诊断。启动时使用同一经过审阅的源码提交。
3. 每臂完成后核对训练更新、有效监督 token、填充后 token、评测样本 ID、阶段覆盖和检查点摘要。保存每条顺序的逐阶段评测和结果。
4. 每条顺序的逐分量路由首任务额外做同范数干预。保持同一检查点的谱因子和各轮增量范数，把方向配比变为各轮共享。用原定的最多 256 个开发样本比较两个读出的教师强制 NLL，并保留样本级结果和实际精度下的范数偏差。 [干预定义](../../docs/studies/learned-spectral-routing/method.md#匹配幅度的路由干预)

[独立审查与 CPU 预检](review.md)

## 运行

在仓库根目录执行。检查点、恢复状态和训练输出保存在各配置指定的数据盘。迁移机器时对应替换 JSON 中的数据、模型缓存、冻结参考和输出目录。 [环境和输入](../../docs/guides/reproduce-spectral-looplora.md#环境与输入)

~~~bash
source /root/miniconda3/etc/profile.d/conda.sh
conda activate sea
export PYTHONPATH="$PWD:/root/.cache/looplora/vendor"
export CUDA_DEVICE_ORDER=PCI_BUS_ID OMP_NUM_THREADS=2 TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1
bundle=experiments/trace-learned-routing-seed11

for profile in learned gain shared; do
  python -m looplora.baseline_runner \
    --config "$bundle/configs/order1-$profile.json" "$bundle/configs/order2-$profile.json" \
    --gpus 0 1 2 3 || break
done
~~~

每条顺序也可独立训练，随后按深度评测八个阶段。正式训练和评测使用同一源码与配方。重跑中断作业会复用已经提交的阶段和任务评测。

~~~bash
CUDA_VISIBLE_DEVICES=0 python -m looplora.run --config "$bundle/configs/order1-learned.json"
CUDA_VISIBLE_DEVICES=0 python -m looplora.deferred evaluate --config "$bundle/configs/order1-learned.json" --depth 2
CUDA_VISIBLE_DEVICES=0 python -m looplora.deferred evaluate --config "$bundle/configs/order1-learned.json" --depth 4
CUDA_VISIBLE_DEVICES='' python -m looplora.deferred finalize --config "$bundle/configs/order1-learned.json"
for order in order1 order2; do
  CUDA_VISIBLE_DEVICES=0 python "$bundle/probe.py" --config "$bundle/configs/$order-learned.json"
done
~~~

结果汇总复用已有 TRACE 指标。各臂的 finalize 步骤核验阶段评测，汇总脚本再逐阶段核对训练计数和测试样本身份。逐任务深度差使用最终阶段四轮面板分数减去相同样本的两轮分数。

~~~bash
routing_out=/data0/ziyi/looplora/trace-learned-routing-seed11-20261206
python "$bundle/report.py" "$routing_out" --output "$routing_out/report"
~~~

## 结果与归档

训练与评测源码提交为 `3b690a6`。六条轨迹各完成八项任务，两种读出共核验 390 个已训练得分单元。每条顺序的三组训练和评测记录位于 [顺序 1](reference/order1/) 与 [顺序 2](reference/order2/)。48 个阶段的检查点仍存放在数据盘，路径、SHA-256、有效秩和方向统计记录在 [归档索引](artifacts.json)。

使用归档数据重算汇总时，将报告命令的输入路径换为 `"$bundle/reference"`。 [结果正文](../../docs/studies/learned-spectral-routing/README.md) · [配对报告](report/summary.md) · [同范数诊断](report/norm-matched-probe.json) · [调度日志](logs/scheduler/formal.log)
