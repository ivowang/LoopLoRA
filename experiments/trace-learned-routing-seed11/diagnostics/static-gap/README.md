# 静态 InfLoRA 与谱路由的差距定位

两轮读出下，逐分量谱路由相对静态 InfLoRA 的最终差值为 −4.22 和 −2.46 个百分点，即时习得差值为 −4.17 和 −3.11 个百分点。顺序 1 的 NumGLUE-cm 和 NumGLUE-ds 分别低 24.69 和 10.16 个百分点，合计对八任务宏均值贡献 −4.36 个百分点，其余六项平均差为 +0.19。在顺序 2，两个 NumGLUE 任务和 MeetingBank 合计贡献 −2.22 个百分点。四轮使用与两轮相同面板时，两条顺序的最终差值为 −0.16 和 −0.23 个百分点。 [正式结果](../../../../docs/studies/learned-spectral-routing/README.md)

全共享谱组的两轮最终均分也比静态 InfLoRA 低 4.46 和 3.70 个百分点。双方首任务的固定输入空间一致。C-STANCE 的原始训练日志在谱切换前四个共用记录点完全一致，NumGLUE-cm 的首个共用记录点也一致。新三组在 16 个任务与顺序组合中有 15 个组合的最后一遍训练两种 CE 均高于静态版，例外是顺序 1 的首任务 C-STANCE。以投影为单位计新分支 Frobenius 范数的均方根，全共享在 16 个阶段分别为同阶段静态版的约 32%–45%。 [静态日志](../../../trace-order2-seed11/reference/inflora/train.log) · [全共享日志](../../logs/formal/order2/shared/train.log)

## 从同一热身点重放 NumGLUE-cm

在顺序 2 的首任务使用静态归档的固定输入基、154 条原训练样本、5 遍训练、50 次更新和原有双读出损失。三臂在前 5 步后的 48 个输出因子逐张量相同。无重置的静态臂及谱切换臂的训练 CE 精确复现各自存档。开发读出统一把第一任务增量合并入冻结权重后执行，使用 41 条原开发样本。

| 第 6 步起的训练方式 | 第 5 遍训练 CE，两轮 | 第 5 遍训练 CE，四轮 | 开发 NLL，两轮 | 开发得分，两轮 |
| --- | ---: | ---: | ---: | ---: |
| 继续训练 \(B\)，保留 AdamW 状态 | .438 | .313 | .662 | 63.41 |
| 继续训练 \(B\)，清空 AdamW 状态 | .383 | .262 | .669 | 56.10 |
| 切到全共享谱坐标，清空 AdamW 状态 | .808 | .484 | .761 | 51.22 |

单独重置组的整段两轮训练 CE 为 .921，静态组为 .870。重置组在最后两遍的训练 CE 较低，在两轮开发生成中答对 23 题，静态组答对 26 题。控制同一初始因子、重置时点及数据后，谱切换臂的后段训练拟合明显较弱。该对照定位的是谱坐标、正交投影和分组学习率的组合效应。 [重放数据](optimization-order2.json)

## 固定首任务检查点改变推理与幅度

把静态检查点转换成等价谱因子后使用逐轮低秩执行，NumGLUE-cm 的两轮开发 NLL 从 .662 变为 .660，得分仍为 63.41。把全共享谱更新改为密集合并执行，NLL 从 .756 变为 .761，得分从 53.66 变为 51.22。两轮差距在两种执行路径下均存在。

保持全共享谱方向，逐投影放大至相应静态更新的 Frobenius 范数，两轮 NLL 在 NumGLUE-cm 上从 .756 增至 1.061，在 C-STANCE 上从 .580 增至 1.230。缩小静态更新在两个任务上产生不同方向的 NLL 变化。放大全共享时，BF16 因子范数匹配的最大相对误差约为 0.0403%。这些是同一检查点上的幅度干预，显示推理放大在两个开发任务上都进一步提高了 NLL。 [顺序 1 开发数据](inference-order1.json) · [顺序 2 开发数据](inference-order2.json)

## 复现

在仓库根目录运行。脚本校验两条顺序的首任务检查点 SHA-256，重放使用正式 TRACE 数据，读出使用已去除测试提示重复的开发面板。各输出记录脚本和源码摘要。执行脚本末尾比归档文件多一个换行，核对原始脚本摘要时可追加该换行。对照代码与正式训练入口共用 Ouro、InfLoRA、谱适配器和评分器。运行目录可放在数据盘。

~~~bash
source /root/miniconda3/etc/profile.d/conda.sh
conda activate sea
export PYTHONPATH="$PWD:/root/.cache/looplora/vendor"
export CUDA_DEVICE_ORDER=PCI_BUS_ID OMP_NUM_THREADS=2 TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1
diagnostic=experiments/trace-learned-routing-seed11/diagnostics/static-gap/diagnose.py
CUDA_VISIBLE_DEVICES=1 python "$diagnostic" optimization order2 /data0/ziyi/looplora/diagnostics/replay/optimization-order2.json
CUDA_VISIBLE_DEVICES=3 python "$diagnostic" inference order1 /data0/ziyi/looplora/diagnostics/replay/inference-order1.json
CUDA_VISIBLE_DEVICES=3 python "$diagnostic" inference order2 /data0/ziyi/looplora/diagnostics/replay/inference-order2.json
~~~
