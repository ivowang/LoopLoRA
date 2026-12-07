# 带逐轮残差的 InfLoRA

[两顺序对照结果](README.md) · [检查点诊断](order-sensitivity.md) · [vLLM 运行](../../guides/ouro-vllm.md)

TRACE 的配对结果显示，逐分量谱路由在两轮读出上的最终均分比静态 InfLoRA 低 4.22 和 2.46 个百分点。在顺序 2 的 NumGLUE-cm 首任务，从相同热身点继续直接优化 \(B\) 得到 .438 的末遍两轮训练 CE，切到共享谱坐标后为 .808。单独清空 AdamW 状态的直接优化组为 .383。切换组同时改变了坐标、正交投影和分组学习率。新方法保留直接优化的共享更新，只给 Ouro 的各轮增加一组可学习的修正。 [先前的可学习谱路由实验](../learned-spectral-routing/README.md) · [静态差距诊断](../../../experiments/trace-learned-routing-seed11/diagnostics/static-gap/README.md)

## 共享更新与逐轮系数

对任务 \(k\) 的每个 Q/V 投影，InfLoRA 用当前任务的全四轮激活统计和 DualGPM 得到固定输入基 \(A_k\in\mathbb R^{r_k\times d_{\mathrm{in}}}\)。令 \(B_k\in\mathbb R^{d_{\mathrm{out}}\times r_k}\) 为可训练输出因子。第 \(t\) 轮使用

\[
\begin{aligned}
\Delta W_{k,t}
&=\big[B_k+U_k\operatorname{diag}(\delta_{k,t})R_k^\top\big]A_k,\\
\delta_{k,tj}
&=c_{k,tj}-\frac{1}{D}\sum_{s=1}^{D}c_{k,sj}.
\end{aligned}
\]

\(D=4\) 是训练轮数，\(U_k\in\mathbb R^{d_{\mathrm{out}}\times q_k}\) 和 \(R_k\in\mathbb R^{r_k\times q_k}\) 定义 \(q_k\) 个方向。\(c_{k,tj}\) 为逐轮、逐方向的可训练标量，同一轮的所有输入共用这一组标量。系数可以取正负值，方向的使用强度由监督损失决定。由于 \(\sum_t\delta_{k,t}=0\)，各轮增量的均值为 \(B_kA_k\)。每投影每任务新增 \(Dq_k\) 个可训练标量，其中 \((D-1)q_k\) 个为有效自由度。

每轮单个任务的有效增量秩至多为 \(r_k\)。若历史保护投影为 \(P_{k-1}\)，固定输入基满足 \(A_kP_{k-1}=0\)，因此 \(\Delta W_{k,t}P_{k-1}=0\) 对所有系数均成立。该性质针对单个投影的历史输入空间。实际轨迹的保持用完整的逐阶段评测衡量。 [InfLoRA 输入空间与 DualGPM](../spectral-inflora/method.md#当前任务的固定输入子空间)

## 从逐轮梯度选择方向

每阶段从 \(B_k=0\) 开始，先用共享 InfLoRA 参数化训练约 20% 的更新。TRACE 配方使用深度 4 的目标 token 交叉熵加 \(0.2\) 倍深度 2 的交叉熵，两个读出使用同一次四轮前向。接口支持 \(D\geq2\)。加入深度 2 的辅助损失时，终端深度需大于 2。热身步数取 \(\max(1,\min(N-1,\operatorname{round}(\beta N)))\)，其中 \(N\) 是该阶段的总更新步数，\(\beta\) 由 `residual_warmup` 配置。只有一步的阶段全部用于共享训练。

热身后从当前任务的带标签校准集收集梯度，已提交任务的分支参与前向。校准使用评估模式和与训练相同的双读出损失。对当前任务的投影，在第 \(t\) 次复用处临时用 \(B_k+E_{k,t}\)，其中探针 \(E_{k,t}=0\) 与 \(B_k\) 同形。对各校准 batch 的目标 token 损失求和，再用总目标 token 数归一化：

\[
G_t=\left.\frac{\partial\mathcal L_{\mathrm{cal}}}{\partial E_{k,t}}\right|_{E=0},
\qquad
H_t=G_t-\frac{1}{D}\sum_{s=1}^{D}G_s.
\]

\(G_t\) 通过完整展开的循环反传，包含该次复用对可达读出的后续影响。对逐轮系数在零点的梯度为 \(u_j^\top H_tr_j\)，所以 \(H_t\) 去除了对所有轮都相同的分量。先对

\[
M=\sum_{t=1}^{D}H_t^\top H_t
\]

取前 \(q_k\) 个有数值支持的特征方向作为 \(R_k=[r_1,\ldots,r_{q_k}]\)。这一步选出在右侧 InfLoRA 坐标中获得最多跨轮差异能量的子空间。对每个 \(r_j\)，再取 \([H_1r_j,\ldots,H_Dr_j]\) 的第一左奇异向量作为 \(u_j\)。它最大化此 \(r_j\) 下的 \(\sum_t(u_j^\top H_tr_j)^2\)。\(q_k\) 取配置上限、实际输入秩和 \(M\) 的数值秩中的最小值。各列 \(u_j\) 单位归一，\(r_j\) 彼此正交，因而矩阵方向 \(u_jr_j^\top\) 在 Frobenius 内积下彼此正交。

选出方向后丢弃探针，并冻结 \(U_k,R_k\)。系数 \(c_k\) 从零开始，因此启用残差时各轮的有效更新仍为热身得到的 \(B_kA_k\)。同一个 AdamW 继续更新 \(B_k\)，保留其学习率、步数和动量，并增加一个系数参数组。两组梯度各自按范数 1 裁剪。校准增加一次遍历与反传，优化器更新次数保持为 \(N\)。当 \(M\) 无非零支持时，该投影继续使用共享更新。

两组使用同一份来自 TRACE 官方训练集的校准记录，仓库清单将其与普通训练、开发和测试记录分开。静态组用校准文本统计激活，残差组还用校准目标 token 构造监督梯度。顺序 2 首任务 NumGLUE-cm 的清单含 128 条校准记录和 154 条普通训练记录。 [数据清单](../../../experiments/trace-order2-seed11/trace-manifest.json)

## 提交、推理与下一任务

阶段结束冻结 \(A_k,B_k,U_k,R_k,\delta_k\)。下一阶段在含这些历史分支的模型上重复上述过程。DualGPM 更新仍使用任务完成后模型的全四轮激活，各实验组的记忆会随各自轨迹更新。

推理把所有已提交的共享部分 \(B_kA_k\) 合入冻结权重。历史修正将 \(R_k^\top A_k\) 合入低秩输入侧，按当前轮次应用相应的输出因子。给定同一 token 输入序列，两轮读出使用四轮轨迹的前两轮。计入逐轮均值的始终是训练时的 \(D\) 轮。超过训练轮数时，该轮只应用共享部分。因子乘法与低精度转换在提交前后有不同的分组，矩阵等式在实数算术中成立。

检查点保留共享 InfLoRA 的因子和 DualGPM 状态，并保存非零逐轮残差的方向与居中系数。适配器可以读取无逐轮残差的旧 InfLoRA 因子。正式入口按相同配置和清单恢复已提交任务或待评测阶段。

## 配置与配对验证

在同顺序的静态 InfLoRA 配置上设置 `method` 为 `inflora_residual`，并使用新的运行目录。沿用相应静态组的数据清单、`auxiliary_depth_weight: 0.2` 和其他训练评测设置。迁移配置时，将 `manifest` 指向本机准备的数据清单，将 `frozen_reference` 指向仓库中该顺序的 `frozen-reference.json`。 [顺序 1](../../../experiments/trace-order1-seed11/configs/inflora.json) · [顺序 2](../../../experiments/trace-order2-seed11/configs/inflora.json) · [数据准备](../../guides/reproduce-spectral-looplora.md)

| 字段 | 默认值 | 含义 |
| --- | ---: | --- |
| `residual_rank` | 2 | 每投影的逐轮修正方向上限 |
| `residual_warmup` | 0.20 | 开始梯度校准前的共享更新比例 |
| `residual_learning_rate` | 0 | 继承共享因子的学习率。正值指定独立的系数学习率 |

普通训练入口为 `looplora.run`，阶段推理和汇总沿用 `looplora.deferred`。每阶段记录残差热身步数、系数更新步数、校准 token 数和耗时、启用的投影数及额外可训练参数数。启用修正时还记录逐轮系数范数，汇总各投影的当前任务残差在 \(B_k\) 坐标中的大小。

后续可先在顺序 2 首任务 NumGLUE-cm 的原开发面板上，对齐静态组的 154 条普通训练记录及 50 次更新，比较两轮 NLL、任务得分和末遍训练 CE。两组共享因子学习率都为 \(5\times10^{-4}\)，系数学习率可在开发集对照 \(5\times10^{-4}\) 与 \(2.5\times10^{-3}\)。开发配对将 `stage_limit` 设为 1，`eval_split` 设为 `dev`，两深度都设为主评测深度，`eval_cap` 设为 256，并开启 `exclude_test_prompt_duplicates`。令 `frozen_reference: null`、`deferred_evaluation: false` 和 `keep_stages: true`，两组会在开发面板上生成冻结参考并保留阶段检查点。开发 NLL 按归档诊断中 `measure` 的方式在已提交的检查点上计算。 [开发集诊断配方](../../../experiments/trace-learned-routing-seed11/diagnostics/static-gap/README.md) · [NLL 实现](../../../experiments/trace-learned-routing-seed11/diagnostics/static-gap/diagnose.py#L57)

冻结选择后，用种子 11、相同任务顺序和样本面板按阶段比较两轮和四轮的即时习得、最终均分及 BWT。四轮同时使用与两轮相同的配对面板和完整测试集。单列报告额外的有标签校准 token、校准耗时和阶段显存峰值。若要检验梯度差选方向的作用，可增加一个复用同一校准反传的等秩对照，让其从跨轮均值梯度选方向，再用相同方式学习居中的逐轮系数。
