# 冻结检查点上的方向与跨轮干预

[结果总览](report/overview.md) · [论文 §4.11](../../paper.md#411-冻结检查点上的输入方向与循环干预) · [十一张图 PDF](report/figures/interventions.pdf) · [离线复算](#离线重建汇总与图) · [SwanLab](swanlab-runs.json)

本研究使用 [主实验](../../paper.md) 和 [循环梯度消融](../fisher-paths-seed11/README.md) 的旧检查点。固定底座、已有适配器、任务顺序与原生读出，所有新增操作都在训练结束后完成。没有优化器，也没有新训练轨迹。 本文的六种真实位移包括秩 8 Multi-depth Fisher。末轮 Fisher 在这里表示对同一旧检查点标定的输入方向，Final Fisher 的独立训练轨迹未纳入六种位移。

## 预先确定的比较

研究对象为种子 11 的 Ouro（4 轮）和 Inkling（3 轮），每套底座各有 7 个 TRACE Order 1 和 9 个 CRG 发布顺序的相邻切换。每次以学完任务 $i$ 的检查点 $W_i$ 为锚，取 $E=W_{i+1}-W_i$。主方向实验统一选用无 Fisher 的逐任务分支轨迹。该轨迹冻结历史分支，所以 $E$ 恰为新增秩 8 分支。旧任务是 $i$，新任务是 $i+1$。到末阶段的累计更新作为压力测试，同一阶段对只计算一次。各个切换的结果依赖同一训练轨迹，不能作为独立训练种子或一条新策略的 BWT。

1. **选择方向**　对每个 Q/V 投影估计 8 个输入方向。比较旧输入因子、激活、末轮局部、末轮逐次平方和、末轮完整、多读出局部、多读出联合、平均预测。每项与自身四个条件随机旋转比较。主要输出为旧任务末轮前向 KL 与新任务参考答案 NLL 增益，还要检查 vLLM 贪心生成。一个干预在旧题和新题上完全相同。
2. **跨轮效应**　同一更新只在一次调用注入或在所有调用注入，所有层同时生效。使用同一个末轮读出，分别度量微小扰动的二阶项及完整更新的实测行为。另取原始 LoRA、O-LoRA、SD-LoRA、InfLoRA 与 Multi-depth Fisher 秩 8 各自轨迹比较，保留各自真实检查点间的全部位移。跨轨迹比较是描述性的。
3. **统计单位**　先在参考答案内平均，再按题平均，最后每次切换等权。列表同时保留每个切换、随机旋转重复、配对按题重采样与逐项剔除结果。汇报原始单位，避免合并两种基准的生成分数。

## 数据

[筛选记录](eligible.csv)来自运行前固定的面板。使用两个分词器分别校验，检查 NFKC 与空白归一化后的文本、最大长度 2048 下实际评测前缀、训练及标定截断前缀。排除同基准训练、标定和测试提示后，开发集按 SHA-256 对字符串“3417”加冒号与样本 ID 的拼接排序，跨任务去重，每项取前 128 条。NumGLUE-cm 仅 41 条，其余各取 128 条。分词后未替换题目。每个底座 TRACE 旧侧和新侧各 809 条，CRG 各 1,152 条。相邻切换的两侧会复用同一任务的同一批题。该面板曾用于开发，独立于本次方向估计，结论限于固定训练轨迹上的探索性诊断。

沿用原评测的每任务生成上限及提示截断。教师强制只使用参考答案正文，截到同一上限，不补额外 EOS，保留从提示末位置预测的首 token。方向标定独立使用任务 $i$ 原有的 128 条标定样本，包括原有的 EOS。标定只读取 $W_i$ 和历史任务 $i$。

## 标定

[实现](directions.py)直接在与评测相同的折叠检查点上读每个线性投影的输入和输出。每次调用单独加一个初值为零的临时探针。每个样本、投影和观测独立抽取 8 个输出 Rademacher 探针，所有调用共享同一组符号。只对探针求导，前向状态逐元素与无探针时核对。Inkling 根据每层注意力内部的 cache_offset 记录轮次，包括反向重算。Ouro 和 Inkling 保持各自的原生最终归一化及输出头。

对每个投影，令 $G_{d,t}$ 是读出 $d$ 对调用 $t$ 的 log 概率梯度（经输出符号投影），令 $H_d=\sum_{t\le d}G_{d,t}$。读出集 $S=\{2,\ldots,D\}$。

| 方向 | 输入侧矩阵或定义 |
| --- | --- |
| 自身 A | 上一任务新增的输入因子 $A_i$ 的行空间 |
| 激活 | 全部调用上所有有效位置的输入外积之和，未中心化，Q 与 V 分开 |
| 末轮局部 | $G_{D,D}^\top G_{D,D}$ |
| 末轮逐次平方和 | $\sum_t G_{D,t}^\top G_{D,t}$ |
| 末轮完整 | $H_D^\top H_D$ |
| 多读出局部 | 在 $S$ 中等频取 $d$，计算 $G_{d,d}^\top G_{d,d}$ |
| 多读出联合 | 在 $S$ 中等频取 $d$，计算 $H_d^\top H_d$ |
| 平均预测 | 对 $m=\sum_d p_d/|S|$ 抽样，以同一个 token 在各深度按 $p_d(y)/\sum_j p_j(y)$ 合并得分梯度再取二阶矩 |

每个 Fisher 估计器每个有效目标位置有 6 次观测。三种末轮估计器完全复用相同梯度，保留早期调用的自身项并移除交叉项的对照是逐次平方和。各读出均逐位置抽样。独立按题累积二阶矩，在 FP32 累加完整 Gram，逐投影用 FP64 特征分解得到前 8 维。该诊断采用共同锚点及统一的离线求解，训练中的在线秩 24 压缩与历史正则保持原记录。激活方向仅比较统计量，未实现 InfLoRA 的累积子空间与优化约束。

## 原机复算标定

仓库根目录下使用主实验相同环境。GPU 命令只接受物理卡 0 至 3，对每个进程分别加锁。大型文件在 /data0/ziyi/looplora/loop-interventions-seed11。首次运行先执行以下命令。

~~~bash
d=experiments/loop-interventions-seed11
m=experiments.loop-interventions-seed11
base=/data0/ziyi/looplora
export PYTHONPATH="$PWD:$HOME/.cache/looplora/vendor:$base/crg-deps"
export LOOPLORA_INKLING_SNAPSHOT="$base/models/inkling-2-mini-base"
export HF_HUB_OFFLINE=1 USE_HUB_KERNELS=NO TOKENIZERS_PARALLELISM=false
py=/root/miniconda3/envs/sea/bin/python
"$py" -m "$m.inputs" verify
"$py" -m "$m.inputs" ouro
PYTHONPATH="$PWD" "$base/envs/inkling-mini-vllm035/bin/python" -m "$m.inputs" inkling
"$py" -m "$m.inputs" assemble
"$d/launch.sh" 0 inkling calibrate trace-3 trace-5 --smoke
"$d/launch.sh" 1 ouro calibrate trace-3 crg-1 --smoke
"$d/launch.sh" 0 inkling calibrate
"$d/launch.sh" 1 ouro calibrate
~~~

可在 calibrate 后传入指定切换（如 trace-2 crg-3）分片。重复执行只提交尚未完成的分片，已完成条目使用离线校验。每份方向记录包括输入检查点、代码摘要、标定样本分批、有效 token 数、各投影谱、迹和临时张量文件摘要。

## 方向干预与匹配对照

[位移和旋转](updates.py) · [逐题前向](evaluate.py) · [vLLM 生成](generate.py)

对于每个线性投影，设新增位移为 $E=BA$，待屏蔽的输入正交基为 $Q$。在原检查点上仅改写新增分支的输入因子。令

$$
c=\|E\|_F/\|E(I-QQ^\top)\|_F,
\qquad T=cE(I-QQ^\top).
$$

在 $A$ 的行空间上固定恒等映射，在正交补上随机均匀旋转，记结果为 $R$。对照取 $RQ$，故 $T_0=cE(I-RQQ^\top R^\top)=TR^\top$。两边的删除能量、恢复因子及保留矩阵的左 Gram 完全匹配。对各候选方向复用同一个旋转，每个阶段对固定四组种子。分开报告以下计算。

- **部署**　FP64 求投影并核验 Gram，转为 FP32 因子后再次核验。沿用原生权重合并和 BF16 推理，逐投影记录合并后相对原模型和新模型的平方距离。舍入会影响严格匹配。
- **加法复核**　在折叠好的旧检查点上，以 FP32 在激活端计算新增低秩残差，求和后回到原激活精度。保留原模板与旧题分批，单独记录结果。
- **共享输入**　Ouro 的同层 Q 与 V 共享输入，补做每层一次旋转，固定 Q 与 V 的联合行空间。Inkling 的两路输入处理不同。
- **累计位移**　把任务 $i+1$ 到末任务的新增因子按秩方向拼接。保持同一旧检查点和旧题，用最后一个任务作新侧。与相邻更新重复的四个阶段对复用相邻结果。

生成使用主实验的 vLLM 配置、贪心解码、截断和计分。每个阶段对包含锚点、真实终点、8 个干预和各自的 4 个旋转，末尾再重复真实终点和锚点。每项干预的旧题和新题使用同一个权重状态。教师强制与生成均保存因子摘要。生成分数在二值任务分成对转错和错转对，在连续任务分成得分下降量和上升量。两种基准分别汇总。

## 同时观察旧任务稳定性和新任务习得

对每道题 $x$，以相同参考答案前缀计算最终读出的全词表 $D_{\rm KL}(p_{W_i}\Vert p_{W_i+\alpha T})$ 和参考答案 NLL。使用自然对数，先在题内对答案位置等权平均。旧侧 $L$ 为 KL 的题均值，新侧 $G$ 为锚点 NLL 减当前 NLL 的题均值。$G$ 越大，参考答案的似然提升越多。分开报告绝对值、相对真实位移的差，以及相对同方向四个随机重复均值的配对差。生成分数使用百分制。

匹配增益检查在每次相邻切换内进行。各候选和随机重复使用共同的 $\alpha=0,0.25,0.50,0.75,1$。当原位移在 $\alpha=1$ 有正增益，取其 50% 和 80% 为两个参照。沿递增的 $\alpha$ 取首次向上到达该增益的线段，在线段内线性插值旧侧 KL。以旋转重复的平均曲线为主配对对照，同时列出逐重复结果。主表只在双方达到目标的共同切换上比较，列出覆盖和非单调曲线。另在原位移、8 个干预和 8 条旋转平均曲线同时达到目标的切换上重复比较，用于检查不同对照的样本构成。目标是参考答案 NLL，不能直接解释为同一生成分数。

汇总以每次切换等权。对相邻切换内的题做 2,000 次配对 bootstrap，重复使用同一题的各条件、各角色和两个底座使用同一组重采样权重。固定原有检查点、方向、旋转、顺序和任务，逐项剔除检查切换敏感性。区间只反映评测题抽样，不覆盖训练种子、方向估计和任务顺序。所有比较均属探索性诊断。

## 跨轮分解

[逐调用求导](jacobian.py) · [生产面板](tangent.py) · [独立 FP32 差分核验](numerical.py)

在旧检查点，令 $v_t$ 为只在第 $t$ 轮同时加入所有目标层的 $\epsilon T$ 时，末轮 logits 对 $\epsilon$ 在零处的导数。其余轮保留原计算，后续状态传递参与求导。设 $p$ 是旧检查点的末轮预测。对每道旧题保存完整的对称矩阵

$$
K_{ts}=\mathbb E\left[v_t^\top(\operatorname{diag}p-pp^\top)v_s\right],\qquad
S=\operatorname{tr}K,\quad J=\mathbf1^\top K\mathbf1,\quad X=J-S,\quad \rho=J/S.
$$

$S$ 为逐轮独立作用之和，$X$ 是跨轮交叉项，局部全轮扰动的 KL 二阶项是 $\epsilon^2J/2$。$X>0$ 表示相长，$X<0$ 表示抵消。先平均矩阵再算比值，$S\le10^{-12}$ 时不计算比值。基准内另列逐切换的符号和比值分布。该分解固定原生展开长度及末轮读出。

- 用部署检查点的原始前向作为参照。每次求导都核对原始隐藏状态，逐题核对半正定性和符号平均恒等式。BF16 实测各条原生轨迹上所有轮共同注入的导数，报告与各轮导数之和在 Fisher 度量下的差异。
- FP32 用两道不同答案长度的开发题，直接求所有 $2^D$ 个正负号组合的导数，并用不同步长的中心差分核对全轮导数及 KL 曲率。Inkling 在该差分检查中固定锚点的稀疏专家索引，保留路由权重的导数。实际有限步长前向和生成均重新选择专家。
- 完整更新另做仅指定一轮生效以及所有正负号组合的模型前向。单轮 KL 之和、符号平均 KL 与全轮 KL 之间的差还包含非线性、路由切换及数值舍入。逐轮和符号检查只在旧题上进行。
- 无 Fisher 的新增分支上比较八种投影和原位移。另用 LoRA、O-LoRA、SD-LoRA、InfLoRA 和 Multi-depth Fisher 秩 8 的真实相邻检查点。LoRA 包含同一组因子的前后差，SD-LoRA 包含全部历史分支系数变化。连续提示方法没有对应的 Q/V 权重位移。

在 Ouro 首轮完整步长测量中，部分轨迹的全轮 KL 高于单轮和，同时低于符号均值。为核查这种差异，额外把同一批测量按正反方向拆开。用 $L_+$ 和 $L_-$ 表示所有调用均正向和均反向的 KL，$\bar L$ 为全部符号组合的均值。

$$
L_+-\bar L=\underbrace{\frac{L_++L_-}{2}-\bar L}_{\text{对称项}}+
\underbrace{\frac{L_+-L_-}{2}}_{\text{方向差}}.
$$

在局部二次近似下，右侧依次是 $X/2$ 和零。完整步长的对称项也可能有高阶贡献，方向差包含正反步长的非对称效应及部署精度差异。

## 复算前向与生成

在前文给出的环境中运行。命令允许在模型名和任务类型之后指定阶段分片，如 trace-1 crg-1。每张卡同一时间只运行一项命令。先完成对应的方向标定。完整归档需要把所有分片汇合并校验。

~~~bash
"$py" -m "$m.numerical" ouro
PYTHONPATH="$PWD" "$base/envs/inkling-mini-vllm035/bin/python" -m "$m.numerical" inkling
"$d/launch.sh" 0 ouro tangent trace-3 crg-1 --smoke
"$d/launch.sh" 1 inkling tangent trace-3 crg-1 --smoke
for model in ouro inkling; do
    "$d/launch.sh" 0 "$model" evaluate --suites primary calls stress gain coupled direct single
    "$d/launch.sh" 1 "$model" tangent
    "$d/launch.sh" 2 "$model" generate
done
~~~

可用 --gain-levels 25 50 75 选择增益曲线分片。教师强制、导数和生成分别以 forced、tangent 和 generation 为目录，同一权重对同一条件写入一个摘要及一个逐题文件。生成文本单独存放在数据盘。重新启动时读取已完成条目的输入摘要及逐题校验码。

## 共同参考坐标与结果核验

[几何统计](geometry.py)使用无 Fisher 分支的 $W_i$ 重新标定的方向作为所有方法的共同参考。设 $Q$ 为前 8 个方向，$\Lambda$ 为其特征值。对每条轨迹自己的原始位移记录 $\|E\|_F^2$、$\|EQ\|_F^2$ 与 $\|EQ\Lambda^{1/2}\|_F^2$。旧输入因子的行空间等权取 $\Lambda=I$。原始加权响应只在同一方向来源、同一参考锚点内跨方法比较。先对投影求和再取比例，另列 Q 投影和 V 投影。若固定每个投影的位移范数，均匀随机化其输入朝向，则最后一项对应的期望是 $\|E\|_F^2\operatorname{tr}(\Lambda)/n$，$n$ 为输入维度。该参考标定点与其他方法各自的旧检查点不同。各自检查点上的实际响应另由前向和导数测量。

同维子空间相似度为 $\|Q_1^\top Q_2\|_F^2/8$，对投影等权平均。另列末轮完整和逐次平方和的输入二阶矩迹之比，使用完整谱。该比值针对标定集的随机输出探针，包含 EOS 并按目标位置平均。开发题上测得的 $\rho$ 使用特定的训练位移，按题等权。

[审核程序](audit.py)逐项重建条件、核对指纹、复算整个生成面板的文本得分和逐题加权。对每个中间任务，前一阶段新侧的真实终点和下一阶段旧侧的锚点对应同一检查点。核对六种方法的逐题 NLL，以及无 Fisher 轨迹上 vLLM 生成的文本、停止原因和得分。数值包由 [facts.py](facts.py) 从核验过的原始记录提取，不含提示、答案、生成文本或模型权重。[统计函数](statistics.py)和[配对计算](aggregate.py)只依赖 NumPy。增益匹配区间固定原面板上选定的比例和支持集合，旧题重抽样的区间只刻画固定插值点的波动。另列新题重抽样后两者的增益差区间。

~~~bash
for model in ouro inkling; do (
    exe="$py"
    if [[ "$model" == inkling ]]; then
        export PYTHONPATH="$PWD"
        exe="$base/envs/inkling-mini-vllm035/bin/python"
    fi
    "$exe" -m "$m.geometry" "$model"
    "$exe" -m "$m.audit" "$model"
    "$exe" -m "$m.facts" "$model-trace"
    "$exe" -m "$m.facts" "$model-crg"
) done
~~~

使用同一个 NumPy 环境为四组数值包生成 [CSV](tables.py)。每个包保留开发题的固定次序、任务样本数和样本 ID 摘要。教师强制的新任务增益与旧任务 KL 以 nat 计，生成分数变化以百分点计。配对差统一为左列减右列，区间取 2,000 次分层重采样的第 2.5 与第 97.5 百分位。逐切换剔除范围是删掉任一次切换后的极值。原始读出方向及四个旋转先逐模型评分，再在同一题上取均值。

~~~bash
OPENBLAS_NUM_THREADS=1 "$py" -m "$m.tables"
~~~

## 补充诊断 · 把不同方法的位移放到同一旧检查点

此项是看到首个相邻切换的前向结果、核查过各方法的更新幅度后增加的探索性检查。它与前述共同参考方向的几何统计互补，使用同一批 32 个相邻切换。具体操作见 [transfer.py](transfer.py)。

固定无 Fisher 的逐任务分支检查点 $W_i^{(0)}$。由六条历史轨迹各自的相邻状态得到 $E_{a,\ell}=W_{i+1,\ell}^{(a)}-W_{i,\ell}^{(a)}$，$a$ 是方法，$\ell$ 是具体层的 Q 或 V 投影。新学分支、被持续修改的因子和历史系数变化都按实际差分纳入。令 $e_{a,\ell}=\|E_{a,\ell}\|_F^2$，$b_\ell=\min_a e_{a,\ell}$，$B=\sum_\ell b_\ell$。

| 检查 | 在共同锚点上注入的位移 | 保持的量 |
| --- | --- | --- |
| 原幅度 | $E_{a,\ell}$ | 该方法真实位移的全部分量 |
| 对齐总能量 | $E_{a,\ell}\sqrt{B/\sum_j e_{a,j}}$ | 该方法各投影间的相对能量 |
| 逐投影对齐 | $E_{a,\ell}\sqrt{b_\ell/e_{a,\ell}}$ | 各投影内部的奇异向量、相对奇异值和秩 |

后两项的总能量都为 $B$，每个投影都只会缩小或保持。匹配针对权重合并前的位移。所有条件采用相同的 FP32 激活端加法，求和后转回原激活精度，沿用相同的旧题、新题和原生末轮。零更新与无 Fisher 原幅度要和前述加法复核逐题核对。每个切换共 19 项，四组共 608 项。列出旧题 KL、旧题 NLL 变化和新题 NLL 增益。这里没有为移植后的位移重新优化，改变了各方法实际学习时所依赖的历史状态。指标描述在共同锚点上的扰动响应。逐投影对齐仍保留投影内部的谱形状和有效秩差异。两种能量匹配条件不保证等新任务增益，也不直接给出生成分数。

~~~bash
"$d/launch.sh" 0 ouro transfer
"$d/launch.sh" 1 inkling transfer
~~~

用主程序审核过的加法端点核对移植结果。每个底座沿用各自的环境导出，分析阶段用同一 NumPy 环境。共 608 个条件，合计 149,036 题次。单条件计时不包含模型加载和复用的锚点前向。

~~~bash
for bench in trace crg; do
    "$py" -m "$m.transfer_report" export "ouro-$bench"
    PYTHONPATH="$PWD" "$base/envs/inkling-mini-vllm035/bin/python" -m "$m.transfer_report" export "inkling-$bench"
    for model in ouro inkling; do
        OPENBLAS_NUM_THREADS=1 "$py" -m "$m.transfer_report" summary "$model-$bench"
    done
done
~~~

## 按特征值加权的方向重合度

在观察到末轮完整与逐次平方和的前八维方向接近后，利用保存的标定基及特征值补算以下统计量。对某次切换和某个 Q/V 投影 $\ell$，取参考估计器 $A$ 的前八个特征向量 $U_{A,\ell}$，用降序特征值 $\Lambda_{A,\ell}$ 构成 $F^{[8]}_{A,\ell}=U_{A,\ell}\Lambda_{A,\ell}U_{A,\ell}^{\top}$。对照方向 $B$ 的投影算子为 $P_{B,\ell}=U_{B,\ell}U_{B,\ell}^{\top}$。定义

$$
C(A\to B)=
\frac{\sum_\ell\operatorname{tr}(P_{B,\ell} F^{[8]}_{A,\ell})}
{\sum_\ell\operatorname{tr}(F^{[8]}_{A,\ell})}
=
\frac{\sum_{\ell,j\leq8}\lambda_{A,\ell j}\|U_{B,\ell}^{\top}u_{A,\ell j}\|^2}
{\sum_{\ell,j\leq8}\lambda_{A,\ell j}}.
$$

每个切换先对投影求和再计算比值，各切换等权。$C$ 一般不对称。另列 $f_A=\sum_\ell\operatorname{tr}(F^{[8]}_{A,\ell})/\sum_\ell\operatorname{tr}(F_{A,\ell})$。逐切换有 $f_A C(A\to B)$ 等于这八个方向投在 $B$ 内的部分占完整参考矩阵总迹的比例。该项没有计入第九维及后续方向在 $B$ 内的投影。对于旧任务的 LoRA 输入因子，只使用其行空间充当 $B$。激活方向使用未中心化的输入二阶矩。

[导出和汇总](alignment.py)从审核后的无 Fisher 检查点重建旧 A，核对方向文件、投影键和标定谱次序。导出的 alignment.npz 只含各个源特征向量投影到比较子空间的长度平方及来源记录，特征值取自 study.json。导出时对 study.json 全文记录 SHA-256，避免离线复算时因投影顺序改变而错配谱与方向。汇总时复核未加权的重合度与原始 angles 表、前八维占比与 modes 表一致。switches.csv 的 plain、weighted、top_share、covered_over_trace 依次对应未加权的重合度、$C$、$f_A$、$f_A C$。投影范围为全部、仅 Q、仅 V。该统计量在原有标定题上计算，各估计器使用同一批样本。真实开发题上的 KL 和任务得分另计。

在完成 audit 和 facts 后运行。无需额外模型前向或求导。

~~~bash
for bench in trace crg; do
    "$py" -m "$m.alignment" export "ouro-$bench"
    PYTHONPATH="$PWD" "$base/envs/inkling-mini-vllm035/bin/python" -m "$m.alignment" export "inkling-$bench"
    for model in ouro inkling; do
        OPENBLAS_NUM_THREADS=1 "$py" -m "$m.alignment" summary "$model-$bench"
    done
done
~~~

## 记录与回读

~~~bash
sdk=/root/.cache/looplora/swanlab-venv/bin/python
PYTHONPATH="$PWD" "$sdk" -m "$m.tracking" send
PYTHONPATH="$PWD" "$sdk" -m "$m.tracking" verify
~~~

[在线记录](tracking.py)在主面板、位移移植、补充生成、CPU 数值复核与 Ouro 同引擎复测均审核完成后，将各次切换的汇总标量记到私有项目 loora。每条记录的横轴是切换后的阶段编号。排序检查在文末，完成导出和分组汇总后再上传。回读逐项核对横轴、数值和完成状态。rank_L 与 rank_loss 分别为逐投影对齐后、在全部六种方法之间对旧 KL 和旧题丢分的排序一致率。joint_coverage 和 tied_coverage 为按参考特征值加权的方向重合度，top_share 为对应前八维占完整迹的比例。线上不含开发题、生成答案和权重。

## 如何读逐项分解

为区分更新幅度、对旧题的敏感程度和跨轮叠加，在每个相邻切换计算以下恒等式。$U=\sum_{\ell}\|E_\ell\|_F^2$ 是合并舍入前的更新能量，$L$ 是在部署精度下实测的旧题 KL。

$$
L=\tfrac12\, U\; \frac{S}{U}\; \frac{J}{S}\; \frac{2L}{J}.
$$

$S/U$ 是沿该次更新方向的单位能量逐轮响应，包含锚点、投影间能量分配和投影内部方向等因素。$J/S$ 是跨轮相长或抵消比例。$2L/J$ 表示完整更新与局部二阶预测的差异，可包含非线性、路由切换和精度误差。该[分解](decomposition.py)只是代数恒等式。比较两个条件时逐切换取比值，再在相同支持上取几何平均，使各项乘积仍等于 KL 比值。相关量不超过 $10^{-12}$ 的切换单列为缺失。其他结果表沿用算术均值。

另从旧主实验和消融的全量测试矩阵读取任务 $i$ 学完当时的得分、学完 $i+1$ 后对任务 $i$ 的即时分差、对任务 $i+1$ 的新任务增益以及到末阶段的旧任务分差。在每次切换内对六条原生训练轨迹计算描述性 Spearman 相关，等值使用平均秩，常数列留空。这部分只对原生检查点计算，测试分数与本次开发题前向独立列出。


## 离线重建汇总与图

四组逐题数值包各含 study.json、每个检查点对的压缩数组，以及 alignment.npz、transfer.npz、transfer_scores.npz、ordering.npz、history.npz、score_grid.npz、precision.npz 与对应的摘要。Ouro 两组另含 replication.npz 和 replication.sha256。汇总表可以在仅有 NumPy 的机器上离线复算。命令默认使用原始目录，也可传入已解压的数值包根目录。下例把结果写到独立目录，保留已发表文件。绘图另需 Matplotlib。

~~~bash
m=experiments.loop-interventions-seed11
packets=/data0/ziyi/looplora/loop-interventions-seed11/exports
dest=$(mktemp -d)
export OPENBLAS_NUM_THREADS=1
python -m "$m.tables" --root "$packets" --out "$dest"
for group in ouro-trace ouro-crg inkling-trace inkling-crg; do
    python -m "$m.transfer_report" summary "$group" --root "$packets" --out "$dest"
    python -m "$m.transfer_scores" summary "$group" --root "$packets" --out "$dest"
    python -m "$m.alignment" summary "$group" --root "$packets" --out "$dest"
    python -m "$m.score_match" "$group" --root "$packets" --out "$dest"
    python -m "$m.precision_report" summary "$group" --root "$packets" --out "$dest"
    python -m "$m.ordering" summary "$group" --root "$packets" --out "$dest"
    python -m "$m.history" summary "$group" --root "$packets" --out "$dest"
done
for group in ouro-trace ouro-crg; do
    python -m "$m.replication_report" summary "$group" --root "$packets" --out "$dest"
done
python -m "$m.present" --root "$dest"
python -m "$m.precision_report" present --out "$dest"
python -m "$m.replication_report" present --out "$dest"
python -m "$m.transfer_scores" present --out "$dest"
python -m "$m.present" --supplement ordering --root "$dest"
python -m "$m.present" --supplement history --root "$dest"
python -m "$m.figures" --root "$dest"
~~~

[基线名称和补充报告](present.py)在发布时统一，保留原始分析程序与验证记录中的源码摘要。

[读取与交叉校验](reading.py)重新计算预期规模，核对不同表格中的切换、条件均值、四次旋转、移植能量和乘积恒等式。[表格导出](present.py)按同一规则生成七份中文明细，[数值复核](precision_report.py)、[同引擎复测](replication_report.py)、[六种位移的生成得分](transfer_scores.py)、[排序一致率](ordering.py)与[历史输入因子](history.py)各生成一份。[绘图](figures.py)生成十一幅单图和一份多页 PDF。总览与论文段落另行整理。每组完整精度的 CSV 按下表查询。

| 研究问题 | 对应文件 | 口径 |
| --- | --- | --- |
| 屏蔽方向的直接结果 | macro、effects、contrasts、rotation | 分别为等权均值、逐切换记录、配对差、四个旋转的离散度 |
| 达到原有新题增益的一定比例 | curves、hits、matched、matched_common | 五点曲线、目标覆盖和逆向区间、两两共同支持、所有方向共同支持 |
| 新题变化 | new_task | 相对真实终点的逐题 NLL 改善、首词元变化、分差、翻转和 CRG 格式造成的失分数。该项是观察到 Ouro × CRG 的平均似然与生成分数变化方向相反后增加的分析 |
| 贪心生成 | generation | 旧题参照更新前模型，新题参照真实下一检查点。wrong 为由对转错的数量，right 为由错转对的数量 |
| 跨轮局部与完整更新 | call_effects、cross、signs、arm_differences | 逐切换的协方差和实测 KL、跨切换汇总、正负号组合、各原生方法之差 |
| 响应与历史测试分数 | factors、factor_ratios、adjacent_test、ranks | 单项分解、几何平均比、同一方法的开发与测试结果、每个切换内的方法间秩相关 |
| 输入方向 | angles、modes、calibration | 等维方向重合度、完整迹与前八维比例、标定统计 |
| 共同方向上的真实位移 | updates、exposures、exposure_summary | 能量、投影到前八维的响应、各切换的统计摘要 |
| 移植实验 | transfer_switches、transfer_macro、transfer_paired | 逐切换、均值、方法间配对差 |
| 方向与旧题响应的相对排序 | ordering 下的 responses、switches | 各方法的方向响应、逐次切换的两两排序和一致率 |
| 历史输入因子和方向 | history 下的 responses | O-LoRA 最近与全部历史子空间内的能量比例及对应旧题变化 |
| 数值误差与重复检查 | rounding、audit_repeats、generation_continuity、continuity、additivity | 精度、重复端点、跨切换文本和得分、跨切换 NLL、导数加和 |
| 校验摘要 | verification.json、transfer_verification.json | 运行环境、面板摘要、文件摘要、样本计数与核验记录 |

同一条件在不同表格中名称一致。zero 为旧锚点，raw 为原位移。方向顺序是 own、activation、local、multi-local、diag、tied、joint、prediction。后缀 .r 为四个条件旋转结果的平均，.r1 至 .r4 为各次结果。.c 表示同层 Q/V 共用旋转。scheme 的取值 adjacent、unfolded、coupled、terminal 依次表示相邻、激活端加法、同层共用旋转和累计更新。配对差的负值数按切换统计。lo 和 hi 为抽样区间，min 和 max 在配对表里表示逐切换剔除后的上下界。


## 补充诊断 · 匹配新任务的实际生成得分

看到 Ouro 上新题平均 NLL 增益与实际生成分数出现反向变化，另在新增生成前确定以下分析。它只用已有模型和相同的开发题。仍保留原来的固定幅度和 NLL 匹配两种结果。

**生成**　对原更新、8 个方向和每方向 4 个条件旋转的 41 个模型状态，在原来的 25%、50%、75% 三档上补齐新旧两侧的贪心输出。每个切换重做一次旧端点和真实新端点，核查两次执行的差异，分析沿用首轮的 0 与 100% 端点。32 个切换共 4,000 个生成条件，980,500 条输出，含重复。每项逐题重计分并核对对应教师强制条件的因子摘要。[生成](score_grid.py) · [复核](score_packet.py) · [计算](score_match.py)

**匹配**　对每道题用同一提示的旧检查点作参照。设新任务真实更新的平均生成分数变化为 $g$，在 $g>0$ 的切换上分别取 $0.5g$ 和 $0.8g$ 为目标。对每条五点曲线取第一次向上达到目标的相邻两档。设这两档的平均生成增益为 $g_0,g_1$，对目标 $h$ 有 $g_0<h\le g_1$，则取 $w=(h-g_0)/(g_1-g_0)$。以概率 $w$ 选高一档模型，余下概率选低一档。模型选择与题目无关。新题与旧题使用同一混合权重。报告两个已经实测模型的预期旧题分差、预期丢分和预期旧题 KL。旋转对照先逐模型计分，再以均匀权重计算曲线。这里的 KL 是各模型 KL 的期望。表内平均幅度只用于描述所选两档，不能直接解释成某个中间权重单模型的得分。

**覆盖**　分别在两臂都能达到目标、全部 17 条均值曲线都能达到目标、两臂同时能达到生成和 NLL 两种目标的切换上汇总。记录所有未达到的目标、非正的原增益、逆向区间、多个向上交点和单个旋转结果。每次切换等权。固定支持和混合权的配对区间仅描述题目抽样变化。

**四折核查**　全样本拟合的新题平均差按构造等于零。固定同一任务的预选 ID 哈希顺序，以题目从 0 开始的序号模 4 分折。两个底座和新旧角色共用分折。只用其余三折的新题决定原增益是否为正、目标、覆盖与混合权。留出折重新测量新题增益及其相对于留出折原增益相同比例的偏差、两臂新题增益差、旧题得分和 KL。留出折出现负增益也保留。先按题数在每次切换内合并，再对切换等权。偏差绝对值先在各留出折取均值的绝对值。另列四折均有支持的切换。开发题曾参与方案选择，这一步检查匹配的稳定性。

在完成标定后可运行生成。先按上文完成主面板的 audit 和 facts，再按各自环境运行 score_packet。最后用统一环境从数值包计算结果。

~~~bash
"$d/launch.sh" 0 ouro score_grid
"$d/launch.sh" 1 inkling score_grid
for bench in trace crg; do
    "$py" -m "$m.score_packet" "ouro-$bench"
    PYTHONPATH="$PWD" "$base/envs/inkling-mini-vllm035/bin/python" -m "$m.score_packet" "inkling-$bench"
    for model in ouro inkling; do
        OPENBLAS_NUM_THREADS=1 "$py" -m "$m.score_match" "$model-$bench"
    done
done
~~~

score_points 列出每档的新旧分差及旧 KL。score_hits 在 fold 为 −1 时给出全样本拟合和每次旋转，在 fold 为 0 至 3 时给出各折的拟合和留出结果。score_matched 的 support 列中，pair、common 和 both 分别对应上述三种覆盖方式。same_nll 固定与 both 相同的切换，改用 NLL 达标时的两档混合权计算生成结果，这时两侧新题生成分数允许不同。score_heldout 和 score_crossfit 分别列出逐次切换和汇总的留出折核查。score_verification.json 给出重计分、端点重复与数值包摘要。


## 补充检查 · 完整步长的数值敏感性

这项检查在观察到六条轨迹的完整步长结果后提出。令

$$
\Delta=L_+-\sum_t L_t=(L_+-\bar L)+(\bar L-\sum_t L_t),
$$

其中 $L_t$ 为只在调用 $t$ 使用更新后投影的旧题 KL。先用已有逐题记录复算两项。在原生部署精度下，32 个相邻切换中，InfLoRA 和 Multi-depth Fisher 的 $\Delta>0$ 分别出现 2 次和 7 次。完整步长测量中，单轮之和包含多次独立的有限精度前向，跨轮项 $X/2$ 来自原点的局部展开。

在查看 CPU 的更新后结果之前，每项旧任务固定取原开发面板哈希序的前四题，保留完整的参考答案评测位置。两个底座、六种方法、所有计算方式共用该顺序。在每种方法原有锚点上重做所有调用和逐次单轮的注入。旧题面板选取只用于数值检查，不用于替换主结果。

| 计算方式 | 旧锚点 | 更新后投影 |
| --- | --- | --- |
| 原部署同题 | 主面板实际旧投影 | 主面板实际新投影，直接读取相同四题的逐题记录 |
| CPU 重折 | 以 BF16 底座重建旧投影，再转 FP32 | 同法重建新投影，再转 FP32 |
| CPU 原位移 | 沿用上一行旧投影 | 加合并舍入前的位移，用 FP64 计算加法后转 FP32 |
| CPU 固定专家 | 同上 | 与上一行一致。仅 Inkling，使用旧锚点记录的各位置专家索引，重新计算路由权重 |

[实现](precision.py)使用完整 CPU 文本模型，浮点参数提升到 FP32。保留每个投影的旧新端点平方距离，对照 GPU 记录的两端距离。相等的距离不能保证两个实现上的投影逐元素相同。原部署与 CPU 重折同时改变设备、分批、算子和计算精度。后两项在同一 CPU 路径上依次替换位移和路由。固定专家前核验锚点复放的隐藏状态完全相同。

每组同时列主面板与所选题的 $X/2$ 和 $\Delta$。局部响应来自原部署精度计算的方向导数。CPU 复算只测完整步长，不用两种计算路径的差估计高阶导数。各次切换只抽四题，符号统计对抽到的题可能敏感。


原机使用各自的 Python 环境和已有的同题前向记录。检查两种底座时各启动一个独立的 CPU 进程。Inkling 把完整专家权重加载到内存，需为单进程预留约 130 GiB 主存。

~~~bash
export CUDA_VISIBLE_DEVICES="" OPENBLAS_NUM_THREADS=1
OMP_NUM_THREADS=20 MKL_NUM_THREADS=20 "$py" -m "$m.precision" ouro
PYTHONPATH="$PWD" OMP_NUM_THREADS=24 MKL_NUM_THREADS=24 \
    "$base/envs/inkling-mini-vllm035/bin/python" -m "$m.precision" inkling
~~~


主面板和 CPU 前向均完成后，[导出与检查](precision_report.py)使用原环境重新分词、核对检查点与主面板记录，再从两端投影的距离和逐题 KL 生成单独的数值包。统计与文档生成沿用统一 NumPy 环境。

~~~bash
for bench in trace crg; do
    "$py" -m "$m.precision_report" export "ouro-$bench"
    PYTHONPATH="$PWD" "$base/envs/inkling-mini-vllm035/bin/python" -m "$m.precision_report" export "inkling-$bench"
    for model in ouro inkling; do
        OPENBLAS_NUM_THREADS=1 "$py" -m "$m.precision_report" summary "$model-$bench"
    done
done
"$py" -m "$m.precision_report" present
~~~

离线复算时，只需在每组运行 summary 命令，并按上文指定 --root 与 --out。在四组明细和补充生成都汇总完成后运行 present 并指定 --out。输出保存在报告的 precision 子目录，按设置分别给出 switches、summary、checks 三个 CSV 和 verification.json。每个检查点对的首四题均保留在 precision.npz 数值包。


## 补充检查 · 在同一次生成中复测全部幅度

Ouro 上首个补测完成的切换为 MeetingBank → Py150。固定提示、权重因子与贪心配置，跨进程重复的两个端点共有 512 条输出，其中 120 条文本和 88 条逐题分数不同。首次生成和随后补测分别在各自的进程内完成。单次端点差异无法给其他状态提供误差上界。

据此增加对 Ouro 两个基准所有 16 次切换的复核。对一个切换，[复测程序](replicate.py)在同一个 vLLM 引擎内顺序运行首轮 42 个状态和三档中间幅度的 123 个状态，再重复真实更新和零更新。每次加载后及两侧生成结束后均从底座权重和 LoRA 因子在设备上独立构造合并投影，逐元素核对 vLLM 内的实际 Q/V 切片，记录指纹。完整切换通过校验后一起发布。若中断，未完成的切换从首个状态重做。不同切换允许复用引擎。

[复测审计](replication_report.py)核对所有原始收据、因子和逐题 ID，从生成文本复算得分。保留原先由两个批次组成的五档曲线。另对复测曲线独立估计新题原增益、目标、覆盖切换与两档模型的概率。比较分为以下两组。

1. 对首次有解的全部切换和折，固定原来的两档和概率，在复测得分上测新旧分差。此时新题增益可以有差异，教师强制 KL 与第一次保持一致。
2. 两次均有解时，在两臂、两次测量共同覆盖的切换或留出折上比较原匹配、固定权重复测和重新拟合。设 $w,w'$ 为五档上的选择概率。用 $\sum_j |w_j-w'_j|/2$ 衡量两次选择的差别。四折留出时，每个切换先按题数汇总分差，权重变化在成功的折和两臂间等权平均。最后对切换等权。

复测另外核对两个独立引擎内的实际 Q/V 权重指纹。零更新和原更新各有一个端点，分别取自五档复测和六种位移的移植生成。后者的全部端点输出与首轮逐条一致时，复测相对首轮的端点输出差异也就是两次记录了部署权重指纹的生成差异。该检查不识别数值差异的具体来源。

主表继续采用首次记录。复测用于描述同一设置下生成与拟合的变动，两次执行间 GPU、设备负载与引擎进程可能一起改变。复测覆盖相同题目和训练种子。

~~~bash
"$d/launch.sh" 0 ouro replicate
for group in ouro-trace ouro-crg; do
    "$py" -m "$m.replication_report" export "$group"
    OPENBLAS_NUM_THREADS=1 "$py" -m "$m.replication_report" summary "$group"
done
"$py" -m "$m.replication_report" present
~~~

每条复测命令可指定切换分片。上文中主面板与补充生成审核完毕后运行 export，完成下文移植生成的 summary 后，再运行复测的 present。离线复算只运行 summary 与 present。报告的 replication 子目录保留五张重新匹配的 score 表、逐切换模型权重与会话核对记录、逐状态差异 changes、每次拟合的 weights 以及两套支持上的 sensitivity。


## 补充检查 · 相同旧检查点上的六种位移与实际生成得分

在上述移植的教师强制结果中，逐投影对齐后 InfLoRA 与 Multi-depth Fisher 的平均旧题 KL 在四组设置中均处于最低两位，Multi-depth Fisher 的平均新题 NLL 增益在四组中均高于 InfLoRA。由于其他方向干预中参考答案似然变化与生成得分变化的符号有时不同，增加以下行为核查。

- 保留全部 32 次相邻切换、6 种方法、3 种位移幅度和同一开发面板。每个切换在相同的 vLLM 引擎内运行零更新、18 个位移，再重做无 Fisher 原更新和零更新。共 672 个状态，164,724 条生成。先按任务原有的规则逐题评分，比较相对共同锚点的旧分差、新分差和逐题丢分。分差为更新后减去更新前。设逐题分数为 $s$，旧题逐题丢分为 $100\max(s_{\text{前}}-s_{\text{后}},0)$。首尾重复的两个状态只用于核查。同时列出所有方法对的配对差，先在每个切换内按题平均，再对切换等权。
- 复用移植程序的原始位移和缩放系数。将 $W_i^{(0)}$ 的分支与缩放后的增量沿秩维拼接，在 FP32 下合并，再转为部署权重精度。顺序 LoRA 的前后差和 SD-LoRA 的历史系数变化保留全部因子。零更新与无 Fisher 原更新分别要求与原面板的旧、新因子逐元素等价。核对 vLLM 内的 Q/V 权重以及首尾重复。按数值包内 keys 的顺序记录每个投影与部署后旧锚点的平方距离。
- 预算在合并前对齐。部署后的权重受 BF16 舍入影响。原移植中的 KL 与 NLL 使用折叠锚点上的 FP32 激活端残差，两条路径的数值可以不同。该项检查度量共同锚点上一次已学更新的转移表现。跨方法转移改变了生成时的历史状态，因此单列原生轨迹的历史分数。区间仅覆盖固定模型下开发题的抽样波动，不覆盖训练和生成的变化。


[生成与投影核查](transfer_generate.py)要求先完成对应切换的 transfer 测量。校验和数值包[导出](transfer_scores.py)使用同一模型的 Python 环境，并在前文相应的主面板和位移移植核查完成后运行。旧新题分数、两种能量、逐项配对与重复记录保存在报告的 transfer-scores 子目录。

~~~bash
"$d/launch.sh" 0 ouro transfer_generate
"$d/launch.sh" 1 inkling transfer_generate
for bench in trace crg; do
    "$py" -m "$m.transfer_scores" export "ouro-$bench"
    PYTHONPATH="$PWD" "$base/envs/inkling-mini-vllm035/bin/python" -m "$m.transfer_scores" export "inkling-$bench"
    for model in ouro inkling; do
        OPENBLAS_NUM_THREADS=1 "$py" -m "$m.transfer_scores" summary "$model-$bench"
    done
done
"$py" -m "$m.transfer_scores" present
~~~

## 输入方向与旧题变化的排序一致率

这项补充统计是在看到移植的教师强制测量后加入的。固定旧检查点、任务切换和能量规则，比较六种真实 Q/V 位移的相对次序。只复用保存的标定方向、位移和评测结果，无新前向或训练。

设方向估计器为 $b$，其在投影 $\ell$ 上的八组特征对为 $(\lambda_{b,\ell j},u_{b,\ell j})$，旧 A 取单位权重。$s_{a,\ell}$ 是移植实验已用的方法 $a$ 的位移缩放系数。先在每个投影内计算响应，按缩放系数的平方加权后再求和。

$$
H_b(a)=\sum_\ell s_{a,\ell}^2\sum_{j=1}^8
\lambda_{b,\ell j}\| E_{a,\ell}u_{b,\ell j}\|_2^2 .
$$

同一次切换内，任取两种方法，判断 $H_b$ 较小的一方是否有更小的旧 KL。另以旧题逐题丢分和净损失重复计算。净损失为旧检查点得分减去移植后得分，可能为负。顺序相同计 1，相反计 0，任一侧差值不超过两者绝对值较大者的 $10^{-10}$ 计 0.5。每次切换先对 15 对等权，再对切换等权。附加两个子集分别取无 Fisher、LoRA、O-LoRA 和 SD-LoRA 内的 6 对，以及 InfLoRA 与 Multi-depth Fisher 这 1 对。子集沿用全部方法的共同能量预算。方法对共享检查点和样本。结果描述给定候选方法的相对次序，没有对新任务增益做匹配。

[计算和核对](ordering.py)先用已保存的位移逐投影复算 $H_b$ 的各项，核对未缩放时的总响应、方向摘要、端点签名以及实际使用的缩放系数。数值包仅保存各投影的响应。完成位移移植的两种评测、五档生成和分组汇总后执行以下命令。离线复算可直接使用上文的汇总命令。 [排序结果](report/ordering.md)

~~~bash
for bench in trace crg; do
    "$py" -m "$m.ordering" export "ouro-$bench"
    PYTHONPATH="$PWD" "$base/envs/inkling-mini-vllm035/bin/python" -m "$m.ordering" export "inkling-$bench"
    for model in ouro inkling; do
        OPENBLAS_NUM_THREADS=1 "$py" -m "$m.ordering" summary "$model-$bench"
    done
done
"$py" -m "$m.present" --supplement ordering
~~~

## 历史输入因子与旧任务敏感方向

这是查看排序后增加的离线分析。先对比 InfLoRA、Multi-depth Fisher 各自与其他四条 Q/V 轨迹的差别，再单列 O-LoRA 对照。前文的旧 A 使用无 Fisher 旧检查点中新增加的输入因子。这里另取 O-LoRA 自身保存的输入因子。对学完任务 $i$ 的投影 $\ell$，将 O-LoRA 的 $A_i,\ldots,A_1$ 按行拼接，对其转置做 FP64 约化 QR 分解。检查行满秩。取所得正交基的前 8 列或全部 $8i$ 列作为 $V_\ell$，分别表示最近和全部历史。每种移植位移使用同一组 $V_\ell$。

对每个 Q/V 投影先按上文的六种方法最小能量缩放，记结果为 $\widetilde E_\ell=s_\ell B_\ell A_\ell$。计算

$$
f(V)=\frac{\sum_\ell\|\widetilde E_\ell V_\ell\|_F^2}
{\sum_\ell\|\widetilde E_\ell\|_F^2}.
$$

[O-LoRA 的训练损失](../../looplora/o_lora.py)含新旧输入因子交叉 Gram 绝对值之和。这里测的是更新能量比例，还取决于输出因子。原生轨迹的 $U,S/U$ 和旧 KL 用各自真实更新。移植的 KL、分数和方向响应复用逐投影对齐后的原测量。按切换比较方法，平局容差沿用上文的相对阈值。计数时把平局单列。每次切换含八对跨组比较，相关性与样本复用同前。

[实现](history.py)仅在 CPU 上读取已归档因子，与原移植实验逐投影核对缩放、检查点与任务。没有新生成。每个 Q/V 投影的子空间能量另存为 history.npz，汇总与表格支持离线复算。 [逐组计数和原始值](report/history.md)

~~~bash
for group in ouro-trace ouro-crg inkling-trace inkling-crg; do
    OPENBLAS_NUM_THREADS=1 "$py" -m "$m.history" export "$group"
    OPENBLAS_NUM_THREADS=1 "$py" -m "$m.history" summary "$group"
done
"$py" -m "$m.present" --supplement history
~~~
