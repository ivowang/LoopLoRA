# 历史任务的预测漂移与细化漂移

[论文 §3.2](../../paper.md#32-共享权重的多读出-fisher) · [命题与证明](../../docs/studies/shared-fisher-lora/method.md) · [主结果与历史矩阵](../../docs/README.md)

[全量漂移结果和图表](report/overview.md) · [六种非 Fisher 顺序基线的 48 组比较](report/baselines.md) · [任务影响与逐题正确性变化](report/sensitivity.md) · [首阶段位移与历史摘要](report/directions.md)

| 训练阶段 × 旧任务 | TRACE | CRG |
| --- | --- | --- |
| Ouro | [全部 11 张矩阵](report/ouro-trace.md) | [全部 11 张矩阵](report/ouro-crg.md) |
| Inkling | [八种配置](report/inkling-trace.md) · [Final Fisher 等三种](../inkling-fisher-ablation-seed11/report/drift-trace.md) | [八种配置](report/inkling-crg.md) · [Final Fisher 等三种](../inkling-fisher-ablation-seed11/report/drift-crg.md) |

表格使用 $10^{-3}$ nat。[逐单元数据](report/cells.csv)、[配对差和区间](report/intervals.csv)、[未舍入汇总](report/summary.json) 及 SwanLab 曲线使用 nat。

本目录原始测量共 38 条轨迹，包括每组的六种非 Fisher 基线和两档 Multi-depth Fisher，以及 Ouro 上的 Final Fisher、无 Fisher 和 Fisher(2,4)。[Inkling 的六条独立轨迹](../inkling-fisher-ablation-seed11/report/overview.md)含 Final Fisher、无 Fisher 和 Fisher(2)。合并后的两种底座共 36 条主表轨迹和 8 条额外对照。另有 [12 条梯度路径与保留目标对照](../fisher-paths-seed11/report/overview.md)。[按底座和基准查阅](../../docs/README.md#各阶段的漂移)

## 结果与计量范围

本目录 38 条轨迹的全量测量覆盖 1,005,537 个逐题配对、14,927,520 个参考答案位置和 887,752 个单列的 EOS 位置。同一道题在多个方法和训练阶段被重复测量。联合 KL 分解的逐位置最大绝对误差为 $1.29\times10^{-14}$ nat。Ouro 上按深度分组的分解最大绝对误差为 $7.11\times10^{-15}$ nat。

两档 Multi-depth Fisher 与六个基线比较时，以下为末阶段 $R$ 低于相应基线的旧任务数。每行按两个底座和两个任务流合计 $2\times(7+9)=32$ 项。同一行内各列使用同一套 Multi-depth Fisher 测量，对照方法各有自己的学习轨迹。

| 秩 | LoRA | O-LoRA | SD-LoRA | InfLoRA | HiDe-Prompt | CODA-Prompt |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 8 | 32/32 | 32/32 | 32/32 | 4/32 | 29/32 | 32/32 |
| 32 | 32/32 | 32/32 | 32/32 | 2/32 | 28/32 | 32/32 |

[秩 8 逐任务差值](report/baselines-r8.svg) · [秩 32 逐任务差值](report/baselines-r32.svg) · [漂移与遗忘](report/forgetting.svg) · [Ouro 的同结构消融](report/tasks.svg)

四项设置中，两个秩的 Multi-depth Fisher 相对 InfLoRA 的 $R$ 和 $M$ 宏平均均更高，相对另外五种基线均更低。逐项剔除旧任务后，48 组比较中有一组的 $\Delta R$ 发生符号变化。Ouro TRACE 秩 8 相对 HiDe-Prompt 的 $\Delta R$ 由全任务 $-13.62$ 变为去掉 FOMC 后的 $+0.72$，单位均为 $10^{-3}$ nat。

HiDe-Prompt 的旧提示保持冻结，共享的词表残差在新阶段继续标定。Ouro TRACE、Ouro CRG、Inkling TRACE 和 Inkling CRG 分别有 11/7,594、40/3,600、24/7,594 和 16/3,600 条记录从习得到末阶段改变路由。各任务内仅保留路由未变的记录，再对任务等权平均，所得 $R$ 分别为 37.09、327.96、156.89 和 179.92。分组均值见各套矩阵中的路由表。

## 测量问题

用已完成的原生末轮监督实验检验三个问题。多读出 Fisher 相对单末轮标定时，跨深度的相对支持度漂移是否更低？在平均预测或末轮漂移没有降低的任务上，这种变化是否仍可见？不同持续学习方法的漂移与即时表现、净习得和旧任务分数变化如何对应？

此协议在读取测量结果前确定。沿用已有种子 11、检查点和测试集。主实验分数已经公开。此处不重新训练，不改动选模或测试计分。

## 比较对象

| 底座 | 任务流 | 统一诊断读出 | 配置数 | 每配置的旧任务与后续阶段配对数 |
| --- | --- | --- | ---: | ---: |
| Ouro | TRACE 顺序 1 | 2、3、4 | 11 | 28 |
| Ouro | CRG Algorithmic | 2、3、4 | 11 | 45 |
| Inkling | TRACE 顺序 1 | 2、3 | 8 | 28 |
| Inkling | CRG Algorithmic | 2、3 | 8 | 45 |

共 38 条训练轨迹，342 个阶段检查点，1,387 个 $i<k$ 的任务与阶段配对。每套均含顺序 LoRA、O-LoRA、SD-LoRA、InfLoRA、HiDe-Prompt、CODA-Prompt、Multi-depth Fisher 秩 8 和秩 32。离线混合训练中每项任务从起点即出现，缺少可比的逐任务习得锚点，保留其独立的[离线比较](../mixed-lora-seed11/README.md)。

Ouro 另含同结构秩 8 的无 Fisher、Final Fisher（4）和 Fisher(2,4)。主要机制对照是 Fisher(2,3,4) 与 Final Fisher（4），另与 Fisher(2,4)、无 Fisher 比较。四者首阶段的 LoRA 因子相同，另列第一项任务 $1\to k$ 轨迹。三组启用 Fisher 的配置在每个标定批次均使用六次观测，加入第 3 轮也会改变其余轮次的权重。

跨方法比较覆盖六种非 Fisher 顺序基线。每种方法分别与自身习得时的分布比较，再按同一道题配对计算方法之间的漂移差。秩 8 是原定配对比较的参照。在首批 TRACE 结果之后，补充秩 32 对六个基线的相同统计。两个底座、两个基准和两个秩合计 $2\times2\times2\times6=48$ 组比较。每组并列给出漂移与行为分差。不同方法在首个阶段就可能有不同的预测，外部方法之间的比较不单独识别 Fisher 标定读出的作用。

## 固定前缀与读出

1. 测量每个有后续阶段的旧任务的全部测试题，使用主评测记录的行顺序和生成用的指令 token。按任务验证样本 ID、测试文件、查询缓存和检查点。训练和 Fisher 标定不读取本次诊断数据。沿用官方测试集，TRACE 早期设计曾接触该测试集。
2. 参考答案按底座 tokenizer 单独编码，保留原始空白。对第 $j$ 个参考 token 的预测只使用指令和前 $j-1$ 个参考 token。最多保留主评测的该任务生成预算，以免长答案改变指令截断。每题的主统计覆盖预算内的全部参考 token，排除额外添加的 EOS。另报只取首个位置、去掉首位置后的其余位置和完整答案后仍有预算时的 EOS 位置，单列有效题数。ScienceQA 的 12 token 预算包括答案之后的部分解释。
3. 所有配置均以相同的原生模型读出进行因果前向。低秩方法按主评测合并权重。两种提示方法用已存的无提示、仅指令查询，按当前阶段的真实推理路由选取或组合 32 个提示，保留 HiDe 的阶段词表残差。不给方法提供任务号或答案以选择提示。Inkling 每次读出均通过原生循环后层及输出变换。
4. 本次使用原生 PyTorch 教师强制前向获取所有读出和全部词表分数。原主表的行为指标仍取自 vLLM 自由生成。参考答案提供前缀并确定测量位置，KL 在全部候选词上计算。深度等权，方向始终为旧模型到后续模型。不同底座的词表与深度集合不同，仅在底座内比较数值。

## 测量与校验

记 $p_{s,d}$ 为阶段 $s$ 在读出 $d$ 的分布，$m_s=\sum_d\pi_d p_{s,d}$，$\rho_s(d\mid y)=\pi_dp_{s,d}(y)/m_s(y)$。逐前缀计算以下量，均以自然对数为底，单位为 nat。

| 统计量 | 计算 |
| --- | --- |
| 单读出漂移 $L_d$ | $\mathrm{KL}(p_{i,d}\Vert p_{k,d})$，其中 $L_D$ 是末轮漂移 |
| 联合漂移 $J$ | $\sum_d\pi_d L_d$ |
| 预测漂移 $M$ | $\mathrm{KL}(m_i\Vert m_k)$ |
| 细化漂移 $R$ | $\sum_y m_i(y)\mathrm{KL}(\rho_i(\cdot\mid y)\Vert \rho_k(\cdot\mid y))$ |
| 深度互信息 $I_s$ | $\sum_d\pi_d\mathrm{KL}(p_{s,d}\Vert m_s)$，分别取 $s=i,k$ |

独立计算 $R$ 的后验表达式，核验 $J=M+R$，记录最大逐位置误差和非负性。旧新阶段相同应为零。另以高精度小例子检查联合分布的直接计算、深度交换以及读出合并。对 Ouro 再将深度归并为 $\{3\}$ 与 $\{2,4\}$，用归并后的后验 KL 定义 $R_{3\mid24}$。由条件 KL 链式法则，

$$
R_{234}=\tfrac23 R_{24}+R_{3\mid24}.
$$

这里 $R_{24}$ 在两个端点重新等权。$R_{3\mid24}$ 描述第三轮相对两个端点的后验变化。该分解使用同一次前向。

## 汇总与解释

先平均题内位置，再平均任务内的题。主结果取各旧任务 $i\to K$ 的等权平均，每条 TRACE 轨迹有 7 项，CRG 有 9 项，与 BWT 的配对相同。另列每个 $i<k$ 的矩阵和各阶段旧任务均值，跨阶段汇总时对 $k=2,\ldots,K$ 等权。次要位置集合只汇总有观测的题和任务。

以相应秩的 Multi-depth Fisher 减对照，逐题配对。对固定任务流内每项任务独立按测试记录有放回重采样 2,000 次，保留同题的方法与阶段对应关系，给出末阶段差值的 2.5% 和 97.5% 分位数。区间仅刻画题目抽样，不包含种子、顺序、训练或数值重跑的不确定性。每组单独给出区间，未做多重比较校正。另列 $R$ 减小且 $M$ 或 $L_D$ 未减小的任务数。

重复指令按测试集原频数计入。TRACE 的 Py150 有 2,000 条记录、1,849 种指令，NumGLUE-ds 有 325 条记录、321 种指令。为检查同指令内的依赖，另按完整评测指令 token 序列分组，在任务内有放回抽取原组数的组，保留命中组的全部记录，并按实际抽中的记录数平均，再对任务等权平均。该敏感性分析与主分析共用相同点估计。两组区间只针对 $i\to K$ 的记录，阶段曲线不附区间。

与已有即时表现、净习得、BWT 和两端 $I_s$ 一起解读。若在两个阶段内分别都有各深度预测完全相同，则两阶段均有 $\rho_s=\pi$，此时 $R=0$，跨阶段的 $M$ 仍可很大。$R$ 描述深度间相对支持度的变化，不衡量准确性或单调改善。不同方法的锚点、路由、参数量和优化过程各有差异。单次任务流的关联无法识别因果效应。


## 位移大小与方向的补充检查

在全量前向前，另增加仅使用已存权重的描述性检查。限定在 Ouro 四组共享首阶段的秩 8 消融。给定后续阶段 $k$，计算 $E_{\ell}=\sum_{1<j\le k}B_{j,\ell}A_{j,\ell}$ 和 $U=\sum_\ell\|E_\ell\|_F^2$。把同一组位移分别代入首阶段三种 Fisher 标定得到的摘要 $C_\ell$。无 Fisher 轨迹也接受相同的离线测量。

$$
H(C)=\sum_\ell\|E_\ell C_\ell\|_F^2,\qquad
H_{\mathrm{iso}}(C)=\sum_\ell\frac{\|E_\ell\|_F^2\|C_\ell\|_F^2}{n_\ell},\qquad
a(C)=H(C)/H_{\mathrm{iso}}(C).
$$

若在每个投影的 $n_\ell$ 维输入空间施加独立均匀正交旋转 $Q_\ell$，则 $\mathbb E[Q_\ell^\top E_\ell^\top E_\ell Q_\ell]=\|E_\ell\|_F^2 I/n_\ell$。所以随机旋转后的 $H$ 期望为 $H_{\mathrm{iso}}$。比值 $a$ 对全部位移的共同缩放不敏感，仍受位移在各投影间分配的影响。另对 48 个 Q/V 投影各自的比值等权平均。训练直接使用相应首任务摘要。这项检查衡量训练约束作用的方向，独立的词表测量给出 $R$。

## 观察首条轨迹后的两项检查

Ouro TRACE 秩 8 的首个完整结果中，NumGLUE-cm 贡献了 7 项旧任务细化漂移总和的约 67%。据此补做两个描述性检查，保留原先的宏平均和主要对照。

1. 对每个方法对，分别去掉每一项旧任务，重算剩余任务的等权平均 $\Delta R$。列出全部剔除结果和极值。逐一剔除用来检查单个任务的影响，不能替代原任务流分数。
2. 用归档的自由生成结果，将每条可按对错计分的测试记录分为保持正确、由对变错、由错变对和保持错误。对最初正确的记录，在同一个方法和任务内，比较后来变错和仍然正确的记录的 $R$、$M$、末轮 KL。对随机取出的一对记录，报告变错组漂移更大的比例，并列计半分，即排序统计量 AUROC。两组都非空的任务才参与等权平均。TRACE 允许逐题判定的旧任务包括 C-STANCE、FOMC、ScienceQA、NumGLUE-cm 和 NumGLUE-ds。CRG 包含所有 9 项旧任务。漂移与末阶段正确性在同一个检查点计算，这项统计用于回顾性关联分析。

## 从归档复现

在仓库根目录运行。两套环境、底座缓存和原任务轨迹见[原生末轮监督实验](../trace-native-ce-seed11/README.md)与[Ouro CRG](../trace-crg-shared-fisher-seed11/README.md)。输入来自主表归档引用的 stage-*.pt、测试清单和冻结指令查询。默认数据目录为 `/data0/ziyi/looplora/refinement-drift-seed11`。准备步骤只用 CPU，在相应底座的 Python 环境中执行。

```bash
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false USE_HUB_KERNELS=NO
export LOOPLORA_INKLING_SNAPSHOT=/data0/ziyi/looplora/models/inkling-2-mini-base
CUDA_VISIBLE_DEVICES="" /root/miniconda3/envs/sea/bin/python -m experiments.refinement-drift-seed11.protocol ouro
CUDA_VISIBLE_DEVICES="" /data0/ziyi/looplora/envs/inkling-mini-vllm035/bin/python -m experiments.refinement-drift-seed11.protocol inkling

study=experiments/refinement-drift-seed11
"$study/launch.sh" 0 preflight ouro
"$study/launch.sh" 1 preflight inkling
"$study/launch.sh" 0 run ouro
"$study/launch.sh" 1 run inkling
```

每个进程只用一张空卡。可在其他空卡重复同一底座的 run 命令，各进程按文件锁领取未完成的轨迹。可用 `--bench trace` 或 `--bench crg` 限定基准。阶段按训练顺序读取，每一阶段先从冻结投影合并模型，一次生成当前阶段所需的各个历史任务读出。以任务学完时的词表头输入作为锚点，按位置分块应用两个阶段各自的输出头。检查点与主评测使用相同的静态投影合并函数。

- [输入核验](protocol.py)检查历史配置、测试文件、样本 ID、查询缓存与阶段检查点的摘要，逐行复核评测指令的 token。参考答案及路由查询只保存在本机。
- [前向](worker.py)使用 BF16 底座，沿用两底座各自的词表头和输出精度。Ouro 同时读取第 2、3、4 轮。Inkling 缓存第二次经过循环核后的状态和残差历史，单独执行原生末六层与最终归一化。相对位置算子的批维按 65,535 行上限分块。预检将多读出与逐深度原生前向逐元素比较，另测同一模型重复前向的漂移。
- [分布计算](measure.py)将原生 logits 转为 FP64 后归一化和归约，记录每个位置的独立分解残差。每对检查点生成一份逐题数组和一份带输入标识、完整性摘要和统计量的 JSON。重启时按输入和实现摘要核对已完成配对。
- [回归测试](../../tests/test_refinement_drift.py)覆盖 KL 方向、链式法则、共享权重拉回、各项 Hessian、因果索引、变化的词表残差、题内聚合、相对位置批维分块和已写结果的完整性。

### 各方法的首末检查点复算

在全量前向之外，对全部 38 条轨迹追加同一项抽检。选择首任务按长度降序的首批，逐个深度调用原生前向，用标签掩码取出预测答案的位置。对每种方法在首阶段和末阶段核对该批所有目标位置的隐状态。选批内第一、中间、最后一条记录，在 CPU 上用 FP64 概率表直接计算联合、边缘及条件 KL，与逐题归档比较。抽样规则仅依赖输入长度和原始记录顺序。此检查与全量测量共用冻结底座、适配器检查点和指令路由。它检查读出复用、因果索引及数值归约，未重复训练或生成。

[Ouro](logs/endpoint-check-ouro.json) 与 [Inkling](logs/endpoint-check-inkling.json) 共核验 76 个首末检查点。39,114 个位置与读出组合的隐状态均逐元素一致。CPU 复算覆盖 114 个逐题配对、447 个含 EOS 的预测位置，归档均值最大绝对误差为 $8.88\times10^{-15}$ nat。Ouro 第一次抽检收到终止信号后从首项重新执行，记录来自完整的第二次运行。

各底座的全量前向结束后，按下列命令分别运行[抽检程序](endpoint_check.py)。

```bash
experiments/refinement-drift-seed11/launch.sh 0 check ouro
experiments/refinement-drift-seed11/launch.sh 1 check inkling
```

### 汇总与作图

[首任务方向结果](report/directions.md)仅需已有训练检查点。其余汇总在所有轨迹测量完成后运行。分析程序核对每个单元的输入、锚点隐状态摘要和逐题数组，逐项重算原始行为分数。按 2,000 次任务内按题配对重采样计算末阶段差值区间，并另报按指令成组的区间。

```bash
module=experiments.refinement-drift-seed11
export PYTHONPATH="$PWD:$HOME/.cache/looplora/vendor:/data0/ziyi/looplora/crg-deps"
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
py=/root/miniconda3/envs/sea/bin/python
"$py" -m "$module.direction"
"$py" -m "$module.analysis"
"$py" -m "$module.sensitivity"
"$py" -m "$module.report"
PYTHONPATH="$PWD" /root/miniconda3/bin/python -m "$module.figures"
"$py" -m pytest -q tests/test_refinement_drift.py
```

默认将报告和图写入本目录的 `report/`，将核验记录和运行耗时写入 `logs/`。逐题数组、原始输入和未压缩日志保留在数据盘。若需核查单个已完成的底座和基准，可给 `analysis` 指定 `--only ouro-trace --output /data0/ziyi/looplora/refinement-drift-seed11/partial/report`，使用独立输出路径。

### SwanLab

[Ouro TRACE](https://swanlab.cn/@ziyiwang/loora/runs/looplora_1eb4bb082549c756dce6) · [Ouro CRG](https://swanlab.cn/@ziyiwang/loora/runs/looplora_466d26affb8e612bce0a) · [Inkling TRACE](https://swanlab.cn/@ziyiwang/loora/runs/looplora_ba348b91d8a447015afb) · [Inkling CRG](https://swanlab.cn/@ziyiwang/loora/runs/looplora_adb623905aab00010168)

[四条运行的逐点核验](swanlab-runs.json)共覆盖 364 条序列和 2,912 个标量点。

[记录程序](tracking.py)仅将汇总标量写入已有的私有项目 `loora`。每个底座和基准共用一条运行，步数为已经学完的任务数。图表中的漂移以 nat 计，按阶段对当前所有旧任务等权平均。Ouro 另记录同一首阶段的更新方向。以下核验命令逐点读取在线数值和步数。

在测量期间可按底座与基准单独执行 `tracking follow --group ouro-trace`。跟踪器在当前阶段的所有旧任务均完成后写入各自方法的指标。离线完成后也可以批量发送已核验的汇总，跳过已结束的记录。

```bash
sdk=/root/.cache/looplora/swanlab-venv/bin/python
"$sdk" -m experiments.refinement-drift-seed11.tracking send
"$sdk" -m experiments.refinement-drift-seed11.tracking verify
```
