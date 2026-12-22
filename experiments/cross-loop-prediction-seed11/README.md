# 同一 token 的跨轮预测能否分开新旧任务

[方案](../../docs/studies/cross-loop-prediction/README.md) · [统计与对照协议](../../docs/studies/cross-loop-prediction/protocol.md) · [固定开发面板](../loop-interventions-seed11/README.md)

本目录只执行冻结检查点的机制验证。两个底座均使用原有逐任务无 Fisher 的分支检查点，种子 11，TRACE 顺序 1 和 CRG 发布顺序，共 32 个相邻切换。没有优化器步、测试集搜索或新训练轨迹。开发集在前一项诊断中用过。

**主干预结果**　[四组总览](report/overview.md) · [18 页图册](report/figures/mechanism.pdf) · [真实配对和当前轮替代](report/figures/13-cache.png) · [TRACE 答案格式](report/figures/14-formatting.png) · [分母核验](report/audit.json)

**补充结果**　[Inkling 小幅度响应与专家选择](report/resolution/overview.md) · [残差与得分的逐次对照](report/resolution/24-joint.png) · [6 页图册](report/resolution/supplement.pdf) · [逐任务 KL 和丢分](report/resolution/22-tasks.png) · [实际幅度下的专家选择](report/resolution/23-matched.png) · [SwanLab 读回](swanlab-resolution.json)

**逐切换报告**　[Ouro TRACE](report/ouro-trace.md) · [Ouro CRG](report/ouro-crg.md) · [Inkling TRACE](report/inkling-trace.md) · [Inkling CRG](report/inkling-crg.md)

**固定激活和方向测量**　[逐切换残差](report/figures/02-residuals.png) · [分层](report/figures/03-layers.png) · [提示与答案](report/figures/12-selectivity.png) · [历史压缩与输入方向](report/figures/09-comparison.png) · [梯度分解](report/gradient.md) · [题目重采样区间](report/energy_summary.csv)

## 在普通检出目录复算

只需本目录内的匿名数据即可重算分差和重绘图表。以下命令从仓库根目录执行，使用 Python 3.11、NumPy 2.4.6、pandas 3.0.1 和 Matplotlib 3.10.8 验证。重绘需要中文 TrueType 字体，可用 `LOOPLORA_CJK_FONT` 指定路径。以下步骤无须权重、样本文本、数据盘、GPU 或联网。三折选幅重放只使用 Python 标准库。

```bash
set -e
export OPENBLAS_NUM_THREADS=1
study=experiments.cross-loop-prediction-seed11
python -m "$study.selection"
python -m "$study.selection" --supplement
python -m "$study.portable"
python -m "$study.gradient"
python -m "$study.audit"
python -m "$study.response"
python -m "$study.reading"
python -m "$study.matched_report"
python -m "$study.supplement"
python -m "$study.figures"
python -m "$study.resolution_figures"
```

原始网格与补充网格的结果共存于 [response.csv](report/response.csv) 和 [response_contrasts.csv](report/response_contrasts.csv)。`regime=primary` 是原网格，`regime=expanded` 只替换触发补充检查的折。`condition=original` 要求比较双方四折均有首个上穿区间，`condition=positive` 另要求选定的幅度全为正。每个分差都按真实配对减对照计算，任务内配对重采样的区间固定了切换集合和所选幅度。

匿名包支持从逐题数值重算统计量。重新分词、从输出文本判分和运行冻结检查点需要原机器上的权重、标定样本、开发面板和生成记录。对应命令见下文。

## 每一步读什么、写什么

| 文件 | 操作 | 隔离与核验 |
|---|---|---|
| [history.py](history.py) | 在各自任务终点按物理投影收集相邻轮矩和四次分层乱序 | 只读当期标定样本。另存完整矩，用于估算截断损失 |
| [mechanism.py](mechanism.py) | 计算前 12 个方向、各向同性尾部和有阻尼的 8 维回归 | 每个 Q/V 分别求解，Ouro 只复用相同输入的矩 |
| [probes.py](probes.py) | 只对当前任务训练题求末轮监督在新分支零输出处的梯度 | 同一反传分开收集首轮、当前轮与上一轮项，线性组合得到各条件的 B 梯度 |
| [evaluate.py](evaluate.py) | 计算冻结锚点的局部能量和重新执行循环后的全词表 KL、答案 NLL | 旧题三折选幅，旧题留出折与同号新题只用于评价 |
| [cache.py](cache.py) · [decode.py](decode.py) | 调用原生 vLLM，在同一前向的相同 token 行上缓存上一轮低秩状态 | 每次完整循环结束清空，禁用跨请求前缀复用 |
| [continuations.py](continuations.py) · [preflight.py](preflight.py) | 比较实际预填充投影、固定续写、请求重排、分块、缓存解码与重载 | 原始尾部压力检查单列，保存每种条件的偏差 |
| [generate.py](generate.py) | 用实际选定的幅度逐折贪心解码，另算未扰动锚点 | 复算每一折的标定区间及选择，核对样本 ID、生成停止原因、得分与文件摘要 |

## 干预设置

| 代码 | 首轮写入 | 后续送入 B 的向量 |
|---|---|---|
| `zero` | 无 | 无，原检查点 |
| `all` | 有 | 当前状态 |
| `state` | 无 | 当前状态，首要对照 |
| `diff` | 无 | 当前状态减上一轮状态 |
| `shuffle` | 无 | 历史配对打乱后拟合的预测残差 |
| `paired` | 无 | 历史真实配对拟合的预测残差 |
| `current` | 无 | 只看当前轮的线性替代 $(I-RL)z_d$ |

对所有非零主条件，$\alpha=1$ 的标尺匹配历史归档新分支的 $\sum_\ell\|B_\ell A_\ell\|_F^2$。这里的 $A$ 为原始输入因子，$R,L$ 不进入该标尺。当前轮线性替代的 $L$ 来自未压缩反向回归。标尺本身不控制旧任务代价，匹配另用旧题末轮 KL。

对照 `current` 使用完整历史矩计算反向回归 $L$，再把 $(I-RL)A$ 预先合成一个秩 8 输入因子，跨轮项系数置零。令 $\hat z_{d-1}=Lz_d$，则

$$
z_d-Rz_{d-1}=(I-RL)z_d-R(z_{d-1}-\hat z_{d-1}).
$$

第一项可由当前轮直接计算。第二项才需要同一 token 的上一轮状态。该对照给予当前轮替代额外的历史统计信息，检验真实状态是否优于一种线性替代。两边各自计算负梯度和标定幅度，差值还包含方向和步幅的变化。这里的测量不能视为等历史存储成本下的独立训练。

未压缩的正向回归、另三次打乱以及用归档训练因子替换初始化方向的七组干预，只做局部能量和 $\alpha=1$ 教师强制敏感性分析。归档因子来自原先全轮写入的训练，不能当作对应规则的训练结果。

## 数据与运行顺序

在仓库根执行。依赖[已有干预实验](../loop-interventions-seed11/README.md)的两个固定面板、样本清单、无 Fisher 检查点及其运行环境。每条命令独占指定物理卡，检查卡号、闲置状态和锁。大文件保存在数据盘的同名目录。例中按单卡依序运行，可按不同底座或不同切换分配到空闲卡。每个切换要先完成所有更早的标定。

```bash
study=experiments/cross-loop-prediction-seed11
for model in ouro inkling
do
    for job in history probes evaluate
    do
        "$study/launch.sh" 0 "$model" "$job" crg-1 trace-3 --smoke
    done
    "$study/launch.sh" 0 "$model" continuations crg-1 trace-3
    "$study/launch.sh" 0 "$model" preflight crg-1 trace-3
    "$study/launch.sh" 0 "$model" history
    "$study/launch.sh" 0 "$model" probes
    "$study/launch.sh" 0 "$model" evaluate
    "$study/launch.sh" 0 "$model" sensitivity
done
```

[sensitivity.py](sensitivity.py) 在同一引擎内先调用完整的主生成，再做新题分批复测。单独运行 `generate` 只生成主结果。两个模型都完成后，用下文清单程序核验数据，在根目录执行 `OPENBLAS_NUM_THREADS=1 python -m experiments.cross-loop-prediction-seed11.summary`，重评分、汇总并做配对重采样。

旧题与新题的循环前向分批计算。输出头按 128 个答案位置投影，旧题单独复测和整折评分时末块长度可能不同。幅度选择只使用旧题的三折代价。若选中已有格点，汇总时逐题核对该格点与留出折复测结果。

小规模预检和完整测量分目录，前者的分数不计入报告。正式运行通过配置、检查点、输入清单、源码和输出文件摘要校验，不能用旧版部分产物覆盖其他阶段。

## 数值核验记录

第一次压力检查比较序列最后 8 个 token。短答案样本会包含前面的提示 token，长序列还可能在答案中截断。CRG 的无探针状态在 Ouro 上最大对数概率差 0.531，在 Inkling 上为 1.337，超过原有 0.5 和 0.8 的上限。相同输入单条和混批运行也可能产生差异。保留这项失败记录。

补充检查保留每一个原前缀，固定未扰动 Torch 模型的四个贪心续写 token，重新比较各条件。单独核对完整前向与缓存解码、实际预填充的全部行及每次投影、切换权重后的复现性。这些检查分别记录，不能用一类检查的通过抵消另一类的偏差。

下表是对数概率最大绝对差，比较数值来自[各组原始核验记录](report/preflight/)。先做了尾部压力检查，发现超限后才增加固定续写和同形混批检查。两种比较的 token 集合不同。固定续写对每个原前缀用旧检查点生成 4 个 token，含其他条件在相同续写上的概率。缓存差单独统计预填充以后的 5 步。单条与混批两列比较相同 vLLM 权重下的两种输入布局。

| 组别 | 原末 8 token | 固定续写 | 缓存与完整前向 | 单条与混批，零干预 | 单条与混批，真配对 |
|---|---:|---:|---:|---:|---:|
| [Ouro TRACE](report/preflight/ouro-trace.json) | 0.3193 | 0.1350 | 0.0637 | 0.0663 | 0.0368 |
| [Ouro CRG](report/preflight/ouro-crg.json) | 0.5533 | 0.1892 | 0.1148 | 0.0903 | 0.1807 |
| [Inkling TRACE](report/preflight/inkling-trace.json) | 1.7711 | 0.3751 | 0.1890 | 0.1547 | 0.2003 |
| [Inkling CRG](report/preflight/inkling-crg.json) | 2.3385 | 0.6344 | 0.2312 | 1.6736 | 2.2285 |

- 四组固定续写与缓存差满足方案的上限。所有预检都逐元素复核旧检查点投影权重和非零干预在真实混批输入上的输出。翻转其余请求的 token 顺序并保持每个请求长度不变，所检查请求的续写分数差为 0。相同布局下分别激活零干预、真实配对和全轮写入，再依次重载，各组缓存生成 token 一致，缓存步的分数最大差为 0。
- Inkling CRG 在单条与混批间的变化仍超过 0.35，零干预和真配对均出现。该差异作为批次敏感性保留。原生引擎使用其既有设置，各组和未扰动锚点使用相同的逐任务、逐折请求划分。数值检查不能证明任意批量间的一致性。补充实验把各折新题再分为两半解码，检查方法差值对请求分组的敏感性，不改主测量。
- 历史、方向和匹配分别有数据摘要与校验流程。使用两个模型各自的 Python 环境运行 `python -m experiments.cross-loop-prediction-seed11.inventory ouro` 或末参数改为 `inkling`。程序只用 CPU，按实际分词重建样本 ID 顺序、监督 token 和置换，读取原始二阶矩及探针文件的散列并校验各条件的分支尺度。[Ouro 清单](report/inventory-ouro.csv) · [Inkling 清单](report/inventory-inkling.csv) · [SwanLab 标定记录](swanlab-calibration.json)。


## 中断与重复性

- 部分长进程收到终止信号。每次恢复曲线都重新加载旧模型、复核输入顺序、冻结隐藏状态指纹与已落盘数据。每个条件只使用一份完整记录。
- Ouro CRG 第 1 次切换的三组早期生成和 Inkling TRACE 第 6 次切换的两组早期生成单独保留，正式报告对各自切换在同一 vLLM 进程中重做全部七组。两次共 2,386 条同题同布局生成的文本、停止原因和分数逐项一致。[核对记录](report/initial-repeat.csv)
- Inkling CRG 第 1 次切换的七组主生成在同一进程中完成，新题拆批复测的七组在后续进程完成。该切换的拆批差异同时包含进程重载。其余切换的两套布局在各自同一引擎内完成。
- 观察到 TRACE 原分与去空白复评分有差异后，追加了按题分解。逐任务统计未干预与干预后仅首尾空白不同的答案数量，按去掉首尾空白后文本是否相同拆分原得分变化。主评分始终使用原始文本。

## 零端点与近零干预

部分 Inkling 折在原始区间内没有比零幅度更接近目标的实测候选。原规则的四折完整统计保留这些折。[补充方案](resolution.md)逐折区分零幅度、正幅度和未达，另行检查细化网格与专家选择的影响。

## 梯度方向的补充检查

[推导、图与 32 次切换的结果](report/gradient.md)使用已保存的探针。先还原同一批新任务训练题的梯度，再求每个物理投影上的最小二乘残差。它检验当前轮低秩特征的共享线性变换能否复现跨轮梯度。该分析在主实验开始后增加，不参与标定与选择。仓库中的压缩表只保存投影级平方和、内积及尺度。可以只用 NumPy 和 pandas 从表中重建汇总值。


```bash
export OPENBLAS_NUM_THREADS=1
python experiments/cross-loop-prediction-seed11/gradient.py
```

## 生成主报告

在仓库根执行，先按上文核验两个底座的清单。标定和生成所在的机器使用带有本项目 PyTorch 依赖的环境。以下过程不加载 GPU 模型。

```bash
export OPENBLAS_NUM_THREADS=1
study=experiments/cross-loop-prediction-seed11
python "$study/gradient.py" --extract
python -m experiments.cross-loop-prediction-seed11.summary
python "$study/portable.py" --pack
python "$study/selection.py" --pack
python "$study/audit.py"
python -m experiments.cross-loop-prediction-seed11.response --primary-only
python -m experiments.cross-loop-prediction-seed11.resolution_report --initial-only
python "$study/reading.py"
python "$study/figures.py"
```

- [summary.py](summary.py) 核对标定区间、逐题重评所有主生成和拆批生成，按任务等权汇总并调用 [estimates.py](estimates.py) 计算配对区间。主分析和两个附加目标各自计算可达交集。
- [portable.py](portable.py) 只在原始机器上需要 `--pack`。打包后在普通检出目录运行无参数版本，仅凭 NumPy 和仓库内匿名题次数据，独立复算实测旧 KL、生成得分变化、主要配对区间和逐项剔除范围。文件不含样本文本、模型输出文本、原始 ID 或权重。
- [selection.py](selection.py) 归档三折标定代价、区间内的试点及顺序。在普通检出目录无参数运行即可用 Python 标准库复核所有选择。另列区间外更接近目标的点，原始选择不变。
- [audit.py](audit.py) 核对分母、折数、每个任务和条件的实际生成数量、旧题丢分与增分、分层能量和曲线，同时生成逐切换的代价差绝对值汇总。[reading.py](reading.py) 和 [figures.py](figures.py) 生成 Markdown 表、PNG 与 PDF。绘图使用 Matplotlib，可用 `LOOPLORA_CJK_FONT` 指定中文字体的本机路径。
- [response.py](response.py) 用 NumPy 和 pandas 重建四折均选正幅度的切换交集及其配对区间，并逐项核对原口径。只计算主报告时使用 `--primary-only`，补充实验完成后按[近零检查](resolution.md)无参数运行。两种口径都按已选幅度和切换集合计算区间。
- [resolution_report.py](resolution_report.py) 带 `--initial-only` 时，只检查保留的初次运行记录与整组重新运行的差异，逐题核对题目顺序、文本、停止原因和得分。如没有独立的初次运行记录则跳过。
- [tracking.py](tracking.py) 仅上传数值到 SwanLab 的 `loora` 项目。使用已登录的 SDK 环境，先运行 `python -m experiments.cross-loop-prediction-seed11.tracking send results`，再把 `send` 改为 `verify` 读回核验。历史标定阶段的末参数是 `calibration`。[主干预读回记录](swanlab-results.json)包括四个运行的 2,966 个观测值。
