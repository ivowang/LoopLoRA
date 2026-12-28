# 旧状态下的末轮纠错　Ouro × CRG

[四条轨迹的测量结果](report/README.md) · [八张图](report/figures/README.md) · [等轮数替换结果](report/switches.md) · [成本](report/compute.md) · [候选选择](selection.md) · [归档字段](records/README.md)

[研究索引](../../docs/README.md) · [假说与数学推导](../../docs/superpowers/specs/2026-12-28-loop-continuation-design.md) · [执行方案](../../docs/superpowers/plans/2026-12-28-loop-continuation.md) · [预先固定的预测规则](forecast.md) · [原始十条训练曲线](../loop_adam/report/README.md)

这组实验复用种子 101、256k 监督题次的四条顺序训练轨迹。逐一检查末轮纠错覆盖了多少实际失答、固定旧状态能否预警下一次失答、一次反传的统计能否跟踪真实风险。本目录没有新优化器的训练分数。

## 数据与计算边界

| 输入或处理 | 每条轨迹的范围 | 用途 |
|---|---|---|
| 自回归生成 | 前九个任务分别从刚学完至第十阶段，共 54 个组合 | 开发集复用原 vLLM 记录 13,824 题次。另做当期训练池 86,400 题次，仅用于诊断 |
| 交叉前向 | 45 对前后阶段，每对覆盖旧任务 1,600 道训练题和 256 道开发题 | 固定参考前缀，末轮直接使用前三轮产生的完整隐藏状态、因果掩码和位置编码 |
| 边界标定 | 前九项各 1,600 道训练题，一次前向，合格微批一次反传 | 仅选训练题，每题至多一个位置，不做语言模型参数更新 |
| 开发题与单步重建 | 单列的离线对照 | 开发题独立计算同一方法的近似误差。独立副本复算第 15,600 至 15,601 步，核对原日志 |
| 梯度复核 | 每个有纠错题的旧任务，首个包含此类位置的开发微批 | 向每次投影调用加系数为零的适配器，用框架直接对系数求导，逐题核验四轮、三个方向 |
| 预警模型 | 每条轨迹 36 个候选转移组合 | 严格较早的转移拟合，按规范化提示隔离，开发集不参与选择 |
| 等轮数替换 | 开发集可比首次和终点失答的并集 | 事后定位，真实切换 16 组 Q/V，核对 4 个原始组合 |
| [逐词相加](addition.md) | 与逐轮替换相同的开发集偏离位置 | 重读四个配置的完整词表，比较独立变化之和与实际输出 |
| [单步精度](precision.md) | 全部抽中开发题，各做三种精度的同一前后步 | 单独校验完整路径的方向导数和实际优势变化 |

训练池各任务有重复训练暴露。按提示分组只是将预测器的拟合与评价分开，语言模型本身已见过训练池。这两套题的分数分列。所有开发题包括第十项的提示均从预测器拟合池排除。一个任务的退出时点叫 $i$，后续阶段叫 $k$，当前仍通过真实判分才有资格研究下一阶段首次失答。

### 阶段之间如何交换模型

对照[原始代码](../loop_correction/deploy.py)按阶段求 FP32 因子乘积之和、加冻结权重，再一次性舍入为 BF16。十个阶段分别核对 48 个 Q/V 的 vLLM 哈希和原生第三、四轮读出。保留第四轮首个 block 的原始输入和全部 block 的调用上下文，在同一微批内替换 Q/V 重新执行该轮。每一对阶段在每个数据划分的首批都另外从头跑两种交叉前向，要求第三、四轮完整张量与复用前缀逐位相等。

四轮贪心读出中，原生教师强制从答案第一个位置起检查，包括 EOS。首次出现第四轮选错或最高分并列后停止接纳新位置。第三轮严格选错、第四轮严格选对且此前全对的位置是候选。各题用规范化提示的摘要及固定种子 101 抽一个位置。第三轮唯一首选固定为 $c$，新旧各组合测 $z_4[y]-z_4[c]$，同时与各自最强非目标比较。首选并列不作为唯一竞争词。判断当前 $c$ 是否仍为最强对手时包括全部并列者。

### 判分与首错位置

- 整题对错按原 CRG 任务判分器。第一次生成偏离按 vLLM 输出与参考答案的 token 序列逐词比较，含 EOS。多种字符串可通过判分，参考偏离本身没有失答含义。
- 首次失答要求刚学完及之前所有后续阶段均对。终点失答只比较刚学完与第十阶段。两者分开计数。
- 比较首错落在原纠错位置和原本两轮都对的位置时，在同一轨迹、划分、任务和答案长度内，严格匹配位置和 EOS 类型。以 0.5、1、2、4、8、16、32、64 分箱匹配原始末轮正确优势，落在边界时归入右侧。只计退出时真实生成能到达且整题判对的位置。每层两侧等权到较小的样本数，分母为这些重叠质量之和。
- 干预读取只用原生模型。每张真实判分表仅来自 vLLM。解码与教师强制可能在数值上分歧。只需核对到两者中最早的首个偏离，排除这段前缀内原生并列和 vLLM 截断未发词的情况。截断另报，在匹配和覆盖中同时给出参考偏离与实际发词两种计数。
- 每道失答题分别核对所有合格位置与抽中位置。先看首次偏离是否落在这些位置，再数实际发出的词是否为第三轮错误词。对第四轮次选另限该次选唯一，分出两个对手不同的子集。严格翻转还要求退出时自由生成到达该位置且确实发出了参考词。

### 近似检验的分母

1. 退出时每题抽至多一个位置，有位置的题全部保留，不要求退出时自然生成能答对。用原 logit 差的变化比较方向和 RMSE。方向一致率只在两侧都非零时定义，原值不变、预测不变各自列数。相对 RMSE 的分母是直接预测优势不变时的 RMSE，低于 1 表示一阶预测误差更小。真实优势小于或等于零都计为未严格胜过原对手。
2. 令完整四轮、只换末轮的优势相对退出值分别消耗 $r_F,r_S$。逐题取较大者后，按最危险 10% 的质量求平均。风险表先用真实混合前向，再用不压缩的一阶预测、精确矩上界、32 桶、每个投影每行秩 8 逐级核对。一次统计超过 1 才会触发正部平方惩罚，距 1 不超过 $10^{-12}$ 计为打平。单题越界、整组尾均值触发和整题判错分别计数。
3. 每个旧任务分别比较下一阶段与最终阶段。累积历史在任务 $i$ 刚结束时封存，给任务 1 至 $i$ 中有入选题的任务等权，各自内部题等权，评估 $k>i$。同一终点的多个历史长度有重叠。独立方向是全程共用的一个固定随机秩 8 位移，以随机候选的读数减去零矩阵读数来消除截距。它只核验斜率，不能说明摘要能给依赖它自身的优化器提议准确打分。
4. 单步完整路径在旧锚点、步前锚点两处预测同一个真实变化。只换末轮时，前者固定任务退出状态，后者固定第 15,600 步的状态，实际变化量也不同。步前锚点还用新旧 BF16 合并权重之差做一次对照。所有间隔只对同一参考词和同一原对手计算。

## 从已有权重复现

沿用[十组实验的环境与锁定数据](../loop_adam/README.md)，保留源目录、四组阶段权重和原始 vLLM 开发集输出。`LOOP_ADAM_ROOT` 指向原实验，`CONTINUATION_ROOT` 指向新的输出目录，默认位于数据盘。`generate` 只新增训练池输出，重启时核验已完成的格。`probe` 验证未来模型之前不需要任何历史优化器状态。

```bash
cd /root/LoopLoRA
arm=lora-adam
bash experiments/loop_continuation/run.sh cpu generate "$arm" --check-only
bash experiments/loop_continuation/run.sh 0 generate "$arm"
bash experiments/loop_continuation/run.sh 0 probe "$arm"
bash experiments/loop_continuation/run.sh 0 local "$arm"
bash experiments/loop_continuation/run.sh 0 calibrate "$arm"
bash experiments/loop_continuation/run.sh 0 audit "$arm"
bash experiments/loop_continuation/run.sh cpu evidence probe "$arm"
bash experiments/loop_continuation/run.sh cpu evidence calibration "$arm"
bash experiments/loop_continuation/run.sh 0 exchange "$arm"
bash experiments/loop_continuation/run.sh cpu exchange "$arm" --pack
bash experiments/loop_continuation/run.sh 0 precision "$arm"
bash experiments/loop_continuation/run.sh cpu numerics --pack "$arm"
bash experiments/loop_continuation/run.sh 0 addition "$arm"
```

`probe` 完成并打包后，`exchange` 可与同一轨迹的标定在不同卡并行。`precision` 要先核验并打包 `calibration`。其他三组使用 `lora-penalty`、`inflora-adam` 和 `inflora-penalty`。同一组也可按上述顺序串行复算。不同组可分配本机第 0 至 3 张卡，每组一张。`local` 的重启摘要对应本机已归档的训练状态。其他机器首次重新训练导致的数值差异需独立记录。不要用不同的重启文件冒充原始单步。


四条原生前向记录全部存在时，用 `bash experiments/loop_continuation/run.sh cpu third --extract` 提取第三轮的后验读出，未更改预警用的退出选位。然后为各组执行 `bash experiments/loop_continuation/run.sh cpu additive_report --pack "$arm"`。这一步依赖同组已打包的 `exchange` 和本机 `addition` 读数。

## 仅从 Git 复算

数值包将退出位置、参考偏离和原始优势分列。打包时重新读取 vLLM 生成逐题判分，把训练池各格按题序的对错掩码做 SHA-256，开发集逐题比对原实验。各题组号也与原始输入逐一比对。归档省去提示文本、答案、词表编号和模型权重。在仓库根目录，使用 Python 3.11.15 和[已核验的数值环境](requirements-report.txt)。只需核验时，直接运行 `python -m experiments.loop_continuation.verify`，会在临时目录从归档重建全部统计表并逐字节比对，无需 GPU、模型、原始文本、额外前反向或登录。希望逐项重建时执行下列命令。

```bash
python -m experiments.loop_continuation.measure
python -m experiments.loop_continuation.estimate
python -m experiments.loop_continuation.report
python -m experiments.loop_continuation.factorial
python -m experiments.loop_continuation.numerics
python -m experiments.loop_continuation.selection
python -m experiments.loop_continuation.third
python -m experiments.loop_continuation.additive_report
python -m experiments.loop_continuation.verify
```

制图单独使用装有 Matplotlib 3.10.8 和 Droid Sans Fallback 中文字体的解释器。执行 `LOOPLORA_FIGURE_PY=/path/to/python bash experiments/loop_continuation/run.sh cpu figures` 即可重绘 [PNG 与 PDF](report/figures/README.md)。[核验清单](report/verified.json)覆盖数值包、可重建统计和逐任务表，不以静态图片文件的字节作为验收条件。

`verify` 直接逐题核算覆盖和预警标签，用 scikit-learn 核对平均精确率和对数损失，随后在临时目录重建各表，按字节比对。首次从四组原始结果发布时用 `verify --seal` 写入核验清单。SwanLab 只同步核验后的汇总量。第 $i$ 项的标定成本记在 $1600i$ 步，使用 $i+1$ 端点位移的历史风险记在 $1600(i+1)$ 步，终点失答与整组留出指标记在第 16,000 步。开发集预警始终按已知信息逐阶段预测。SwanLab 横坐标反映原训练阶段，全部为离线复算。[五条回执](../../docs/guides/swanlab.md#旧状态续算与失答)覆盖四条轨迹及补充相加对照。

| 代码 | 内容 |
|---|---|
| [generate](generate.py) · [probe](probe.py) · [routing](routing.py) | 逐题判分、事实复核和交叉续算 |
| [positions](positions.py) · [analysis](analysis.py) · [forecast](forecast.py) | 选位、首个偏离、分层匹配和按题留出预警 |
| [calibrate](calibrate.py) · [gradients](gradients.py) · [audit](audit.py) · [local](local.py) | 一次反向、真实投影伴随量、独立系数导数、相邻一步 |
| [exchange](exchange.py) · [factorial](factorial.py) | 16 种新旧 Q/V 组合、单轮替换与最少替换轮数 |
| [precision](precision.py) · [numerics](numerics.py) · [精度设置](precision.md) | 单步舍入及计算精度的开发集对照 |
| [within](within.py) · [tail](tail.py) · [report](report.py) | 同一任务配对、尾部贡献、逐项表与耗时 |
| [risk](risk.py) · [sketch](sketch.py) · [lowrank](lowrank.py) | 逐题风险、带截距的历史矩与低秩压缩 |
| [addition](addition.py) · [additive_report](additive_report.py) | [逐词相加对照](addition.md)，全词表取首选，按固定实际错词另列胜负 |
| [third](third.py) | 在失答时重新核对原始第三轮首选与当前第四轮错词，读取已封存的偏离处信息 |
| [selection](selection.py) | 仅用训练池，比较选中的实际端点与完整候选集合，以及相邻一步的分数变化 |
| [evidence](evidence.py) · [measure](measure.py) · [estimate](estimate.py) · [verify](verify.py) · [tracking](tracking.py) | 交叉核对、收集数值、复算全表与私有标量核验 |


### 探索性补充分析

检查第一条完成的预警轨迹后，在 [report.py](report.py) 增加以下分解，四条轨迹使用同一规则。主分析仍用全部合格转移和原先固定的六套预测。补充统计不调整预测、样本选择或主比较。

- 用同一折截至当时可见的全部训练行失答率作常数预测，列出其平均对数损失。分别把失答行和其余行的损失改善求和，除以所有留出行数。两者相加为原始改善。
- 每次从评分时去掉一个转移起点 $k$，计算其余起点的平均改善。对每个有预测的 $k$ 都做一次，不重拟合，不删除它在后续阶段已成为历史的观测。按原来的稀疏规则屏蔽缺少正反例的数值。这个检验描述已观察阶段的贡献，不模拟删去一个训练任务后的结果。
- 在保留原始预测的条件下，把 $k=i+1$ 与 $k>i+1$ 分开汇总。前一组是该旧任务首次满足预警时序的机会，拟合池里还不可能有该任务的先前转移。后者的题存活时间更久。两组的题目和任务构成可能不同。


### 首个偏离上能否恢复参考词

这项补充统计在观察两组 InfLoRA 的失答后加入，只读取原先已经完成的交叉前向。对首个失答和终点失答分别定位 vLLM 首次偏离参考的位置，不用失答位置修改退出抽样或预警特征。

1. `lost` 是真实失答。`at` 要求在答案长度内有偏离，并符合分层。`all` 不限定原第三轮状态，含原第三轮并列。`repair` 为原纠错位置，`pick` 为预先抽中位置，`stable` 为两轮原本都对的位置。`pick` 是 `repair` 的子集，`repair` 与 `stable` 不能穷尽 `all`。
2. `natural` 要求退出时 vLLM 在该位置确实输出参考词，新模型在该处实际输出了另一词。`observable` 再要求原生退出模型直到该位置全部严格选对。`unambiguous` 排除新原生模型在共有前缀内并列。`comparable` 还要求新原生模型的首次偏离位置和词与 vLLM 一致。
3. 对可比较的失答，保持输入的参考文本不变。将前三轮换回退出模型后，若 `deviation_on_gap > 0`，参考词重新排第一。将末轮换回退出模型后，对应 `deviation_no_gap > 0`。分别报告仅前者有效、仅后者有效、两种单独替换均有效（`each_alone`）和两种均无效。旧旧组合在该位置及以前均严格选中参考词。并列计为未严格恢复，另列并列数。
4. 这里恢复的是同一参考前缀上的一个词。交叉模型从头生成可能走另一条路径，后面的答案也可能继续错。无法由这些数字换算整题正确率的变化。


### 同一旧任务的配对排序

发现四条开发轨迹的基础模型都比按阶段重新估计历史失答比例的预测损失更高后，增加一项探索性检验。先固定本节，再计算排序结果。要区分两种可能。后一个训练任务可能使大批旧题同时失答，模型很难预测整体比例。也可能是新增特征无法区分同一任务中哪些题会先丢失。本检验保持原预测不变，单独测第二件事。

只用已留出的 `base` 和 `on` 概率。配对限于同一轨迹、划分、旧任务 $i$、转移起点 $k$ 和留出折。每条首次失答行与所有仍答对且提示不同的行分别配对。有可比对象的失答等权，同一失答的对照等权。另列无法配对的失答数和有对照的任务数。比较两项指标。

1. 失答题的概率高于对照记 1，相同记 0.5，报告平均值及加入续算后的增量。
2. 令 $a,b$ 为两题的失答预测概率。已知恰有一道失答时，按独立伯努利模型给实际失答题的条件概率为 $a(1-b)/(a(1-b)+(1-a)b)$。用其负对数作配对损失，报告基础值减扩展值。对应的 logit 差消掉了组内相同的截距。相同分数时配对损失为 $\log 2$。

指标只是计分规则，不假定题目实际独立。沿用 5 个正反例提示的最小计数和按提示整簇配对重抽样，种子 101、2,000 次。每次按抽取次数重新计算两侧权重，无对照的失答不参与该次计算。没有任何可比对的抽样跳过并报告有效次数。原先的前瞻判据保持不变，本检验不能补回尚无预警时点就已经失答的题。

看到反向干预 `no` 在两条 InfLoRA 轨迹的汇总对数损失有改善后，对四条轨迹的 `no` 概率重复同一套配对、逐阶段省略与分项计分。结果单独以 `prefix-` 为文件名前缀。所有候选转移、拟合和主比较保持不变。


### 累计历史何时触发保护

两组 InfLoRA 的累计历史在 45 个后续阶段配对上均超过原阈值，因此补充以下描述性分解。只用原始混合前向，不改变候选位置、权重、尾部质量或阈值。

- 对每个 $(i,k)$，从有选位的旧任务 $j\le i$ 等权抽一项，再从其入选题中等权抽一道。按原对手计算优势的相对消耗。分别看完整四轮 $F$、只换末轮 $S$、同题取较大者 $J=\max(F,S)$ 的最危险 10% 平均消耗。比较 $F,S,J$ 各自触发的次数，单列 $F,S$ 都不触发而 $J$ 触发的情况。$J$ 使用两条路径各自在不同题上产生的高消耗，不能把两条路径的尾均值取最大来代替。
- 对 $F$ 和 $J$，将尾部的概率质量按原任务分摊。切点并列时按原权重同比例取用，含 EOS。另报每项对尾部均值的有符号贡献、该项独自的尾均值。若至少有两项，逐一去掉一项、剩余项归一化，报告重新计算的尾均值和触发数。每个单独删项仅改变统计，不能预测删掉某项训练会怎样。
- 前九项的累计历史彼此重叠。训练池是拟议保护对象，开发集独立复算。正部平方阈值的二元触发只说明该项在该观察端点是否非零，不能由相同的触发次数推断正则梯度、大小或实际训练效果相同。
