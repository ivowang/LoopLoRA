# 旧状态续算与失答　图集

[结果与口径](../README.md) · [开发集逐项表](../tasks-dev.md) · [训练池逐项表](../tasks-train.md) · [制图代码](../../figures.py)

所有图均为 Ouro-1.4B 原生四轮、CRG 256k、种子 101。图中的失答由原任务判分器确定。混合配置只测固定参考文本上的词级变化。

## 1 失答与原纠错位置

![终点失答按首个偏离位置及错误词分组](loss-location.png)

[PDF](loss-location.pdf) · [分子和分母](../summary/coverage.csv) · [逐项计数](../observed/coverage.csv)

原生第四轮纠正第三轮首选后，自回归模型在后续任务中有时会在原处再次输出同一个错词。纵向比较时注意各行的失答总量。有没有原纠错位置、在该位置首次偏离、重现原错词是逐级收紧的条件。

## 2 下一阶段的首次失答

![预先固定的扩展模型在训练池和开发集上的计分变化及区间](forecast.png)

[PDF](forecast.pdf) · [计分及成组区间](../forecast/metrics.csv) · [原始假说与划分](../../forecast.md)

横坐标是扩展模型相对基础模型的变化，两个面板均向右为改善。区间只覆盖同一轨迹内按题重抽样的不确定性。训练池和开发集的拟合与留出规则不同。

## 3 优势变化的一阶预测

![相对优势不变基准的均方根误差](margin-error.png)

[PDF](margin-error.pdf) · [逐任务和分阶段](../approximation/changes.csv) · [实际合并步的对照](../approximation/local.csv)

在抽中位置上比较固定词对的 logit 差。左图改变全部四次调用，右图固定前三轮的退出状态，只改变第四轮。虚线右侧表示预测原优势不变会得到更低误差。

## 4 从逐题风险到固定容量统计

![实测尾部风险、一阶近似、矩上界和固定容量摘要的相邻比较](risk.png)

[PDF](risk.pdf) · [逐阶段风险](../approximation/risk.csv) · [触发和误差](../approximation/triggers.csv) · [跨任务累积](../summary/history-tail.csv)

每个点对应一个旧任务和一个后续阶段。虚线相交于触发边界 1。中间图上界针对一阶风险。右图同时包含分桶和低秩压缩，可从数据表中单独读取分桶结果。

## 5 首个偏离位置的交叉替换

![换回前三轮或末轮后的参考词恢复情况](restoration.png)

[PDF](restoration.pdf) · [两种失答、四种位置分层](../summary/restorations.csv) · [逐任务](../observed/restorations.csv)

每一处偏离只属于一种颜色。左边纳入所有可比位置，右边另外限制为退出时第三轮错、第四轮对的位置。前三轮与末轮的替换次数分别为三和一。

## 6 固定一次替换，逐轮比较

![每次单独换回一个调用的恢复率与最少替换轮数](equal-calls.png)

[PDF](equal-calls.pdf) · [16 种组合及区间](../summary/calls.csv) · [相同位置的配对](../summary/same-error.csv) · [计数与解释](../switches.md)

左图允许同一位置被不同的单轮替换分别恢复。右图穷举 16 种组合后，每个位置只计入最少需要的轮数。分母由原失答中的可比位置决定，InfLoRA 的分母较小。

## 7 同一训练步在三种精度条件下的实测与预测

![相同计算批次内的实际优势变化和步前方向导数](precision.png)

[PDF](precision.pdf) · [各任务的数值](../approximation/precision.csv) · [精度控制](../gradients.md#保持权重相同改变单步计算精度)

每列使用同一组开发题。第一、二行共用相同的两份已舍入权重。第三行还改变 Q/V 合并精度。各图内部横纵轴等比例，跨图量程不同。R 为相对 RMSE，预测优势不变时为 1。

## 8 逐词相加两份变化

![相加后参考词、实际错词、其他词与首选并列的比例和数量](additive.png)

[PDF](additive.pdf) · [分任务计数](../summary/addition.csv) · [计算规则](../../addition.md) · [失答时的第三轮与两种替换](../switches.md)

从第一组到第三组逐步限制为两种单独替换均能恢复、退出时第三和第四轮均对且终点第三轮已读错。各组先逐词合并分数，再从整个词表取第一名。参考词仍为第一表示在此加法参照下两份单独变化不足以翻转首选。
