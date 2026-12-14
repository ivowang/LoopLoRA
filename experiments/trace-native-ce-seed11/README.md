# TRACE 与 CRG 的原生末轮任务监督

TRACE 和 CRG 都在原生第 $D$ 轮计算任务监督 $\mathrm{CE}_D$。Ouro 取 $D=4$，Inkling 2 Mini Base 取 $D=3$。LoRA 更新、各基线的持续学习项和 Ours 的多读出 Fisher 保持原配方。Ouro 的 Fisher 等权读出为第 2、3、4 轮，Inkling 等权读出为第 2、3 轮。 [论文设置](../../paper.md#41-实验设置) · [方法推导](../../docs/studies/shared-fisher-lora/method.md)

| 底座和任务流 | 配置 | 保存及评测范围 |
| --- | --- | --- |
| Ouro TRACE | 两档 Ours、六条基线、三项秩 8 消融 | 11 张 8×8 阶段矩阵 |
| Inkling TRACE | 两档 Ours 和六条基线 | 8 张 8×8 阶段矩阵 |
| Inkling CRG | 两档 Ours 和六条基线 | 8 张 10×10 阶段矩阵 |

所有 TRACE 轨迹都从冻结底座重新训练。使用官方顺序 1、种子 11、每任务至多 1,000 条训练样本、5 个 epoch、有效批量 16，每阶段评测全部 7,794 条测试。Inkling CRG 沿用已锁定的末轮配方。Ouro CRG 已核验的主结果和秩 8 消融也采用此监督。 [Ouro CRG 主表](../trace-crg-shared-fisher-seed11/report/main-summary.md#crg-algorithmic) · [Ouro CRG 消融](../trace-crg-shared-fisher-seed11/report/ablation-summary.md#crg-algorithmic)

历史 TRACE 的辅助读出监督训练、阶段矩阵及其配置保存在原归档。 [历史研究线](../../docs/archive.md)
