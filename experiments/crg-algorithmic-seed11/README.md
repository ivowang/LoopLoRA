# 早期 CRG Algorithmic 四方法对照

沿用 CRG Algorithmic 发布的十项技能顺序，在冻结 Ouro-1.4B 上从头训练。模型种子 11，训练和 vLLM 推理均执行四轮，只在第 4 轮做答案 token 和 EOS 的 CE。四组共用数据、提示、训练暴露量和解码条件。 [选型与数据审计](../../docs/studies/benchmark-selection/2026-12-review.md) · [CRG 任务流](https://arxiv.org/html/2608.18574v3#A1) · [论文主结果中的 CRG 七张矩阵](../trace-crg-seven-methods-seed11/report/crg-matrices.md)

| 方法 | 分支规则 | 秩 |
| --- | --- | --- |
| LoopLoRA | 继承 TRACE 四轮终点最高的硬谱分段和 Fisher(2,4)，历史强度 0.1 | 总 32，每轮最多 8 |
| O-LoRA | 冻结历史方向，新分支带原版正交惩罚 | 每轮共享 8 |
| SD-LoRA | 冻结历史方向，继续更新任务幅度 | 每轮共享 8 |
| InfLoRA | 四轮共用低秩增量，用四轮输入标定 DualGPM | 每轮共享至多 8 |

四组在每轮都有至多 8 个新增方向。谱分段在共享热身阶段训练总秩 32 的更新，分段后四轮使用不同方向。参数预算和累计存储逐阶段报告。Fisher 的 2、4 指两个记忆标定读出。CRG 实验使用统一的末轮任务监督。 [历史秩 32 结果](../../docs/studies/spectral-rank32/README.md) · [基线实现](../../docs/studies/spectral-looplora/baselines.md)

## 数据与训练预算

使用固定的 `reasoning-gym==0.1.24` 生成器，按任务和切分隔离有效种子，并按规范化题面与输入实例去重。每任务目标为 1,600 训练、256 开发、400 测试。Fisher 和 InfLoRA 从同一当前任务训练集取固定的 128 条标定样本。训练有效批量 16，初始 3 遍、每阶段 300 步。冻结底座和独立任务 LoRA 在开发集评估学习空间，按开发结果锁定难度和训练预算。正式模型从冻结底座重新开始。

水壶题扩至 3–16 升，保留三个水壶，使用最短解为 3–6 步的 2,355 个规范化实例。凯撒题公开移位量，并把同一明文的所有密文变体分到同一切分。二值矩阵按尺寸分配配额，对齐三个切分的难度构成。生成集逐题核对规范解，训练、开发与测试合计 22,560 道独立实例。 [数据清单](data-manifest.json) · [令牌长度核验](token-audit.json) · [独立核验](review.md)

## 运行

从仓库根目录运行。使用原 Ouro、PyTorch 和 vLLM 0.18.0 环境。仅在数据准备环境安装 `reasoning-gym==0.1.24`。 [模型与环境](../../docs/guides/reproduce-spectral-looplora.md#环境与输入)

```bash
export PYTHONPATH="$PWD:/root/.cache/looplora/vendor"
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=2
root=/data0/ziyi/looplora/crg-algorithmic-seed11
study=experiments.crg-algorithmic-seed11
python -m looplora.crg_data prepare --output-dir "$root/data"
python -m "$study.runner" prepare --output "$root"
python -m "$study.runner" develop --output "$root" --gpus 0 1 2 3
```

`develop` 执行四组短训练和第 4 轮后端对比，再用各任务完整的 256 条开发题检查单任务 LoRA 的学习空间。核对 `$root/development/summary.json` 及训练损失后进入正式训练。 [真实 Ouro 开发结果](development.md)

```bash
python -m "$study.runner" run --output "$root" --gpus 0 1 2 3
python -m "$study.report" --root "$root"
```

`status --output "$root"` 查看进度。训练和评测使用 GPU 0–3 的空闲卡，阶段提交后可续跑。模型检查点和逐题生成存数据盘。用装有 SwanLab 的 Python 运行 `python -m experiments.swanlab_tracking "$root"` 同步各阶段。 [SwanLab loora](../../docs/guides/swanlab.md)

冻结参考及每组十个阶段都评测同一组 4,000 题，共 164,000 次贪心解码。报告 10×10 阶段矩阵、最终宏平均、即时学习增益、后向迁移和格式有效率。

## 结果与归档

已归档四组完整的 40 个训练阶段和 40 个正式评测阶段。InfLoRA 和 LoopLoRA 的终点宏平均 pass@1 分别为 43.60% 和 35.68%。原始预测和模型检查点保存在数据盘，索引记录了它们的 SHA-256。 [结果与分析](results.md) · [四组完整矩阵](report/summary.md) · [归档索引](artifacts.json) · [调度日志](logs/formal-supervisor.log)
