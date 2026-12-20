# Ouro 的两种 Fisher 基线与原始训练归档

CRG 部分使用末轮任务监督，属于当前结果。TRACE 部分记录使用辅助读出的历史训练与评测。 [TRACE 末轮监督的新配方](../trace-native-ce-seed11/README.md) [当前两底座主结果](../../docs/README.md#主结果与阶段矩阵)

使用固定 Ouro-1.4B、种子 11、TRACE 官方顺序 1 的八任务及 CRG Algorithmic 的十任务流。沿用主比较完整的训练、标定和测试划分、监督损失、更新数、BF16 环境及四轮 vLLM 0.18.0 贪心生成。TRACE 每阶段覆盖 7,794 条测试样本，CRG 每阶段覆盖 4,000 条。 [方法定义](../../docs/studies/shared-fisher-lora/method.md) · [已核验的主比较设置](../trace-crg-fisher234-seed11/README.md)

原归档单列两档 Multi-depth Fisher 和六种非 Fisher 基线，覆盖十六张阶段矩阵的 1,312 个分数单元格。 [原归档汇总](report/main-summary.md) · [TRACE 矩阵](report/trace-matrices.md) · [CRG 矩阵](report/crg-matrices.md) · [试验日志](logs/)

[Final Fisher 的 CRG 矩阵](report/crg-ablations.md#final-fisher)和上述 CRG 的八张矩阵一起进入当前主表。无 Fisher 和 Fisher(2,4) 为额外标定对照。

| 轨迹 | 每任务秩 | 历史强度 | 每批标定读出 |
| --- | ---: | ---: | --- |
| Multi-depth Fisher，秩 8 | 8 | 0.1 | 2、2、3、3、4、4 |
| Multi-depth Fisher，秩 32 | 32 | 0.1 | 2、2、3、3、4、4 |
| 去掉历史正则 | 8 | 0 | 跳过标定 |
| Final Fisher，秩 8 | 8 | 0.1 | 4、4、4、4、4、4 |
| 第二与第四轮 | 8 | 0.1 | 2、2、2、4、4、4 |

两套任务流各独立训练五条轨迹。两档秩在共享结构下分别提供每轮至多 8 和 32 个方向，后者报告为更大的参数预算。消融以秩 8 为参照。去掉历史正则组保留逐任务追加和冻结旧因子的训练流程。三种秩 8 标定配置使用相同标定样本、六组独立探针和模型抽样、相同目标位置与秩 24 存储预算。六次观察使两、三种读出的权重在各自集合内均等。深度本身决定前后向经过的循环数，同时报告实测标定秒数。

每套任务流在当前评测器上生成一份共同冻结参考。每学完一个任务，用该检查点评测整套任务流的全部测试任务。原归档将两档 Multi-depth Fisher 与六种非 Fisher 基线并列，沿用同一任务列及测量口径。原归档的读出报告给出包含 Final Fisher 在内的六张矩阵，并重复展示两张秩 8 参照矩阵。汇总最终、即时、BWT、FWT、净习得、参数量及标定代价。归档检查点摘要、测试样本 ID 和 CRG 逐题复算证据。

去掉历史正则的对照衡量 Fisher 的总体作用。仅第四轮对照衡量引入中间读出是否增加收益。第二与第四轮对照衡量纳入第三轮后的净变化，其中既包含新增的中间读出，也包含读出混合比例的变化。所有消融沿用相同的监督损失。

九十个新训练阶段的评测全部生成。当前归档包含 16 张主比较矩阵与 6 张新增消融矩阵。消融报告同时重列两张秩 8 主轨迹以便比较。 [消融汇总](report/ablation-summary.md) · [TRACE 消融](report/trace-ablations.md) · [CRG 消融](report/crg-ablations.md) · [完整分数和溯源](report/summary.json) · [SwanLab](swanlab-runs.json)

## 实现与运行验收

1. 在 `looplora/lora.py` 加入静态的逐任务 LoRA 分支，复用普通因子和静态合并。通过 `looplora/training.py` 选择该适配器，运行中只优化当前任务的 $A,B$。
2. 复用低秩行摘要与模型抽样实现共享探针标定。通过 `looplora/run.py` 标定任务结束锚点，历史强度为零时跳过标定。核验共享探针梯度等于四轮探针梯度之和、历史位移数值和存档恢复。
3. 用锁定试验配置和现有 GPU 租约分发器准备十条轨迹。在正式 GPU 工作之前完成新的独立设计、实现和运行核验。实卡预检核对真实 Ouro 的两阶段历史项、vLLM worker 的合并权重，以及与 Transformers BF16 math SDPA 在相同提示上的 token 对数概率。
4. 训练与阶段评测使用 GPU 0–3，最多同时占用四张卡。按原始固定任务流运行，中途可从自身检查点继续；每个检查点提交后可并行评测。
5. 对齐测试样本与训练、标定预算，完整复算 CRG，验证全部 90 个新阶段检查点与分数，更新论文主结果、消融及文档导航。 [独立审查记录](review.md)

## 复现

在仓库根目录使用已安装 vLLM 0.18.0 及 CRG 评分依赖的实验环境。配置沿用现有 TRACE 和 CRG 数据路径及 Ouro snapshot，同时校验它们与历史主对比的摘要。准备阶段生成十个锁定配方，正式运行读取通过的实卡预检，并用各自尚未完成的阶段继续。

~~~bash
export PYTHONPATH="$PWD:/root/.cache/looplora/vendor:/data0/ziyi/looplora/crg-deps"
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
experiment=experiments.trace-crg-shared-fisher-seed11
study_root=/data0/ziyi/looplora/trace-crg-shared-fisher-seed11
study_python=/root/miniconda3/envs/sea/bin/python

"$study_python" -m "$experiment.runner" prepare --output "$study_root"
"$study_python" -m "$experiment.runner" preflight --output "$study_root" --gpus 0 1 2 3
"$study_python" -m "$experiment.runner" run --output "$study_root" --gpus 0 1 2 3
"$study_python" -m "$experiment.runner" status --output "$study_root"
"$study_python" -m "$experiment.publication" --root "$study_root" \
  --output experiments/trace-crg-shared-fisher-seed11/report
~~~

[发布入口](publication.py)沿用预检记录锁定的[原始计分程序](report.py)。仅复核仓库中的六张结果页时，可运行 `python -m experiments.trace-crg-shared-fisher-seed11.publication --check`。

使用 SwanLab 的 loora 项目同步进度。配置、训练日志、评测记录、检查点和逐条预测保存在实验根目录。

~~~bash
/root/.cache/looplora/swanlab-venv/bin/python -m experiments.swanlab_tracking "$study_root"
~~~
