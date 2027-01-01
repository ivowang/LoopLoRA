# Ouro 三领域持续后训练

[实验协议](../../docs/empirical_study/ouro-pilot.md) · [结果总览](../../docs/empirical_study/ouro-pilot/results.md) · [复现顺序与参数](../../docs/empirical_study/ouro-pilot/reproduction.md) · [数据表字段](../../docs/empirical_study/ouro-pilot/tables/README.md)

## 从公开数据复算

在 `empirical_study` 分支仓库根目录运行。只需 Python 3.11 或更新版本、NumPy 与 Matplotlib。用于生成论文图的环境为 Python 3.13、NumPy 2.4.4、Matplotlib 3.10.9。

```bash
python -m experiments.posttraining.check_public
```

[核验程序](check_public.py)在临时目录中重建 8 份完整页面或页面的数值结果部分、1 份汇总 CSV 和 14 张图。它用匿名通过模式重算首评同题差、相对共同起点的变化及分差来源，并从频数重建 MMLU-Pro 的起点拆分。其他结果使用随仓库发布的汇总值。所有文字输出逐字节核对，图形文件名必须一致，PNG 字节差异单列。附加 `--exact-images` 要求图像文件也完全一致。字体、绘图库和平台可能影响渲染。程序不改工作区，不加载模型，不访问原始题目、生成回答或服务端日志。它不能代替重新判分或训练。

## 从语料复现训练和评测

以下模块按执行顺序列出。完整命令、路径、软件版本和先决条件见[复现说明](../../docs/empirical_study/ouro-pilot/reproduction.md)。默认数据路径来自 [env.sh](env.sh)。新运行使用独立的空目录。评测代码只在隔离判题器内执行生成的程序。

| 步骤 | 主要文件 | 检查对象 |
| --- | --- | --- |
| 固定数据 | [public](public/)、[sources](sources.py)、[external](external.py)、[data](data.py) | 外部题集版本、训练候选、演示答案与去重、固定题序 |
| 核验答案 | [math_judge](math_judge.py)、[code_judge](code_judge.py)、[instructions](instructions.py) | 答案等价、隔离测试、逐条及整题约束 |
| 训练 | [preflight](preflight.py)、[train](train.py)、[policy](policy.py)、[audit](audit.py)、[tracking](tracking.py) | 共享热身、四组正式轨迹、恢复状态、实际题序和优化步、SwanLab 标量 |
| 生成与评分 | [decode](decode.py)、[evaluate](evaluate.py)、[regrade](regrade.py)、[proofs](proofs.py) | vLLM 权重、采样设置、回答和复判回执 |
| 首评统计 | [report](report.py)、[comparisons](comparisons.py)、[outcomes](outcomes.py)、[publish](publish.py)、[figures](figures.py) | 按题配对、分差拆分、训练过程和外部评测 |
| 推理敏感性 | [weight_receipt](weight_receipt.py)、[repeat_report](repeat_report.py)、[numeric_report](numeric_report.py)、[fixed_report](fixed_report.py) | CPU 合并、换卡、加载顺序、归约分块 |
| 额外诊断 | [arc_check](arc_check.py)、[rule_sets](rule_sets.py)、[mmlu_check](mmlu_check.py)、[mmlu_report](mmlu_report.py)、[mmlu_origins](mmlu_origins.py) | ARC 与 MMLU-Pro 选项轮换、指令规则重合、起点与终点分差 |
