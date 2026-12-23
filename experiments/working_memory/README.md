# Working Memory · seed 11

[方法](../../docs/studies/working-memory/method.md) · [实验设置与预算](../../docs/studies/working-memory/README.md) · [原基线](../../docs/README.md#主结果与阶段矩阵)

## 代码和数据

`looplora/memory/controller.py` 实现冻结键、逐 token 递推、历史二阶矩和每步投影。`runtime.py` 在两个底座的原生循环边界挂接训练前向。`vllm.py` 从单进程的实际请求布局分发控制量。历史低秩基线及推理权重合并复用原代码。

`protocol.py` 从已发布的相同底座和任务流读取配置。`native_recipe.method` 是复用基础训练和解码设置的模板键。是否训练 Q/V 由 `arm` 和 `qv` 记录，独立方法 `wm` 的 `qv` 为空。`features.py` 产生对齐截断后实际输入的键。`train.py` 在训练任务内读训练键，InfLoRA 另读当期标定键。`evaluate.py` 仅在生成时读评测键。每阶段的记录与权重 SHA-256 一起写入。每次评测的预测、路由计数和分数均保留在数据盘。

## 复现

在仓库根目录运行。环境与数据沿用 [TRACE 末轮监督实验](../trace-native-ce-seed11/README.md)和 [Inkling 单卡无损存储](../trace-native-ce-seed11/report/efficiency.md)。Ouro 的 vLLM 为 0.18.0，Inkling 为 0.35.0。两套模型都使用单进程 eager 模式。运行前须有本机已校验的数据清单、模型快照和 Inkling 存储预检文件。固定 GPU 0–3，同一卡同一时刻只运行一个工作进程。可用 `LOOPLORA_MEMORY_ROOT` 另设空输出目录，默认 `/data0/ziyi/looplora/working-memory-seed11`。

```bash
py=/root/miniconda3/envs/sea/bin/python
"$py" -m pytest -q tests/test_working_memory.py tests/test_memory_*.py
"$py" -m experiments.working_memory.runner queue --dev
"$py" -m experiments.working_memory.runner queue
```

预检使用独立目录。每组在前两项任务各取 32 条训练和至多 8 条标定样本，训练一轮。每任务评测 6 个开发提示，每题最多生成 12 个 token。另用开发集上的确定性干预对照 HF 与 vLLM 的首 token 和第二 token，验证跨轮控制的生效位置。正式训练从头开始，前后两套检查点不互用。重启相同命令从上一个已完成阶段、或已有的完整任务评分继续。

正式实验启动时，在另一个终端启动单次日志进程。它只读取标量，不上传原始输入、答案、预测文本或权重。全部正式任务结束后退出。

```bash
CUDA_VISIBLE_DEVICES="" /root/.cache/looplora/swanlab-venv/bin/python -m experiments.working_memory.tracking
```

`<模型>/<基准>/features/` 保存冻结键。每个 `<模型>/<基准>/<配置>/` 内的 `stage-N.pt` 和 `stage-N.json` 是可恢复的阶段状态与训练统计，`evaluation/stage-N.json` 保存该行分数和对应的训练、推理代码摘要，`predictions/stage-N/` 保留逐题输出。历史状态 $C,S,c$ 不进入推理路径。配置目录为 `wm`、`wm-lora` 和 `wm-inflora`。
