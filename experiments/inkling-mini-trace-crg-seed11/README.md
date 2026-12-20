# Inkling 2 Mini Base 的初版配方与预检

本目录保存初版 Inkling 移植的预检与配方。CRG 已采用原生末轮监督，TRACE 的初版轨迹属于辅助监督归档。 [TRACE 末轮监督的新配方](../trace-native-ce-seed11/README.md) [Final Fisher 及读出对照](../inkling-fisher-ablation-seed11/README.md) · [完整结果](../../docs/README.md#主结果与阶段矩阵)

使用 Thinking Machines 发布的 Inkling 2 Mini Base，固定提交 b733a3f3232b24bf3f8015d80ca16705d972d40a。前六层和末六层各执行一次，中间 12 层执行原生三轮。训练和评测均为纯文本。给定读出深度时，执行相应次数的中间层，再经过同一末六层、最终读出层和原生 logit softcap。 [模型和配置](https://huggingface.co/thinkingmachines/Inkling-2-Mini-Base/tree/b733a3f3232b24bf3f8015d80ca16705d972d40a)

## 实验设置

初版配方中每套任务流从同一冻结底座分别训练顺序 LoRA、O-LoRA、SD-LoRA、InfLoRA、HiDe-Prompt、CODA-Prompt，以及秩 8 和秩 32 的 Multi-depth Fisher。低秩方法在三轮共用循环核 24 个 Q/V 线性投影的更新。Multi-depth Fisher 沿用直接累加 $BA$ 和共享权重历史正则，等权标定第二、第三轮，每批各三组观测。历史系数为 0.1，探针宽度为 8，摘要秩为 24。秩 8 为匹配的名义秩，秩 32 用于观察扩大预算后的表现。 [Multi-depth Fisher 方法](../../docs/studies/shared-fisher-lora/method.md)

| 任务流 | 训练 | 监督损失 | 每阶段全量测试 |
| --- | --- | --- | --- |
| TRACE 官方顺序 1，8 个任务 | 每任务至多 1,000 条，5 epochs | $\mathrm{CE}_3 + 0.2\,\mathrm{CE}_2$ | 7,794 条 |
| CRG Algorithmic，10 个任务 | 每任务 1,600 条，3 epochs | $\mathrm{CE}_3$ | 4,000 条 |

沿用已核验的划分、种子 11、有效批量 16、2,048 个文本 token 上限、逐任务生成上限及各方法训练超参数。提示基线使用 32 个额外的连续位置。单次前向在 TRACE 至多合并 8 条样本，在 CRG 至多合并 16 条，padding 后统一限制为 2,080 个位置。真实权重上测量了同一优化步的时间和显存，短序列受益于较大的物理批量，MeetingBank 的长样本由位置预算分开执行。标定每批 1 条样本，每阶段至多 128 条。Inkling 使用其原生 tokenizer，按新 tokenizer 检查目标截断及监督 token 数，并在同一底座上的各方法之间对齐。所有阶段使用原生三轮和同一贪心评测协议。每套任务流先生成一次冻结参考。 [Ouro 主比较设置](../trace-crg-shared-fisher-seed11/README.md) · [基线细节](../trace-crg-seven-methods-seed11/README.md)

## 移植与验收

1. 固定模型权重、tokenizer 和软件依赖。在双 A800 上以 BF16 加载官方混合精度专家权重的反量化值，循环核和词表头位于同一张卡。通过真实前向、梯度重计算与长序列反传检查显存。
2. 共用既有持续学习逻辑，核对每轮 Q/V 调用、历史分支冻结、Fisher 标定、InfLoRA 输入协方差、连续前缀、HiDe 的词表残差及两阶段恢复。
3. 使用支持 Ampere 的 vLLM 0.35.0 加载官方快照，专家保留发布时的 NVFP4 和 MXFP8 权重。每项任务的请求按文本长度稳定排序，每批至多 64 条，所有方法以 eager 模式解码。核对每个阶段合并后的 Q/V 张量，验证连续前缀与词表残差。固定续写逐条送入两套后端，比对 BF16 与打包权重的对数概率。所有探针的平均绝对误差上限为 0.20。单项上限为 0.80，连续前缀下两侧概率均低于 10% 的 token 则检查概率绝对误差，上限为 5 个百分点。连续前缀另做同一 vLLM 内的缓存与逐步重算对照，对数概率绝对误差上限为均值 0.10、单项 0.35。 [vLLM Ampere 实现](https://github.com/vllm-project/vllm/pull/69165)
4. 锁定十六条正式轨迹与两套冻结参考。仅使用物理 GPU 0–3，按作业显存预算安排训练与已就绪的阶段评测。每个检查点评测任务流的所有测试任务。
5. 核对 144 个阶段检查点、16 张完整矩阵、1,312 个分数单元格及每个方法的样本 ID。用 TRACE 与 CRG 的原始评分器重算 830,610 条生成的指标，包含两套冻结参考。将主比较、配置和日志归档到仓库，并将完整矩阵接入论文。

## 真权重预检与运行日志

所有 16 条配置通过双卡两阶段训练、单卡 vLLM 评测和阶段恢复检查。长序列检查覆盖 2,048 个文本位置和含连续前缀的 2,080 个位置。完整的预检保留了逐方法的误差与检查点摘要。连续前缀的跨后端对照中，低概率 token 最大绝对误差为 3.89 个百分点。同一 vLLM 的缓存解码与逐步重算相比，最大单项对数概率绝对误差为 0.292。两套评测的冻结查询缓存分别覆盖 TRACE 的 7,794 条和 CRG 的 4,000 条测试输入。 [预检回执](report/preflight-receipt.json) · [运行环境与输入摘要](report/preparation.json) · [样本与 token 核对](report/token-audit.json) · [16 条 SwanLab 轨迹](swanlab-runs.json)

## 复现

运行前准备 [Ouro 主实验使用的数据清单](../trace-crg-shared-fisher-seed11/README.md) 和本节的 Inkling 环境。`prepare` 核对每个划分的摘要、训练样本预算、生成长度及固定测试样本 ID。训练作业使用两张卡，阶段评测使用一张卡。预检和正式队列通过同一套 GPU 锁限定物理卡 0–3。Transformers 训练使用随包发布的 PyTorch 内核，便于在固定的离线环境中启动和恢复。

```bash
env_dir=/data0/ziyi/looplora/envs/inkling-mini-vllm035
python3.11 -m venv "$env_dir"
inkling_python="$env_dir/bin/python"
"$inkling_python" -m pip install -r experiments/inkling-mini-trace-crg-seed11/requirements.txt
export PATH="$env_dir/bin:$PATH"
export CUDA_HOME="$env_dir/lib/python3.11/site-packages/nvidia/cu13"
export FLASHINFER_WORKSPACE_BASE=/data0/ziyi/looplora/envs/inkling-flashinfer-cache
export USE_HUB_KERNELS=NO
export OMP_NUM_THREADS=8
export MKL_NUM_THREADS=8
test -e "$CUDA_HOME/lib64" || ln -s lib "$CUDA_HOME/lib64"
test -e "$CUDA_HOME/lib/libcudart.so" || ln -s libcudart.so.13 "$CUDA_HOME/lib/libcudart.so"
"$inkling_python" - <<'PY'
from huggingface_hub import snapshot_download

snapshot_download(
    "thinkingmachines/Inkling-2-Mini-Base",
    revision="b733a3f3232b24bf3f8015d80ca16705d972d40a",
    local_dir="/data0/ziyi/looplora/models/inkling-2-mini-base",
)
PY
output=/data0/ziyi/looplora/inkling-mini-trace-crg-seed11
study=experiments.inkling-mini-trace-crg-seed11
"$inkling_python" -m "$study.runner" prepare --output "$output"
"$inkling_python" -m "$study.runner" preflight --output "$output" --gpus 0 1 2 3
"$inkling_python" -m "$study.runner" run --output "$output" --gpus 0 1 2 3
"$inkling_python" -m "$study.report" --root "$output"
```

调用 `runner status --output "$output"` 查看各轨迹的已保存检查点和已评测行。每阶段输出一个可恢复的检查点及一整行测试成绩，原始文本、结束原因和统计摘要随评测保存在数据盘。报告核对各阶段的检查点和原始预测摘要，并生成可读矩阵与机器可读结果。

准备环节结束后，在另一终端执行以下命令记录训练与评测。运行按输出目录名称归组，项目为 `loora`。 [SwanLab 追踪](../../docs/guides/swanlab.md)

```bash
swanlab_python=/root/.cache/looplora/swanlab-venv/bin/python
"$swanlab_python" -m experiments.swanlab_tracking "$output"
```
