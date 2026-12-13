# TRACE 与 CRG 主实验的两种秩预算

Ours 的两种配置均采用降序硬谱分段和等权 Fisher(2,3,4)。总秩 8 的配置与四种 LoRA 基线对齐单任务适配的名义总秩，硬分段后每轮至多 2 个方向。总秩 32 的配置在硬分段后每轮至多 8 个方向，与四种 LoRA 基线在单任务适配中每轮所用的名义秩对齐。两组的可训练参数分别为 1,573,248 和 6,292,992。 [总秩 8 已完成的轨迹](../trace-crg-fisher234-rank8-seed11/README.md) · [六种基线](../trace-crg-seven-methods-seed11/README.md)

两组计算均使用冻结的 Ouro-1.4B、种子 11、TRACE 官方顺序 1 和 CRG Algorithmic 官方顺序。训练预算、Fisher 摘要、四轮 vLLM 后端及测试样本对齐。总秩 32 的两条轨迹从冻结模型重新训练。每个阶段评测全部任务。主表采用共享的四轮冻结参考，并保留总秩 8 及六个既有基线的原始训练轨迹。六项消融以总秩 8 为参照。 [主表与参数预算](report/main-summary.md) · [TRACE 八张 8×8 矩阵](report/trace-matrices.md) · [CRG 八张 10×10 矩阵](report/crg-matrices.md)

## 复现

使用同一运行环境和物理 GPU 0–3 的租约。准备时核对两个秩的配方，并复用相同冻结底座的评测。每个训练阶段提交检查点后即可评测。要复现原始运行源码，使用包含锁定配方与分发入口的提交 `3100ad7`。 [运行与统计核验](review.md)

```bash
export PYTHONPATH="$PWD:/root/.cache/looplora/vendor:/data0/ziyi/looplora/crg-deps"
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
python_bin=/root/miniconda3/envs/sea/bin/python
study=experiments.trace-crg-fisher234-rank8-seed11
rank8=/data0/ziyi/looplora/trace-crg-fisher234-rank8-seed11
rank32=/data0/ziyi/looplora/trace-crg-fisher234-rank32-seed11
"$python_bin" -m "$study.runner" prepare --rank 32 --paired-root "$rank8" --output "$rank32"
"$python_bin" -m "$study.stage_scheduler" --output "$rank32" --gpus 0 1 2 3
```

日志同步到 SwanLab 的 `loora` 项目。 [Rank 32 的两条运行](rank32-swanlab-runs.json)

```bash
/root/.cache/looplora/swanlab-venv/bin/python -m experiments.swanlab_tracking "$rank32"
```

两条轨迹完成后，核验全部训练检查点和评测阶段，逐题复算 CRG，然后生成 16 张阶段矩阵。

```bash
CUDA_VISIBLE_DEVICES='' "$python_bin" -m "$study.report" --rank 32 --root "$rank32" --output "$rank32/report"
CUDA_VISIBLE_DEVICES='' "$python_bin" -m "$study.promote" --root "$rank8" --rank32-root "$rank32" --output "$rank32/report/primary"
```

数据盘 `report/primary/` 下生成的四个主表文件归档到此目录的 `report/`。 [Rank 32 锁定配置](rank32-configurations/)
