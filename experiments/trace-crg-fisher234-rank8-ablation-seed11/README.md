# 总秩 8 与 Fisher(2,3,4) 的完整消融

六项对照沿用新主实验的 TRACE 顺序 1、CRG Algorithmic、种子 11 和四轮 vLLM。完整矩阵覆盖每个训练阶段和全部测试任务。 [对照定义与解释](../../docs/studies/fisher234-rank8-ablation/README.md)

## 运行

在独立工作区使用 Ouro 的原训练环境。各输出目录位于公共根目录下，共用 GPU 0–3 的物理租约。主实验有就绪作业时先分配主实验，其余槽位运行消融。反序、逐段正交、逐轮 Fisher 和全共享各经过真实 Ouro 训练与 vLLM 恢复核验后启动整条训练轨迹。TRACE Fisher(2,4) 使用核验后的八个历史检查点，重新生成全部四轮分数。

```bash
export PYTHONPATH="$PWD:/root/.cache/looplora/vendor:/data0/ziyi/looplora/crg-deps"
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=2
python_bin=/root/miniconda3/envs/sea/bin/python
study=experiments.trace-crg-fisher234-rank8-ablation-seed11
shared=/data0/ziyi/looplora/trace-crg-fisher234-rank8-ablation-seed11
output="$shared/complete"
"$python_bin" -m "$study.runner" prepare --output "$output" --shared "$shared" --runs \
  crg/diagonal-fisher crg/shared crg/reverse crg/bandwise crg/fisher24 \
  trace/without-fisher trace/diagonal-fisher trace/shared trace/reverse trace/bandwise trace/fisher24
"$python_bin" -m "$study.runner" run --output "$output" --shared "$shared"
```

CRG 去掉 Fisher 的轨迹从同一冻结底座重训，在主实验锁定的原源码上使用 `strength=0`，保留诊断用标定统计。它使用 `$shared/initial`，其准备回执和实际启动脚本与结果一起保存在数据盘。按目录用 SwanLab 跟踪两组作业到 `loora`。

```bash
/root/.cache/looplora/swanlab-venv/bin/python -m experiments.swanlab_tracking "$output"
```

`scheduler.log` 记录作业与 GPU 租约。每条轨迹的 `results.json` 由完整的检查点和评测分片汇总。逐题 CRG 生成及模型检查点保存在数据盘。

在主实验和两批消融完成后，核验并整理 12 张完整矩阵，逐题重新计分 CRG，并在两个保存阶段的相同权重位移下比较联合和逐轮 Fisher 二次式。

```bash
CUDA_VISIBLE_DEVICES='' "$python_bin" -m "$study.report" --shared "$shared" --output "$shared/report"
```
