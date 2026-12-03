# LoopLoRA

LoopLoRA studies rehearsal-free continual fine-tuning of recurrent-depth language models. The current adapter distributes a task's ordered singular components across Ouro loops and regularizes the joint effect of later updates on old tasks. See the [method](docs/spectral-method.md) and [two-arm TRACE protocol](docs/spectral-experiments.md). [paper.md](paper.md) preserves the earlier endpoint design.

## Environment and data

Use Python 3.11 and a CUDA-enabled PyTorch environment. Ouro's cache was checked on Transformers 4.57.6. On the experiment machine, PyTorch 2.10.0 and CUDA 12.8 are available in the existing `sea` environment.

~~~bash
python -m pip install -r requirements.txt
python -m looplora.data prepare --suite pilot --output-dir data/pilot --seed 11
python -m looplora.data prepare --suite trace --output-dir data/trace --seed 11
python -m looplora.data prepare --suite long15 --output-dir data/long15 --seed 11
~~~

The manifests record the source revisions, splits, hashes, task orders and sample counts. The training process reads the current task's training and calibration files. It saves adapter parameters and Gram moments. The evaluator uses the specified development or test split and records each evaluated sample set's hash.

Fetch the pinned Ouro checkpoint before running jobs.

~~~bash
python - <<'PY'
from huggingface_hub import snapshot_download
from looplora.backends import MODEL_REVISIONS
from looplora.run import Config
repo, revision = MODEL_REVISIONS["ouro"]
print(snapshot_download(repo, revision=revision, cache_dir=Config.__dataclass_fields__["cache_dir"].default,
                        allow_patterns=["*.safetensors", "*.json", "*.txt", "*.py"]))
PY
~~~

The loader also accepts a local copy of the pinned snapshot via `LOOPLORA_OURO_SNAPSHOT`.

## Run

Prepare the development comparison on TRACE order 1 and seed 11. Both methods train on C-STANCE and FOMC and evaluate their development splits.

~~~bash
python -m looplora.spectral_experiments dev --manifest data/trace/manifest.json \
  --queue queues/spectral-dev --runs runs/spectral-dev \
  --learning-rate 0.0001 0.0003 --relative-strength 0.1 \
  --sd-amplitude-lr 0.008 --epochs 3 --eval-cap 512 --inline-reference
python -m looplora.sweep --config-dir queues/spectral-dev --gpus 0,1,2,3 --wait-free
~~~

Use the selected development recipe and an evaluation-matched frozen reference for the full comparison. The full queue produced by `looplora.spectral_experiments trace` contains spectral LoopLoRA and SD-LoRA. Depth 4 uses the full test split. Depth 2 uses the same fixed panel as the corresponding depth-4 subset.

Pass `--defer-evaluation` when preparing TRACE to let training publish one checkpoint per task while independent workers evaluate their assigned depths. Run `python -m looplora.run --config CONFIG` to train, then run `python -m looplora.deferred evaluate --config CONFIG --depth 4` and the corresponding depth-2 command on separate devices. An evaluator can start before the checkpoint exists. Use `--first-stage` and `--last-stage` to assign disjoint stage ranges to different workers. `python -m looplora.deferred finalize --config CONFIG` verifies coverage and assembles the final result.

### Endpoint experiments

Prepare independent jobs and schedule one worker per physical GPU. Each worker uses its assigned card for training, Fisher calibration, and generation. The presets select the protocol from the paper. A cap passed at preparation or run time changes the experiment and is recorded in the result metadata.

~~~bash
python -m looplora.queue --preset pilot --manifest data/pilot/manifest.json \
  --queue queues/pilot --runs runs/pilot --max-length 512
python -m looplora.sweep --config-dir queues/pilot --gpus 0,1,2,3
~~~

Run a shared frozen Ouro evaluation so all arms use the same baseline. Each depth can run on a separate GPU.

~~~bash
python -m looplora.queue --preset trace --manifest data/trace/manifest.json \
  --queue queues/trace-frozen --runs runs/trace-frozen --methods frozen --orders order1 --seeds 11 --eval-batch 64
python -m looplora.frozen prepare --config queues/trace-frozen/0000-trace-order1-0011-frozen.json \
  --queue queues/trace-frozen-shards
python -m looplora.sweep --config-dir queues/trace-frozen-shards --gpus 0,1,2,3
python -m looplora.frozen merge --config queues/trace-frozen/0000-trace-order1-0011-frozen.json \
  --output runs/trace-frozen/results.json
~~~

The TRACE preset prepares four jobs on Ouro for official order 1 and seed 11. It pairs LoopLoRA with the paper-form SD-LoRA, the released O-LoRA recipe, and paper-form InfLoRA with DualGPM. All methods use the shared Q/V projections and terminal-loop token loss. O-LoRA uses input-factor L1 with weight 0.5, a zero factor-norm coefficient, LoRA alpha 32 and input dropout 0.1. SD-LoRA uses one shared amplitude per task. InfLoRA visits the same current-task calibration split before and after training. The JSON results record trainable parameter counts, adapter checkpoint tensor bytes, and InfLoRA's effective ranks and collection costs.

~~~bash
python -m looplora.queue --preset trace --manifest data/trace/manifest.json \
  --queue queues/trace-order1-seed11 --runs runs/trace-order1-seed11 \
  --frozen-reference runs/trace-frozen/results.json --eval-batch 64 --micro-batch 8 \
  --activation-checkpointing
python -m looplora.sweep --config-dir queues/trace-order1-seed11 --gpus 0,1,2,3 --wait-free
~~~

Resume with the same configuration and output directory. The atomic checkpoint stores the completed stage, adapter state and all preceding metrics. `worker.log` records task-level progress and `results.json` records evaluation sizes, scores, paired-depth comparisons and resource usage. Use the current protocol's split and depth settings when comparing runs. Main results at primary depths use the full test splits. Adjusted comparisons at secondary depths use the matching panel evaluated at training depth.

Generate a paired report from completed run directories with `python -m looplora.report --scope main --expected-seed 11 'runs/trace-order1-seed11/*'`. Run checks with `python -m pytest -q`. See [docs/experiments.md](docs/experiments.md) for dated experiment records.
