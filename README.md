# LoopLoRA

LoopLoRA studies rehearsal-free continual fine-tuning of recurrent-depth language models. The adapter shares low-rank directions across loop steps, learns the amplitudes at two endpoints, and regularizes the drift of the combined update using each task's reference distribution. See [paper.md](paper.md) for the method and experiment protocol.

## Environment and data

Use Python 3.11 and a CUDA-enabled PyTorch environment. The Ouro and Huginn cache implementations were checked on Transformers 4.57.6. On the experiment machine, PyTorch 2.10.0 and CUDA 12.8 are available in the existing `sea` environment.

~~~bash
python -m pip install -r requirements.txt
python -m looplora.data prepare --suite pilot --output-dir data/pilot --seed 11
python -m looplora.data prepare --suite trace --output-dir data/trace --seed 11
python -m looplora.data prepare --suite long15 --output-dir data/long15 --seed 11
~~~

The manifests record the source revisions, splits, hashes, task orders and sample counts. The training process reads the current task's training and calibration files. It saves adapter parameters and Gram moments. The evaluator uses the specified development or test split and records each evaluated sample set's hash.

Fetch the published model revisions before running jobs.

~~~bash
python - <<'PY'
from huggingface_hub import snapshot_download
from looplora.backends import MODEL_REVISIONS
from looplora.run import Config
for repo, revision in MODEL_REVISIONS.values():
    print(snapshot_download(repo, revision=revision, cache_dir=Config.__dataclass_fields__["cache_dir"].default,
                            allow_patterns=["*.safetensors", "*.json", "*.txt", "*.py"]))
PY
~~~

The loader also accepts a local copy of a pinned snapshot via `LOOPLORA_OURO_SNAPSHOT` or `LOOPLORA_HUGINN_SNAPSHOT`.

## Run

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
python -m looplora.queue --preset trace --manifest data/trace/manifest.json \
  --queue queues/trace --runs runs/trace \
  --frozen-reference runs/trace-frozen/results.json --eval-batch 64 --micro-batch 8 \
  --activation-checkpointing
python -m looplora.sweep --config-dir queues/trace --gpus 0,1,2,3 --wait-free
~~~

Resume with the same configuration and output directory. The atomic checkpoint stores the completed stage, adapter state and all preceding metrics. `worker.log` records task-level progress and `results.json` records evaluation sizes, scores, paired-depth comparisons and resource usage. Use the current protocol's split and depth settings when comparing runs. Main results at primary depths use the full test splits. Adjusted comparisons at secondary depths use the matching panel evaluated at training depth.

Generate a paired report from completed run directories with `python -m looplora.report --scope main 'runs/trace/*'`. Run checks with `python -m pytest -q`. See [docs/experiments.md](docs/experiments.md) for dated experiment records.
