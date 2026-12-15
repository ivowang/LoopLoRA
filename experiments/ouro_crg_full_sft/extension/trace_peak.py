"""Exercise the actual high-target ScienceQA batch at d=4 and a lossless FP32 restart."""

import argparse
import gc
from pathlib import Path
import random
from tempfile import TemporaryDirectory

from safetensors import safe_open
import torch

from looplora.training import batch_groups, microbatches
from ..analysis import SEEDS
from ..audit import require
from ..common import BATCH, digest, log, read, sha, stage_seed, verify_model, write
from ..model import FullSFT, encoded, save_state
from ..verify_pilot import gradient_check
from .trace_data import EPOCHS, ORDER, rows, verify_data
from .trace_io import runtime
from .trace_runtime import step


def worst_group(root, examples):
    # Earlier microbatches leave full FP32 gradients allocated. Maximize remaining target count.
    inputs = read(root/"trace-inputs.json")
    plans = inputs["tasks"]["ScienceQA"]["train"]["plans"]
    high = 0
    for seed in SEEDS:
        rng = random.Random(stage_seed(seed, ORDER.index("ScienceQA")+1))
        budgets = []
        for _ in range(EPOCHS):
            for group in batch_groups(examples, BATCH, rng):
                micros = list(microbatches(group, BATCH, inputs["limit"]))
                targets = [sum(len(x.target_ids) for x in part) for part in micros]
                padded = [max(len(x.ids) for x in part)*len(part) for part in micros]
                budgets.append((sum(targets), padded))
                maximum = max(targets[1:], default=0)
                if maximum > high:
                    high = maximum
                    best = (micros, dict(seed=seed, update=len(budgets), targets=targets, padded=padded))
        require(digest(budgets) == plans[str(seed)]["step_budgets_sha256"], "Different ScienceQA plan")
    require(high == 4105, "Unexpected ScienceQA target count")
    return best


def run(root, scratch):
    verify_model()
    verify_data(root)
    env = runtime("trace_peak.py")
    sft = FullSFT(4)
    examples = encoded(sft.backend.tokenizer, rows(root, "ScienceQA", "train"))
    micros, meta = worst_group(root, examples)
    sft.begin(5e-6)
    step(sft, [examples[:2]])  # Initialize AdamW's first and second moments.
    torch.cuda.reset_peak_memory_stats()
    result = step(sft, micros, audit=True)
    gradient_check(result)
    peak = torch.cuda.max_memory_allocated()
    sft.check()
    sft.end()
    with TemporaryDirectory(dir=scratch) as tmp:
        path = Path(tmp)/"master.safetensors"
        signature = save_state(sft.master, path)
        del sft
        gc.collect()
        torch.cuda.empty_cache()
        restored = FullSFT(4)
        restored.restore(path)
        with safe_open(path, framework="pt", device="cpu") as fp:
            for name, value in restored.master.items():
                ref = fp.get_tensor(name)
                require(torch.equal(value.cpu(), ref)
                        and torch.equal(restored.params[name].detach().cpu(), ref.bfloat16()), "Inexact restore")
    write(root/"checks/peak.json", dict(environment=env, plan_sha256=sha(root/"trace-inputs.json"),
                                       depth=4, task="ScienceQA", lr=5e-6, warmup=2, group=meta,
                                       peak_bytes=peak, audit=result, master_sha256=signature,
                                       restored_tensors=len(restored.master)))
    log("trace_peak_verified", peak=peak, **meta)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("--scratch", type=Path, required=True)
    args = cli.parse_args()
    run(args.root, args.scratch)
