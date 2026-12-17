"""Native Inkling TRACE generation with the frozen vocabulary staged as in TRACE training."""
import argparse
from pathlib import Path
from unittest.mock import patch

import torch
from experiments.ouro_crg_full_sft.common import log, read, sha, write
from . import inkling_decode as decoder
from .decode import output, prepare
from .protocol import GRID, check

TAG = "inkling-trace"


def placement(arm, n, model, kind):
    import accelerate
    check(accelerate.__version__ == "1.13.0", "Unexpected Accelerate")
    return dict(tag=TAG, arm=arm, examples=n, model=model, kind=kind,
                decoder=decoder.bind(TAG), placement=sha(Path(__file__)),
                accelerate=accelerate.__version__, host=["input_embeddings", "lm_head"],
                execution="cuda", dtype="bfloat16")


def verify_placement(home, source):
    expected = placement(source["arm"], source["budget"], source["model"], source["kind"])
    check(source["tag"] == TAG and read(home/"evidence"/"placement.json") == expected,
          "Unverified Inkling TRACE memory configuration")


def stage_vocabulary(backend):
    from accelerate import cpu_offload
    for layer in (backend.model.get_input_embeddings(), backend.model.lm_head):
        check(layer.weight.dtype == torch.bfloat16 and layer.weight.is_cuda and not layer.weight.requires_grad,
              "Unexpected frozen vocabulary weight")
        cpu_offload(layer, execution_device=backend.readout_device)
        check(layer.weight.is_meta, "Vocabulary parameter was not staged")
    torch.cuda.empty_cache()


def staged_prepare(tag, arm, n, record, replay):
    check(tag == TAG, "TRACE only")
    kind = "replay" if replay else "primary"
    home = output(tag, arm, n, kind)
    file = home/"evidence"/"placement.json"
    signature = placement(arm, n, record["model"], kind)
    if file.exists():
        check(read(file) == signature, "Memory configuration changed during generation")
    else:
        check(not any(home.glob("*.json")) and not any((home/"blocks").glob("*/*.json.gz")),
              "Cannot mix existing batches from another memory configuration")
    backend = prepare(tag, arm, n, record, replay)
    stage_vocabulary(backend)
    if not file.exists():
        write(file, signature)
    log("staged_vocabulary", arm=arm, n=n, kind=kind, identity=sha(file))
    return backend


def run(budgets, mode, arm):
    with patch.object(decoder, "prepare", staged_prepare):
        decoder.run(TAG, budgets, mode, arm)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("tag", choices=[TAG])
    cli.add_argument("--budget", type=int, nargs="+", choices=GRID, required=True)
    cli.add_argument("--mode", choices=["both", "primary", "replay"], default="both")
    cli.add_argument("--arm", choices=["both", "mixed", "cl"], default="both")
    args = cli.parse_args()
    run(args.budget, args.mode, args.arm)
