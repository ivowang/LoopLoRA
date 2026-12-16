"""Re-decode the two final models with the unmodified repository entry point."""

from argparse import ArgumentParser
import gzip
import json
import os
from pathlib import Path
from types import SimpleNamespace

from experiments.ouro_crg_full_sft.common import (
    CONTEXT, TASKS, digest, environment, log, read, sha, verify_model, write,
)
from .protocol import ARMS, CAPS, CONFIG, DEPTH, END, HERE, SEED, inputs, require


def generate(arm, destination):
    import torch
    from experiments.ouro_crg_full_sft.model import load, load_stage
    from looplora.run import EVAL_TOKENS, generate_batched

    verify_model()
    data = inputs("dev")
    model = Path(os.environ["E1_STORE"])/"final"/f"{arm}.safetensors"
    rec = read(Path(os.environ["E1_RUN"])/"train"/arm/f"{END:04}.json")
    require((rec["arm"], rec["step"], rec["model_sha256"]) == (arm, END, sha(model)),
            "Wrong final checkpoint")
    torch.manual_seed(SEED)
    backend = load(DEPTH)
    load_stage(backend, model)
    cfg = SimpleNamespace(max_new_tokens=0, max_length=CONTEXT, eval_cache_gib=0.,
                          eval_batch=CONFIG["eval_batch"], device="cuda")
    summary = dict(arm=arm, step=END, model_sha256=rec["model_sha256"], depth=DEPTH,
                   replay_sha256=sha(Path(__file__)), environment=environment(), tasks={})
    for name, records in data.items():
        require(EVAL_TOKENS[name] == CAPS[name] and len(records) == 256, "Evaluation settings")
        texts = generate_batched(backend, records, cfg, DEPTH, name)
        require(len(texts) == len(records), "Incomplete reference generation")
        ids = [row["id"] for row in records]
        summary["tasks"][name] = dict(count=len(texts), ids_sha256=digest(ids),
                                      predictions_sha256=digest(texts))
        # Keep text locally for investigating a discrepancy, publish only the
        # hashes if identical to the 5,120 answers already in the main archive.
        write(destination.parent/"references"/arm/f"{name}.json", texts)
        log("reference", arm=arm, task=name, count=len(texts))
    write(destination, summary)


def compare(root, audit, receipt):
    from .audit import code_check

    replay = read(receipt)
    arm = replay["arm"]
    require(arm in ARMS and replay["step"] == END and replay["depth"] == DEPTH and
            replay["model_sha256"] == audit["final_sha256"][arm] and
            replay["replay_sha256"] == sha(HERE/"replay.py"), f"Replay origin: {arm}")
    origin = read(root/"train"/arm/"config.json")
    code_check(replay["environment"], origin["environment"])
    expected = {}
    for name in TASKS:
        path = root/"dev"/arm/f"{END:04}"/f"{name}.jsonl.gz"
        with gzip.open(path, "rt", encoding="utf-8") as f:
            rows = [json.loads(line) for line in f]
        expected[name] = dict(count=len(rows), ids_sha256=digest([r["id"] for r in rows]),
                              predictions_sha256=digest([r["prediction"] for r in rows]))
        require(len(rows) == 256 and replay["tasks"][name] == expected[name],
                f"Native generation mismatch: {arm} {name}")
    require(expected == replay["tasks"], "Unexpected reference tasks")
    return arm


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("arm", choices=ARMS)
    cli.add_argument("destination", type=Path)
    args = cli.parse_args()
    generate(args.arm, args.destination)
