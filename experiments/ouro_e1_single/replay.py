"""Independently re-decode a saved endpoint through the repository generation path."""

from argparse import ArgumentParser
from types import SimpleNamespace

from experiments.ouro_crg_full_sft.common import (
    CONTEXT, digest, environment, log, read, sha, verify_model, write,
)
from .protocol import ARMS, CAPS, CONFIG, DEPTH, END, SEED, identity, inputs, locations, require, root


def generate(arm):
    import torch
    from experiments.ouro_crg_full_sft.model import load, load_stage
    from looplora.run import EVAL_TOKENS, generate_batched

    verify_model()
    env = environment()
    receipt, model, _ = locations(arm, END)
    entry = read(receipt)
    require((entry["arm"], entry["step"], entry["model_sha256"]) == (arm, END, sha(model)),
            "Wrong endpoint")
    torch.manual_seed(SEED)
    backend = load(DEPTH)
    load_stage(backend, model)
    cfg = SimpleNamespace(max_new_tokens=0, max_length=CONTEXT, eval_cache_gib=0.,
                          eval_batch=CONFIG["eval_batch"], device="cuda")
    summary = dict(arm=arm, step=END, model_sha256=entry["model_sha256"], depth=DEPTH,
                   version=identity(env, "replay"), environment=env, tasks={})
    dest = root()/"reference"/arm
    for task, rows in inputs("dev").items():
        require(EVAL_TOKENS[task] == CAPS[task] and len(rows) == 256, "Task or cap mismatch")
        texts = generate_batched(backend, rows, cfg, DEPTH, task)
        ids = [r["id"] for r in rows]
        require(len(texts) == 256, "Incomplete generation")
        proof = dict(count=len(texts), ids_sha256=digest(ids), texts_sha256=digest(texts))
        write(dest/f"{task}.json", dict(ids=ids, texts=texts))
        summary["tasks"][task] = proof
        log("reference", arm=arm, step=END, task=task, **proof)
    write(dest/"done.json", summary)


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("arm", choices=ARMS)
    generate(cli.parse_args().arm)
