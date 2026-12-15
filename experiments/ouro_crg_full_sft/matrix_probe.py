"""Single-position teacher-forced EOS diagnostic, separate from the greedy study."""

import argparse
import gzip
import json
from pathlib import Path

import torch

from looplora.training import prompt_ids
from .analysis import SEEDS
from .audit import CAPS, require, split
from .common import (CONTEXT, DEPTHS, atomic, digest, environment, log, read, rows, run_dir, sha,
                     stage_file, training_identity, verify_data, verify_model, weights)
from .model import load, load_stage

TASK = "rotate_matrix"


def prefixes(tok, data):
    newline = tok.encode("\n", add_special_tokens=False)
    require(newline == [198] and tok.eos_token_id == 0, "Unexpected newline or EOS")
    inputs = []
    for rec in data:
        text, sep, rest = rec["target"].partition("\n")
        answer = tok.encode(rec["target"], add_special_tokens=False)
        row = tok.encode(text, add_special_tokens=False)
        require(sep == "\n" and rest and row and answer[:len(row)+1] == row + newline,
                "First row does not align with a real reference token boundary")
        prefix = prompt_ids(tok, rec["prompt"], CONTEXT-CAPS[TASK])
        inputs.append(prefix + row)
    return inputs


@torch.inference_mode()
def collect(backend, depth, inputs):
    scores = []
    for start in range(0, len(inputs), 16):
        batch = inputs[start:start+16]
        width = max(map(len, batch))
        pads = backend.tokenizer.pad_token_id
        ids = torch.tensor([x+[pads]*(width-len(x)) for x in batch], device="cuda")
        lengths = torch.tensor(list(map(len, batch)), device="cuda")
        mask = (torch.arange(width, device="cuda")[None, :] < lengths[:, None]).long()
        last = (torch.arange(len(batch), device="cuda"), lengths-1)
        hidden = backend.hidden(ids, mask, depth)
        logits = backend.project(hidden)[last].float()
        if not start:
            ref = backend.model(input_ids=ids, attention_mask=mask, use_cache=False,
                                exit_at_step=depth-1).logits[last].float()
            torch.testing.assert_close(logits, ref, rtol=0, atol=0)
        if not torch.isfinite(logits).all():
            raise FloatingPointError("Nonfinite first-row logits")
        probs = logits.softmax(-1)
        keep = torch.stack((probs[:, 0], probs[:, 198], logits[:, 0]-logits[:, 198]), dim=1).tolist()
        for (eos, newline, margin), token in zip(keep, logits.argmax(-1).tolist(), strict=True):
            scores.append(dict(p_eos=eos, p_newline=newline, eos_minus_newline=margin, argmax=token))
    return scores


def probe(root, seed):
    verify_model()
    verify_data(root)
    env = environment()
    data = rows(root, TASK, "test")
    require(digest([r["id"] for r in data]) == split(TASK, "test")["ids_sha256"], "Test IDs changed")
    payload = dict(seed=seed, task=TASK, environment=env, eos=0, newline=198, by_depth={})
    for d in DEPTHS:
        folder = run_dir(root, seed, d)
        config = read(folder/"config.json")
        require(config["depth"] == d and config["seed"] == seed and
                training_identity(config["environment"]) == training_identity(env), "Wrong probe model")
        backend = load(d)
        inputs = prefixes(backend.tokenizer, data)
        require(payload.setdefault("prefixes_sha256", digest(inputs)) == digest(inputs), "Prefix drift")
        points = {}
        for k in (8, 9, 10):
            checkpoint = weights(root, seed, d, k)
            receipt = read(stage_file(folder, k))
            require((receipt["depth"], receipt["stage"], receipt["seed"], receipt["sha256"]) ==
                    (d, k, seed, sha(checkpoint)), "Wrong probe weights")
            load_stage(backend, checkpoint)
            raw = collect(backend, d, inputs)
            details = [dict(id=x["id"], **y) for x, y in zip(data, raw, strict=True)]
            points[k] = dict(sha256=receipt["sha256"], rows=details)
            log("first_row", seed=seed, depth=d, stage=k, examples=len(details),
                eos_argmax=sum(x["argmax"] == 0 for x in details))
        payload["by_depth"][d] = points
        del backend
        torch.cuda.empty_cache()
    out = root/f"seed{seed}"/"first-row.json.gz"
    with atomic(out) as tmp:
        with tmp.open("wb") as stream, gzip.GzipFile(filename="", fileobj=stream, mode="wb", mtime=0) as fp:
            fp.write(json.dumps(payload, allow_nan=False, sort_keys=True, separators=(",", ":")).encode())
    log("first_row_done", seed=seed, sha256=sha(out))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("--seed", type=int, choices=SEEDS, required=True)
    args = cli.parse_args()
    probe(args.root, args.seed)
