"""Read-only gradient repeatability diagnostic. No optimizer, step or additional trained model."""

from argparse import ArgumentParser
import hashlib
from pathlib import Path

import torch

from experiments.ouro_crg_full_sft.common import environment, log, read, sha, verify_model, write
from experiments.ouro_crg_full_sft.model import encoded, load
from looplora.training import AdapterBank, METHODS, _autocast, pack_examples, readout_losses
from .protocol import DEPTH, RANK, SEED, inputs, locations, plans, require
from .train import factors, hashes

# Batch 5 is where the two logs first differ. 301 is the actual next batch at
# the fixed checkpoint. 1 and 303 cover another short and a longer sequence.
BATCHES = (1, 5, 301, 303)
ANCHOR = 300


def gradient(bank, params, group, batch):
    bank.backend.model.zero_grad(set_to_none=True)
    packed = pack_examples(group, bank.backend.tokenizer.pad_token_id, "cuda")
    require(packed.ids.numel() == batch.padded and
            sum(len(x.target_ids) for x in group) == batch.tokens, "Token budget")
    with _autocast(bank, "cuda"):
        main, _ = readout_losses(bank.backend, packed, DEPTH, 0.)
    (main / batch.tokens).backward()
    require(len(params) == 96 and all(p.grad is not None for p in params), "Missing gradients")
    values = torch.cat([p.grad.detach().flatten() for p in params]).cpu()
    require(torch.isfinite(values).all(), "Nonfinite gradients")
    norm = torch.nn.utils.get_total_norm([p.grad for p in params], error_if_nonfinite=True)
    return dict(ce=main.item()/batch.tokens, norm=float(norm),
                sha256=hashlib.sha256(values.numpy().tobytes()).hexdigest()), values


def measure():
    verify_model()
    torch.cuda.set_per_process_memory_fraction(.25)
    torch.manual_seed(SEED)
    backend = load(DEPTH, training=True)
    backend.model.requires_grad_(False)
    bank = AdapterBank(backend, METHODS["lora"], DEPTH, 2.)
    rec, path, _ = locations("m1", ANCHOR)
    receipt = read(rec)
    require(sha(path) == receipt["sha256"], "Checkpoint mismatch")
    bank.restore(torch.load(path, map_location="cpu", weights_only=True))
    bank.start_task(RANK)
    backend.model.train()
    params = [p for p in backend.model.parameters() if p.requires_grad]
    frozen = [(p, p._version) for p in backend.model.parameters()]
    train = inputs("train")
    cpu_rng, gpu_rng = torch.get_rng_state(), torch.cuda.get_rng_state()
    info = dict(arm="m1", checkpoint=ANCHOR, source=receipt["sha256"], environment=environment(),
                deterministic=torch.are_deterministic_algorithms_enabled(),
                code=sha(Path(__file__)), optimizer_updates=0, batches=[])
    for pos in BATCHES:
        b = plans()["m1"][0][pos-1]
        group = encoded(backend.tokenizer, [train[b.task][i] for i in b.indices])
        trials = []
        for repeat in range(4):
            torch.set_rng_state(cpu_rng)
            torch.cuda.set_rng_state(gpu_rng)
            row, values = gradient(bank, params, group, b)
            if repeat == 0:
                first = values
            row.update(unequal=int((values != first).sum()),
                       relative_l2=float((values-first).double().norm()/first.double().norm()))
            trials.append(row)
        item = dict(position=pos, batch=b.identity, task=b.task, padded_width=b.padded//16,
                    unique=len({x["sha256"] for x in trials}), trials=trials)
        info["batches"].append(item)
        log("diagnostic", position=pos, different_gradients=item["unique"],
            ce=[t["ce"] for t in trials], norm=[t["norm"] for t in trials])
    require(all(p._version == v for p, v in frozen) and
            hashes(factors(bank)) == receipt["branches"] and sha(path) == info["source"],
            "Unexpected model change")
    return info


if __name__ == "__main__":
    cli = ArgumentParser()
    cli.add_argument("out", type=Path)
    cli.add_argument("--deterministic", action="store_true")
    args = cli.parse_args()
    if args.deterministic:
        torch.use_deterministic_algorithms(True)
    write(args.out, measure())
