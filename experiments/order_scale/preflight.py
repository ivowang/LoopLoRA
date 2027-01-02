"""Synthetic two-update restart parity and online sampler checks. No task prompts."""

import argparse
import os
import tempfile
from pathlib import Path
import torch

from experiments.posttraining.common import write, digest, verified_corpus
from experiments.posttraining.decode import prompt_ids
from experiments.posttraining.train import (
    Policy,
    fingerprint,
    dump_state,
    read_state,
    update,
    roll,
)
from .train import (
    engine,
    token_stream,
    check_state,
    restore,
    save_state,
    optimizer,
    warm_path,
    code,
)
from .design import Run, spec, out


def verify(rl):
    run = Run(211, "rl" if rl else "sft", "MCI")
    cfg = spec(run)
    verified_corpus()

    def build():
        net = Policy(
            os.environ["BASE_MODEL"],
            warm=read_state(warm_path()),
            seed=cfg["adapter_seed"],
        )
        return net, optimizer(net, cfg)

    def step(pair, data):
        return update(
            *pair, data, rl, cfg["cap"], cfg["kl"], cfg["clip"], cfg["max_norm"]
        )

    def replay(pair, data, folder):
        net, opt = pair
        before = fingerprint(net)
        first = step(pair, data)
        saved = save_state(net, opt, cfg, [{}])
        dump_state(folder / "resume.pt", saved)
        intermediate = fingerprint(net)
        second = step(pair, data)
        final = fingerprint(net)
        del saved
        loaded = read_state(folder / "resume.pt")
        check_state(loaded, cfg, 1)
        nxt = build()
        restore(loaded, *nxt)
        if fingerprint(nxt[0]) != intermediate:
            raise ValueError("Changed parameters")
        repeated = step(nxt, data)
        same = all(
            torch.equal(x[k], y[k])
            for x, y in zip(opt.state.values(), nxt[1].state.values(), strict=True)
            for k in ("step", "exp_avg", "exp_avg_sq")
        )
        if (
            not same
            or final != fingerprint(nxt[0])
            or second["loss"] != repeated["loss"]
            or len(set((before, intermediate, final))) != 3
        ):
            raise ValueError("Optimizer resume mismatch")
        return dict(
            optimizer_equal=same,
            first_loss=first["loss"],
            second_loss=second["loss"],
            tokens=first["tokens"],
            after_resume=final,
            initial=before,
            behavior_mae=first.get("behavior_mae"),
        )

    receipt = dict(code=code(), gpu=os.environ["CUDA_VISIBLE_DEVICES"])
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        if rl:
            with engine() as (dec, ev):
                pair = build()
                rows = [
                    dict(
                        uid=f"synth-{i}",
                        p=prompt_ids(
                            dec.tok,
                            rf"Compute {i}+7. Give only the final result in \boxed{{}}.",
                        ),
                        domain="math",
                        truth={"gold": str(i + 7)},
                    )
                    for i in (2, 5)
                ]
                samples, meta = roll(
                    pair[0], token_stream(211, dec), rows, folder / "1.gz", 1024
                )
                again, _ = roll(
                    pair[0], token_stream(211, dec), rows, folder / "2.gz", 1024
                )
                alternate, _ = roll(
                    pair[0], token_stream(307, dec), rows, folder / "3.gz", 1024
                )
                if samples != again or [r["a"] for r in samples] == [
                    r["a"] for r in alternate
                ]:
                    raise ValueError("Unexpected RNG coupling")
                # Fix artificial advantages only for the optimizer parity test.
                for j, row in enumerate(samples):
                    row["adv"] = (-1.0) ** j
                receipt.update(
                    replay(pair, samples, folder),
                    identical_draws=len(samples),
                    reward=meta["reward"],
                )
                if receipt["behavior_mae"] >= 0.05:
                    raise ValueError("Large logp discrepancy")
            receipt.update(events=digest(ev), reductions=len(ev))
        else:
            examples = [dict(p=[3, 4, 5, 6], a=[i + 10, 9, 8, 2]) for i in range(12)]
            receipt.update(replay(build(), examples, folder))
    write(out() / "audits" / ("preflight-" + run.objective + ".json"), receipt)
    print(receipt, flush=True)
    if torch.distributed.is_initialized():
        torch.distributed.destroy_process_group()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("objective", choices=("sft", "rl"))
    verify(ap.parse_args().objective == "rl")
