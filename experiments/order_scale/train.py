"""Matched schedules on the frozen pilot corpus. Run each fork with the full AdamW state."""

import argparse
from contextlib import contextmanager
import fcntl
import os
from pathlib import Path
import time

import torch

from experiments.posttraining.common import (
    digest,
    root,
    manifest,
    sha,
    subset,
    verified_corpus,
    write,
)
from experiments.posttraining.decode import Decoder
from experiments.posttraining.decode_check import tensor_sha, installed
from experiments.posttraining.numeric_control import restrict
from experiments.posttraining.numeric_report import verify_events
from experiments.posttraining.policy import DOMAINS, Policy
from experiments.posttraining.records import read
from experiments.posttraining.train import (
    checkpoint,
    displacement,
    dump_state,
    fingerprint,
    read_state,
    roll,
    timings,
    update,
)
from .design import (
    Run,
    batches,
    prompt_order,
    path,
    spec,
    sampling,
    timeline,
    step_owner,
    fork_at,
)


def code():
    pkg = Path(__file__).parent
    pilot = pkg.parent / "posttraining"
    return digest(
        [
            sha(p)
            for p in (
                pkg.parent / "peft_replication" / "ouro.py",
                pkg / "design.py",
                pkg / "train.py",
                *(
                    pilot / f
                    for f in (
                        "train.py",
                        "policy.py",
                        "decode.py",
                        "numeric_control.py",
                    )
                ),
            )
        ]
    )


def reference_events():
    return read(root() / "diagnostics" / "numeric" / "observe-g0-1.json")["events"]


@contextmanager
def engine(depth=4, train=True):
    """Explicitly use the pilot's validated 1024 reduction layout."""
    from torch._inductor.runtime.triton_heuristics import CachingAutotuner

    if os.environ.get("CUDA_VISIBLE_DEVICES") not in ("0", "1", "2", "3"):
        raise ValueError("Expected one approved physical device")
    conf = {} if train else dict(memory=0.72, parallel=64, window=4096)
    ref = reference_events()
    with restrict(CachingAutotuner, ref, 0) as ev:
        from experiments.posttraining.numeric_probe import info

        choose = CachingAutotuner.autotune_to_one_config
        tuners = []

        def record(tuner, *args, **kwargs):
            ret = choose(tuner, *args, **kwargs)
            tuners.append(tuner)
            return ret

        def live():
            verify_events(ev, ref, 0)
            for tuner, receipt in zip(tuners, ev, strict=True):
                if len(tuner.launchers) != 1 or any(
                    receipt[k] != x for k, x in info(tuner).items()
                ):
                    raise ValueError("Reduction configuration changed")
            return digest(ev)

        CachingAutotuner.autotune_to_one_config = record
        try:
            dec = Decoder(depth=depth, **conf)
            dec.selected_reductions = live
            live()
            yield dec, ev
        finally:
            CachingAutotuner.autotune_to_one_config = choose


class token_stream:
    """Only the request RNG is changed. The engine's own init seed stays fixed."""

    def __init__(self, seed, decoder):
        self.stream = sampling(seed)
        self.decoder = decoder

    @property
    def tok(self):
        return self.decoder.tok

    def update(self, policy):
        return self.decoder.update(policy)

    def generate(self, prompts, split, **kwargs):
        if split != "rl" or kwargs != dict(group=8, limit=1024, temp=1.0, logps=True):
            raise ValueError("Unregistered RL sampling protocol")
        return self.decoder.generate(prompts, self.stream, **kwargs)


def warm_path():
    warm = checkpoint("warm", 96)
    if sha(warm) != read(warm.parent / "complete.json")["checkpoint"]:
        raise ValueError("Warm checkpoint changed")
    return warm


def signature(run, receipt, order, initial):
    return dict(
        arm=run.key,
        settings=spec(run),
        steps=run.steps,
        shared=run.shared,
        parent=run.parent.key if run.parent else None,
        corpus=digest(manifest()),
        model=receipt["base_weights"],
        verifier=receipt["verifier"],
        order=digest(order),
        warm=sha(warm_path()),
        initial=initial,
        code=code(),
    )


def check_state(state, cfg, step):
    if state["signature"] != cfg or state["step"] != step:
        raise ValueError("Optimizer checkpoint belongs to another configuration")
    moments = state["optimizer"]["state"]
    if len(moments) != 2 or set(state["adapter"]) != {"a", "b"}:
        raise ValueError("Incomplete state")
    for item, param in zip(moments.values(), state["adapter"].values(), strict=True):
        if float(item["step"]) != step or not torch.isfinite(param).all():
            raise ValueError("Missing or invalid update")
        for k in ("exp_avg", "exp_avg_sq"):
            if item[k].shape != param.shape or not torch.isfinite(item[k]).all():
                raise ValueError("Bad optimizer tensor")


def restore(state, policy, opt):
    policy.restore(state["adapter"])
    opt.load_state_dict(state["optimizer"])


def read_journal(run, n):
    return [read(path(run, i)) for i in range(1, n + 1)]


def verify_rows(run, rows, order):
    for i, (row, batch) in enumerate(zip(rows, order, strict=True), 1):
        if (
            row["step"] != i
            or row["arm"] != step_owner(run, i).key
            or row["prompts"] != batch
        ):
            raise ValueError("Schedule or identity changed")


def shared_prefix(run, saved, cfg, order):
    parent = saved["signature"]
    if parent["arm"] != run.parent.key or any(
        parent[k] != cfg[k]
        for k in ("settings", "warm", "initial", "corpus", "model", "verifier", "code")
    ):
        raise ValueError("Fork mismatch")
    check_state(saved, parent, run.shared)
    rows = read_journal(run, run.shared)
    if saved["ledger"] != digest(rows):
        raise ValueError("Modified upstream journal")
    verify_rows(run, rows, order[: run.shared])
    return rows


def verify_engine(proof, cfg, rows):
    if (
        proof["settings"] != digest(cfg)
        or proof["session"] != rows[-1]["session"]
        or proof["steps"] != digest(rows)
        or proof["device"] not in ("0", "1", "2", "3")
        or not all(x.get("verified_at_exit") is True for x in proof["events"])
    ):
        raise ValueError("Missing sampling process verification")
    verify_events(proof["events"], reference_events(), 0)


def restart_name(run, step):
    return "pending.pt" if run.rl and step == run.steps else "latest.pt"


def require_sealed(run):
    folder = run.folder
    end = read(folder / "complete.json")
    cfg = read(folder / "config.json")
    rows = read_journal(run, run.steps)
    if (
        cfg != end["signature"]
        or digest(rows) != end["steps"]
        or sha(folder / "latest.pt") != end["restart"]
    ):
        raise ValueError("Bad completion proof")
    for t in timeline(run):
        if sha(path(run, t, "checkpoint")) != rows[t - 1]["checkpoint"]:
            raise ValueError("Changed snapshot")
    if rows[-1]["adapter"] != end["adapter"]:
        raise ValueError("Changed final state")
    if run.rl:
        if end["engine"] != sha(folder / "engine.json"):
            raise ValueError("Missing engine evidence")
        verify_engine(read(folder / "engine.json"), cfg, rows)
    return end


def load_progress(run, cfg, order, policy, opt):
    """Uncommitted files from an interrupted step never count as a completed update."""
    last = run.folder / "latest.pt"
    if last.exists():
        saved = read_state(last)
        t = saved["step"]
        if not run.shared <= t <= run.steps:
            raise ValueError("Invalid restart step")
        check_state(saved, cfg, t)
        rows = read_journal(run, t)
        verify_rows(run, rows, order[:t])
        if digest(rows) != saved["ledger"]:
            raise ValueError("Unexpected history")
    elif run.parent:
        t = run.shared
        if not (run.parent.folder / "complete.json").is_file():
            raise ValueError("Seal the parent before starting its branch")
        parent = require_sealed(run.parent)
        ref = path(run, t, "branch")
        if parent["branches"][str(t)] != sha(ref):
            raise ValueError("Mismatched parent restart file")
        saved = read_state(ref)
        if saved["signature"] != parent["signature"]:
            raise ValueError("Different parent")
        rows = shared_prefix(run, saved, cfg, order)
    else:
        return []
    restore(saved, policy, opt)
    if fingerprint(policy) != rows[-1]["adapter"]:
        raise ValueError("Adapter does not match resumed step")
    return rows


def save_state(policy, opt, cfg, rows):
    return dict(
        signature=cfg,
        step=len(rows),
        adapter=policy.state_dict(),
        optimizer=opt.state_dict(),
        ledger=digest(rows),
    )


def optimizer(policy, conf):
    return torch.optim.AdamW(
        policy.parameters(),
        lr=conf["lr"],
        betas=tuple(conf["betas"]),
        eps=conf["eps"],
        weight_decay=conf["wd"],
        fused=True,
    )


def execute(run, decoder, receipt, corpus):
    folder = run.folder
    steps = batches(run, corpus)
    order = prompt_order(steps)
    conf = spec(run)
    policy = Policy(
        os.environ["BASE_MODEL"],
        warm=read_state(warm_path()),
        seed=conf["adapter_seed"],
    )
    cfg = signature(run, receipt, order, fingerprint(policy))
    config = folder / "config.json"
    if config.is_file() and read(config) != cfg:
        raise ValueError("Different prior configuration")
    write(config, cfg)
    opt = optimizer(policy, conf)
    rows = load_progress(run, cfg, order, policy, opt)
    if (folder / "complete.json").is_file():
        if len(rows) != run.steps or read(folder / "complete.json")["steps"] != digest(
            rows
        ):
            raise ValueError("Inconsistent sealed run")
        return
    session = dict(
        settings=digest(cfg),
        device=os.environ["CUDA_VISIBLE_DEVICES"],
        start=len(rows) + 1,
        time_ns=time.time_ns(),
        choices=decoder.selected_reductions() if run.rl else None,
    )
    session_id = digest(session)
    if len(rows) < run.steps:
        write(folder / "sessions" / (session_id + ".json"), session)
    source = token_stream(run.seed, decoder) if run.rl else None
    marks = timeline(run)
    forks = fork_at(run)
    print("launch", run.key, len(rows), run.steps, cfg["initial"][:12], flush=True)
    for step in range(len(rows) + 1, len(steps) + 1):
        tick = timings()
        torch.cuda.reset_peak_memory_stats()
        prompts = steps[step - 1]
        lr = conf["lr"] * min(1.0, step / conf["warmup"])
        opt.param_groups[0]["lr"] = lr
        row = dict(
            arm=run.key,
            step=step,
            session=session_id,
            lr=lr,
            prompts=[x["uid"] for x in prompts],
            counts={d: sum(r["domain"] == d for r in prompts) for d in DOMAINS},
        )
        if run.rl:
            data, info = roll(
                policy, source, prompts, path(run, step, "replies"), conf["limit"]
            )
            row.update(info)
            row["choices"] = decoder.selected_reductions()
            if row["choices"] != session["choices"]:
                raise ValueError("Changed reduction selection")
            if step == run.shared + 1 or step in marks:
                # Decoder sampled from the pre-update policy that generated the trajectory.
                if decoder.llm.apply_model(installed) != [tensor_sha(policy.effective)]:
                    raise ValueError("Generation used incorrect weights")
        else:
            data = prompts
        start = timings()
        row.update(
            update(
                policy,
                opt,
                data,
                run.rl,
                conf["cap"],
                conf["kl"],
                conf["clip"],
                conf["max_norm"],
            )
        )
        row.update(
            learn_s=timings() - start,
            peak_gib=torch.cuda.max_memory_allocated() / 1024**3,
        )
        if step in (1, 2, 4, 8) or not step % 16:
            row.update(displacement(policy))
        if any(int(opt.state[p]["step"]) != step for p in policy.parameters()):
            raise ValueError("Unexpected optimizer step")
        row["adapter"] = fingerprint(policy)
        if step in marks:
            snap = path(run, step, "checkpoint")
            dump_state(snap, policy.state_dict())
            row.update(checkpoint=sha(snap), qkv=tensor_sha(policy.effective))
        row.update(step_s=timings() - tick, timestamp=time.time())
        write(path(run, step), row)
        rows.append(row)
        state = save_state(policy, opt, cfg, rows)
        if step in forks:
            dump_state(path(run, step, "branch"), state)
        dump_state(folder / restart_name(run, step), state)
        print(
            "step",
            run.key,
            step,
            round(row["step_s"], 2),
            row["tokens"],
            round(row["loss"], 5),
            round(row["grad"], 5),
            row.get("reward", "-"),
            flush=True,
        )
    verify_rows(run, rows, order)
    return cfg, rows, session_id


def seal(run, results, events=None):
    cfg, rows, session_id = results
    folder = run.folder
    check = folder / "engine.json"
    if run.rl:
        if session_id == rows[-1]["session"]:
            proof = dict(
                events=events,
                device=os.environ["CUDA_VISIBLE_DEVICES"],
                settings=digest(cfg),
                session=session_id,
                steps=digest(rows),
            )
            verify_engine(proof, cfg, rows)
            write(check, proof)
            os.replace(folder / "pending.pt", folder / "latest.pt")
        else:
            # Restart between committing a validated final state and its completion marker.
            verify_engine(read(check), cfg, rows)
    write(
        folder / "complete.json",
        dict(
            signature=cfg,
            steps=digest(rows),
            adapter=rows[-1]["adapter"],
            engine=sha(check) if run.rl else None,
            restart=sha(folder / "latest.pt"),
            branches={
                str(i): sha(path(run, i, "branch")) for i in sorted(fork_at(run))
            },
        ),
    )
    print("sealed", run.key, run.steps, run.steps - run.shared, flush=True)


def run_one(run):
    import torch.distributed as dist

    if os.environ.get("CUDA_VISIBLE_DEVICES") not in ("0", "1", "2", "3"):
        raise ValueError("One GPU among 0–3 required")
    run.folder.mkdir(parents=True, exist_ok=True)
    receipt = verified_corpus()
    corpus = subset("train")
    with (run.folder / "training.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        end = run.folder / "complete.json"
        if end.exists():
            prior = require_sealed(run)["signature"]
            if prior != signature(
                run, receipt, prompt_order(batches(run, corpus)), prior["initial"]
            ):
                raise ValueError("Inconsistent run")
            print("sealed", run.key, "unchanged", flush=True)
            return
        if run.rl:
            with engine() as (dec, events):
                results = execute(run, dec, receipt, corpus)
            seal(run, results, events)
        else:
            seal(run, execute(run, None, receipt, corpus))
    if dist.is_initialized():
        dist.destroy_process_group()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    run_one(Run.parse(ap.parse_args().run))
