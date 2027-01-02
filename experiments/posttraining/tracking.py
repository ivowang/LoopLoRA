"""Publish only verified aggregate scalar series. Separate process and SwanLab environment."""

import argparse
import fcntl
import hashlib
import json
import math

from experiments.motivation_handoff.tracking_audit import (
    check_series,
    exports,
    path_for,
    remaining,
    uploaded,
)
from .common import digest, root, write

KEYS = {
    "learn": (
        "lr",
        "grad",
        "token_ce",
        "loss",
        "tokens",
        "inputs",
        "micro",
        "bf16_ratio",
        "raw_ratio",
        "changed_qv",
    ),
    "cost": (
        "step_s",
        "peak_gib",
        "reference_s",
        "forward_s",
        "backward_s",
        "optimizer_s",
        "sync_s",
        "generate_s",
        "judge_s",
        "learn_s",
    ),
    "rl": (
        "mixed",
        "all_wrong",
        "all_right",
        "reward",
        "truncation",
        "empty",
        "malformed",
        "sampled_entropy",
        "behavior_mae",
        "clipped",
        "kl",
    ),
}


def series(rows):
    stream = {}
    for i, r in enumerate(rows, 1):
        if r["step"] != i:
            raise ValueError("Non-contiguous training steps")
        values = {f"{g}/{k}": r[k] for g, keys in KEYS.items() for k in keys if k in r}
        for domain, n in r["counts"].items():
            if domain not in ("math", "code", "if"):
                raise ValueError("Unknown domain")
            values[f"{domain}/n"] = n
            for k, v in r.get("domains", {}).get(domain, {}).items():
                if k in ("mixed", "all_wrong", "all_right", "reward"):
                    values[f"{domain}/{k}"] = v
        if not all(type(v) in (int, float) and math.isfinite(v) for v in values.values()):
            raise ValueError("Non-finite or nonnumeric training value")
        stream[f"step-{i}"] = values
    return stream


def read(path):
    return json.loads(path.read_text())


def send(arm, verify):
    data = root() / "runs" / arm
    proof = read(data / "audit.json")
    cfg = read(data / "config.json")
    rows = [read(data / "steps" / f"{s:03d}.json") for s in range(1, cfg["steps"] + 1)]
    if digest(rows) != proof["trajectory"] or read(data / "complete.json")["signature"] != cfg:
        raise ValueError("Run not sealed")
    stream = series(rows)
    name = f"ouro-posttraining-101-{arm}"
    dest = root() / "swanlab" / arm
    publish(arm, verify, stream, name, cfg, dest, "ouro-continual-posttraining-101")


def publish(arm, verify, stream, name, cfg, dest, group):
    import swanlab

    signature = digest([name, cfg, stream])
    dest.mkdir(exist_ok=True, parents=True)
    with (dest / "lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        receipt = dest / "run.json"
        seen = {}
        if receipt.exists():
            prior = read(receipt)
            path = path_for(prior, name, signature)
            remote = swanlab.Api().run(path)
            if verify:
                count, points = check_series(remote, stream)
                write(
                    dest / "verified.json",
                    dict(
                        name=name,
                        project="loora",
                        run_id=prior["id"],
                        signature=signature,
                        steps=len(stream),
                        metrics=count,
                        scalars=points,
                        data=digest(stream),
                        state=remote.state,
                    ),
                )
                print(name, remote.state, count, points, flush=True)
                return
            if (dest / "complete.json").exists() and read(dest / "complete.json")["data"] == digest(
                stream
            ):
                print(name, "already uploaded", flush=True)
                return
            keys = sorted({k for row in stream.values() for k in row})
            seen = uploaded(stream, exports(remote, keys))
        if verify:
            raise ValueError("No private run receipt")
        settings = swanlab.Settings(
            interactive=False,
            terminal={"proxy_type": "none"},
            probe={
                k: False
                for k in ("hardware", "runtime", "requirements", "conda", "git", "swanlab", "monitor")
            },
            integration={"webhook": {"url": ""}},
        )
        rid = "looplora_" + hashlib.sha256(signature.encode()).hexdigest()[:20]
        run = swanlab.init(
            project="loora",
            group=group,
            experiment_name=name,
            mode="online",
            public=False,
            settings=settings,
            logdir=str(dest),
            id=rid,
            config=dict(arm=arm, signature=signature, **cfg["settings"]),
            on_online_error="raise",
            resume="allow",
        )
        try:
            row = dict(name=name, project="loora", signature=signature, id=run.id, url=str(run.url))
            path_for(row, name, signature)
            write(receipt, row)
            for key, values in remaining(stream, seen).items():
                run.log(values, step=int(key.rsplit("-", 1)[-1]))
        except BaseException:
            run.finish(state="aborted")
            raise
        run.finish(state="success")
        write(dest / "complete.json", dict(row, data=digest(stream)))
        print(name, len(stream), "logged", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("arm", choices=("warm", "seq-rl", "mixed-rl", "seq-sft", "mixed-sft"))
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    send(args.arm, args.verify)
