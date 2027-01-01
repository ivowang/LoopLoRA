"""Matched depth-4 greedy decoding in an isolated workspace with six fixed reductions."""

import argparse
from contextlib import contextmanager
import fcntl
import os
from pathlib import Path

from .common import root, write, verified_corpus
from .decode_check import tensor_sha, installed
from .numeric_control import restrict
from .numeric_report import verify_events
from .records import DEV, PUBLIC, ARMS, read

ENDS = ("start", *(a + "-192" for a in ARMS))
EXTERNAL = (
    ("livecodebench_v6", "math500"),
    ("gsm8k", "humanevalplus", "mbppplus", "arc_challenge_test"),
    ("ifeval", "ifbench"),
    ("mmlu_pro", "aime2024", "aime2025"),
)
INTERNAL = (
    tuple(a + "-064" for a in ARMS),
    tuple(a + "-128" for a in ARMS),
    ENDS[1:3],
    ("start", *ENDS[3:]),
)


def jobs(shard):
    if shard not in range(4):
        raise ValueError("Unknown shard")
    return [(p, "external", k) for k in EXTERNAL[shard] for p in ENDS] + [
        (p, "dev", k) for p in INTERNAL[shard] for k in DEV
    ]


def validate_plan(plan):
    points = ("start", *(a + "-" + t for a in ARMS for t in ("064", "128", "192")))
    expected = {(p, "dev", k) for p in points for k in DEV}
    expected.update((p, "external", k) for p in ENDS for k in PUBLIC)
    seen = [x for v in plan.values() for x in v]
    if set(seen) != expected or len(seen) != len(expected):
        raise ValueError("Incomplete or overlapping panels")
    for shard, items in plan.items():
        for k in EXTERNAL[shard]:
            if [p for p, m, s in items if m == "external" and k == s] != list(ENDS):
                raise ValueError("Unpaired external evaluation")
        for k in DEV:
            if [p for p, m, s in items if m == "dev" and k == s] != list(INTERNAL[shard]):
                raise ValueError("Unpaired development evaluation")
    return len(seen)


def make_root(base):
    dest = base / "fixed-reduction"
    if dest.is_symlink():
        raise ValueError("Workspace must be separate")
    dest.mkdir(exist_ok=True)
    for name in ("runs", "corpus"):
        link = dest / name
        try:
            link.symlink_to(base / name, target_is_directory=True)
        except FileExistsError:
            pass
        if not link.is_symlink() or link.resolve(strict=True) != (base / name).resolve(strict=True):
            raise ValueError("Changed input link")
    for name in ("eval", "regrade", "engines", "cache"):
        path = dest / name
        if path.is_symlink() or any(p.is_symlink() for p in path.rglob("*")):
            raise ValueError("Refuse linked outputs")
    return dest


@contextmanager
def lease(dest, shard):
    if os.environ.get("CUDA_VISIBLE_DEVICES") != str(shard):
        raise ValueError("Use the designated GPU for this shard")
    with (dest / f"shard-{shard}.lock").open("a") as f:
        fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def run(shard):
    base = root().resolve()
    with lease(make_root(base), shard):
        try:
            draw(shard)
        finally:
            os.environ["PS_ROOT"] = str(base)


def draw(shard):
    from torch._inductor.runtime.triton_heuristics import CachingAutotuner
    from .decode import Decoder
    from .evaluate import ensure_weights, draw_one, parse
    from .policy import Policy
    from .train import checkpoint, read_state, fingerprint

    base = root().resolve()
    dest = make_root(base)
    envs = ("VLLM_CACHE_ROOT", "TRITON_CACHE_DIR", "TORCHINDUCTOR_CACHE_DIR")
    for k in envs:
        if not Path(os.environ[k]).resolve().is_relative_to(dest / "cache" / str(shard)):
            raise ValueError("Set private cache paths before invoking Python")
    receipt = dest / "engines" / f"{shard}.json"
    expected = read(base / "diagnostics" / "numeric" / "observe-g0-1.json")["events"]
    plan = {i: jobs(i) for i in range(4)}
    validate_plan(plan)
    for p, mode, suite in plan[shard]:
        if not (base / "eval" / p / "d4" / mode / suite / "generated.json").is_file():
            raise ValueError("Primary evaluation not yet generated")
        if (
            receipt.exists()
            or (dest / "eval" / p / "d4" / mode / suite / "generated.json").exists()
        ):
            raise FileExistsError("Only run each shard once in an empty workspace")
    os.environ["PS_ROOT"] = str(dest)
    verified_corpus()
    records = []
    with restrict(CachingAutotuner, expected, 0) as events:
        decoder = Decoder(depth=4, memory=0.72, parallel=64, window=4096)
        verify_events(events, expected, 0)
        policy = Policy(os.environ["BASE_MODEL"], warm=read_state(checkpoint("warm", 96)), seed=102)
        initial = {k: v.detach().clone() for k, v in policy.state_dict().items()}
        prior = None
        for p, mode, suite in plan[shard]:
            arm, t = parse(p, mode, 4)
            if p != prior:
                policy.restore(read_state(checkpoint(arm, t)) if t else initial)
                if (
                    t
                    and fingerprint(policy)
                    != read(base / "runs" / arm / "steps" / f"{t:03d}.json")["adapter"]
                ):
                    raise ValueError("Different adapter")
                decoder.update(policy)
                qkv = tensor_sha(policy.effective)
                prior = p
            if decoder.llm.apply_model(installed) != [qkv]:
                raise ValueError("Incorrect QKV before panel")
            draw_one(decoder, p, mode, 4, suite, ensure_weights(arm, t))
            path = Path("eval") / p / "d4" / mode / suite / "generated.json"
            generated = read(dest / path)
            if read(base / path)["settings"] != generated["settings"] or decoder.llm.apply_model(
                installed
            ) != [qkv]:
                raise ValueError("Panel or installed weights changed")
            records.append(dict(point=p, mode=mode, suite=suite, qkv=qkv, draw=generated["sha256"]))
    write(
        receipt,
        dict(shard=shard, device=os.environ["CUDA_VISIBLE_DEVICES"], events=events, panels=records),
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("shard", choices=range(4), type=int)
    run(**vars(ap.parse_args()))
