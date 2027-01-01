"""Controlled fresh-engine passes. Use the primary evaluation path, separate raw outputs and full QKV checks."""

import argparse
from contextlib import contextmanager
import os

from .common import root, write
from .decode_check import installed, tensor_sha
from .records import DEV, read, panel_scores, uncompress
from .replication import compare


def order(part, direction):
    if part not in ("early", "end") or direction not in ("forward", "reverse"):
        raise ValueError("Unknown probe")
    if part == "end":
        points = ["seq-rl-192", "mixed-rl-192"]
    else:
        points = [
            f"{a}-{obj}-{k:03d}"
            for obj, ks in (("rl", (128, 64)), ("sft", (192, 128, 64)))
            for k in ks
            for a in ("seq", "mixed")
        ] + ["start"]
    return points if direction == "forward" else points[::-1]


@contextmanager
def workspace(part, direction):
    order(part, direction)
    base = root().resolve()
    dest = base / f"paired-{part}-{direction}"
    if dest.is_symlink():
        raise ValueError("Invalid output")
    dest.mkdir(exist_ok=True)
    for key in ("runs", "corpus"):
        link = dest / key
        if not link.exists():
            link.symlink_to(base / key, target_is_directory=True)
        if not link.is_symlink() or link.resolve(strict=True) != (base / key).resolve(strict=True):
            raise ValueError("Invalid input")
    if (dest / "eval").is_symlink() or any(p.is_symlink() for p in (dest / "eval").rglob("*")):
        raise ValueError("Invalid evaluation root")
    old = os.environ["PS_ROOT"]
    try:
        os.environ["PS_ROOT"] = str(dest)
        yield dest
    finally:
        os.environ["PS_ROOT"] = old


def comparisons(original, labels, draws, scores):
    return dict(**compare(original, labels, draws, scores), success=sum(int(x["score"]) for x in scores))


def inspect(base, point, suite):
    path = base / "eval" / point / "d4" / "dev" / suite
    labels, totals = panel_scores(path)
    return (
        read(path / "generated.json")["settings"],
        uncompress(path / "generations.json.gz"),
        labels,
        totals,
    )


def compare_panel(base, other, point, suite):
    cfg, a, x, _ = inspect(base, point, suite)
    cfg2, b, y, u = inspect(other, point, suite)
    if cfg != cfg2:
        raise ValueError("Evaluation settings differ")
    return dict(
        point=point,
        suite=suite,
        **comparisons(a, x, b, y),
        tokens=u["tokens"],
        seconds=u["generate_s"],
        judge_s=u["judge_s"],
        draw_sha=u["draw_sha"],
        score_sha=u["score_sha"],
    )


def run(part, direction):
    import torch
    from .common import verified_corpus
    from .decode import Decoder
    from .evaluate import ensure_weights, parse, draw_one, grade_one
    from .train import checkpoint, read_state, fingerprint
    from .policy import Policy

    points = order(part, direction)
    verified_corpus()
    base = root().resolve()
    with workspace(part, direction) as folder:
        if (folder / "eval").exists():
            raise FileExistsError("Use a fresh directory for each process")
        decoder = Decoder(depth=4, memory=0.72, parallel=64, window=4096)
        policy = Policy(os.environ["BASE_MODEL"], warm=read_state(checkpoint("warm", 96)), seed=102)
        initial = {k: v.detach().clone() for k, v in policy.state_dict().items()}
        for j, p in enumerate(points):
            arm, step = parse(p, "dev", 4)
            weights = ensure_weights(arm, step)
            policy.restore(read_state(checkpoint(arm, step)) if step else initial)
            if (
                step
                and fingerprint(policy)
                != read(base / "runs" / arm / "steps" / f"{step:03d}.json")["adapter"]
            ):
                raise ValueError("Wrong adapter")
            decoder.update(policy)
            expected = tensor_sha(policy.effective)
            if decoder.llm.apply_model(installed) != [expected]:
                raise ValueError("Weight mismatch")
            for k in DEV:
                draw_one(decoder, p, "dev", 4, k, weights)
                grade_one(decoder.tok, p, "dev", 4, k)
            if decoder.llm.apply_model(installed) != [expected]:
                raise ValueError("Unexpected weight change")
            panels = [compare_panel(base, folder, p, k) for k in DEV]
            meta = dict(
                part=part,
                direction=direction,
                position=j + 1,
                point=p,
                qkv=expected,
                fp32=torch.get_float32_matmul_precision(),
                blocks=decoder.llm.llm_engine.vllm_config.cache_config.num_gpu_blocks,
                physical_gpu=os.environ["CUDA_VISIBLE_DEVICES"],
            )
            write(folder / (p + ".json"), meta)
            print(
                p,
                "sha",
                expected[:10],
                "binary changes",
                [x["scores_changed"] for x in panels],
                flush=True,
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("part", choices=("early", "end"))
    p.add_argument("direction", choices=("forward", "reverse"))
    run(**vars(p.parse_args()))
