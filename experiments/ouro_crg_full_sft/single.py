"""Additional CRG depth one. Reuse the original loader, training, and evaluation routines."""

import argparse
from pathlib import Path

from .analysis import SEEDS
from .common import STAGES, environment, log, read, sha, verify_data, verify_model, write


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("action", choices=("check", "gradient", "parity", "train", "eval", "weights"))
    cli.add_argument("--seed", type=int, choices=SEEDS, default=11)
    cli.add_argument("--resume-dir", type=Path)
    cli.add_argument("--stages", type=int, nargs="+", choices=STAGES, default=list(STAGES))
    args = cli.parse_args()
    action, root, seed = args.action, args.root, args.seed
    if action in ("train", "weights", "gradient") and not args.resume_dir:
        cli.error("--resume-dir is required for " + action)
    folder = root/"preflight"
    if action == "check":
        from .check import probe
        write(folder/"d1.json", probe(root, 1))
    elif action == "gradient":
        from .verify_gradients import verify
        verify(root, 1, args.resume_dir)
    elif action == "parity":
        from .parity import check
        check(root, 1)
    elif action == "weights":
        from .checkpoints import verify
        verify(root, seed, args.resume_dir, depths=(1,), name="checkpoints-d1.json")
    else:
        from .audit import require
        from .common import HERE, MANIFEST_SHA, SNAPSHOT_SHA, WEIGHT_SHA
        from .verify_pilot import controls
        verify_data(root)
        verify_model()
        controls(folder, 1, dict(archive=MANIFEST_SHA, weights=WEIGHT_SHA, model_code=SNAPSHOT_SHA))
        choice = root/"selection.json"
        require(sha(choice) == sha(HERE/"preflight/selection.json") and read(choice)["lr"] == 5e-6,
                "Expected the published development lock")
        if action == "train":
            from .train import formal_run
            formal_run(root, 1, seed, args.resume_dir)
        else:
            from .evaluate import next_ready
            env = environment()
            while next_ready(root, seed, (1,), args.stages, env):
                pass
    log("single_complete", action=action, seed=seed)


if __name__ == "__main__":
    main()
