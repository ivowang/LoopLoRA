"""Launch the signed routing protocol without opening Inkling for receipt-only replays.

routes.py is part of each raw measurement's identity. Keep the acquisition
and verification code unchanged, and defer runtime acquisition as in evaluate.py.
"""

from argparse import ArgumentParser
from contextlib import ExitStack

from . import routes


def execute(pairs):
    state = None
    with ExitStack() as stack:
        for pair in pairs:
            if pair.model != "inkling":
                raise ValueError("Expert routing is only measured for Inkling.")
            # Serialize command entry while a pending switch is loading the runtime.
            path = routes.destination(pair)
            with routes.lease(path / "launch.lock") as own:
                if not own:
                    raise RuntimeError("Routing launch already active on this switch.")
                if state is None and not (path / "route.json").is_file():
                    be, _ = stack.enter_context(routes.worker.runtime(pair.model))
                    be.model.eval()
                    state = routes.worker.Checkpoints(be)
                # study holds the per-switch lease and verifies every existing receipt.
                routes.study(state, pair)
    routes.worker.log("verified", model="inkling", loaded_runtime=state is not None)


def main():
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("model", choices=("inkling",))
    cli.add_argument("pairs", nargs="+")
    args = cli.parse_args()
    keys = routes.cal.stages(args.model, args.pairs)
    execute(routes.op.Pair(args.model, b, i, i + 1) for b, i in keys)


if __name__ == "__main__":
    main()
