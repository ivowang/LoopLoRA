"""Complete the greedy generation panel at the exact three interior NLL-grid settings."""

from argparse import ArgumentParser
from pathlib import Path

import torch

from looplora import deferred
from . import evaluate as ev
from . import generate as gen
from . import inputs as inp
from . import updates as op

STUDY = "score_grid"


def inventory(model):
    original = ev.conditions(model, "primary")
    return {"zero": original["zero"], **ev.conditions(model, "gain"), "raw": original["raw"]}


def identity(pair):
    return gen.identity(pair) | {"score_grid": inp.sha(Path(__file__))}


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=inp.MODELS)
    parser.add_argument("pairs", nargs="*")
    args = parser.parse_args()
    engine = None
    for bench, i in ev.stages(args.model, args.pairs):
        pair = op.Pair(args.model, bench, i, i + 1)
        path = ev.directory(pair, STUDY)
        with ev.lease(path) as claimed:
            if not claimed:
                continue
            meta = identity(pair)
            todo = {
                name: spec
                for name, spec in inventory(args.model).items()
                if not ev.saved(path / f"{name}.json", ev.marker(meta, name))
            }
            if not todo:
                continue
            if engine is None:
                engine = deferred._vllm_backend(inp.config(args.model, bench), pair.depth, len(pair.order))
                torch.set_num_threads(1)
            gen.generate(engine, pair, todo, path, meta)
            ev.worker.log(
                "grid_complete", model=args.model, bench=bench, i=i, conditions=len(inventory(args.model))
            )


if __name__ == "__main__":
    main()
