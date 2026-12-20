"""Rescore every dose in one engine per switch. Only publish a complete, checked switch."""

from argparse import ArgumentParser
from functools import partial
from importlib import import_module
from importlib.metadata import version
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

import torch

from looplora import deferred, run
from . import evaluate as ev, generate as gen, inputs as inp, updates as op

STUDY = "replication"
checker = import_module("experiments.inkling-fisher-ablation-seed11.retest")


def inventory(model):
    # Reuse the hashes, prompts, factor construction and scoring of the other two panels.
    return {
        **ev.conditions(model, "primary"),
        **ev.conditions(model, "gain"),
        **{k: v for k, v in gen.inventory(model).items() if k.startswith("repeat-")},
    }


def identity(pair, session):
    if len(session) != 32 or not all(c in "0123456789abcdef" for c in session):
        raise ValueError("Unknown engine session.")
    return gen.identity(pair) | dict(
        session=session,
        implementation=inp.sha(Path(__file__)),
        collapse=inp.sha(Path(checker.__file__)),
        verify=inp.sha(Path(checker.REPLAY.__file__)),
    )


def configuration(pair):
    cfg = inp.config(pair.model, pair.bench)
    fields = (
        *run.EVALUATOR_SETTINGS,
        "model",
        "method",
        "dtype",
        "max_length",
        "max_new_tokens",
        "train_depth",
        "rank",
    )
    return {k: getattr(cfg, k) for k in fields}


def validate(plan, projections):
    if set(plan) != set(projections) or any(
        len(x) != 64 or any(c not in "0123456789abcdef" for c in x) for x in projections.values()
    ):
        raise ValueError("Expected a weight fingerprint for every model state.")
    if projections["raw"] == projections["zero"] or any(
        projections[key] != projections["repeat-" + key] for key in ("zero", "raw")
    ):
        raise ValueError("Different endpoint weights on repetition.")


def check_fold(engine, pair, bank, n):
    collapsed = {name: checker.collapse(part, n) for name, part in bank.items()}
    verify = partial(checker.REPLAY.deployed, backbone=pair.model, weights=engine.weights, bank=collapsed)
    (fingerprint,) = engine.engine.apply_model(verify)
    return fingerprint


class Checked:
    """Check the projection slices independently before and after each pair of batches."""

    def __init__(self, engine, pair, names):
        self.config = engine.config
        self.tokenizer = engine.tokenizer
        self.engine = engine
        self.pair = pair
        self.names = list(names)
        self.projections = {}
        self.pending = None

    def restore(self, bank):
        if self.pending is not None or len(self.projections) >= len(self.names):
            raise ValueError("Incomplete or extra call to restore.")
        key = self.names[len(self.projections)]
        n = self.pair.i if key.removeprefix("repeat-") == "zero" else self.pair.k
        self.engine.restore(bank)
        self.pending = (key, bank, n, check_fold(self.engine, self.pair, bank, n))
        self.side = 0

    def predict_details(self, rows, depth, task):
        if self.pending is None or depth != self.pair.depth or task != self.pair.tasks[self.side]:
            raise ValueError("Mismatched settings or changed task order.")
        outputs = self.engine.predict_details(rows, depth, task)
        if self.side == 0:
            self.side = 1
        else:
            key, bank, n, before = self.pending
            if check_fold(self.engine, self.pair, bank, n) != before:
                raise ValueError("Q/V projections changed during generation.")
            self.projections[key] = before
            self.pending = None
        return outputs


def completed(pair, path):
    doc = inp.read(path / "proof" / "engine.json")
    meta = identity(pair, doc["engine"])
    specs = inventory(pair.model)
    validate(specs, doc["projections"])
    if (
        doc["order"] != list(specs)
        or doc["configuration"] != configuration(pair)
        or doc["version"] != version("vllm")
        or doc["physical_gpu"] not in range(4)
        or doc["torch"] != str(torch.__version__)
        or not doc["device"]
    ):
        raise ValueError("Different replay plan.")
    for key, spec in specs.items():
        file = path / f"{key}.json"
        if not ev.saved(file, ev.marker(meta, key)):
            raise ValueError("Partial replay cannot be mixed with a different process.")
        rec = inp.read(file)
        reference = inp.read(ev.directory(pair) / (key.removeprefix("repeat-") + ".json"))
        if (
            not rec.get("predictions")
            or not rec.get("rows")
            or rec["spec"] != list(spec)
            or not rec["factors"]
            or rec["factors"] != reference["factors"]
            or set(rec["tasks"]) != set(pair.tasks)
            or rec["version"] != doc["version"]
            or not rec["seconds"] > 0
        ):
            raise ValueError("Invalid replay result or a different forced state.")
    return doc


def main(model, pairs):
    engine = None
    session = uuid4().hex
    plan = inventory(model)
    for bench, i in ev.stages(model, pairs):
        pair = op.Pair(model, bench, i, i + 1)
        path = ev.directory(pair, STUDY)
        lease = ev.directory(pair, STUDY + "-leases")
        with ev.lease(lease) as claimed:
            if not claimed:
                raise RuntimeError("Switch being replayed by another worker.")
            if path.exists():
                completed(pair, path)
                continue
            if engine is None:
                engine = deferred._vllm_backend(inp.config(model, bench), pair.depth, len(pair.order))
                torch.set_num_threads(1)
            path.parent.mkdir(exist_ok=True, parents=True)
            with TemporaryDirectory(dir=lease, prefix=f"pass-{i:02}-") as temp:
                stage = Path(temp)
                wrapper = Checked(engine, pair, plan)
                gen.generate(wrapper, pair, plan, stage, identity(pair, session))
                validate(plan, wrapper.projections)
                if list(wrapper.projections) != list(plan) or wrapper.pending is not None:
                    raise ValueError("Model states were applied out of order.")
                proof = dict(
                    engine=session,
                    order=list(plan),
                    projections=wrapper.projections,
                    version=version("vllm"),
                    torch=str(torch.__version__),
                    configuration=configuration(pair),
                    physical_gpu=int(os.environ["LOOPLORA_PHYSICAL_GPU"]),
                    device=torch.cuda.get_device_name(0),
                )
                (stage / "proof").mkdir()
                run.write_json(stage / "proof" / "engine.json", proof)
                completed(pair, stage)
                stage.rename(path)
            ev.worker.log("replay_complete", m=model, b=bench, i=i, n=len(plan), engine=session)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=inp.MODELS)
    parser.add_argument("pairs", nargs="*")
    args = parser.parse_args()
    main(args.model, args.pairs)
