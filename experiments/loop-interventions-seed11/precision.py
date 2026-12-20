"""Small CPU check of full-step KL with frozen Q/V endpoints and matched old questions."""

from argparse import ArgumentParser
from pathlib import Path
from time import monotonic

import numpy as np
import torch

from looplora import run
from . import evaluate as ev, inputs as inp, numerical as num, updates as op

COUNT = 4
TOKENS = 4096


def select(rows):
    if len(rows) < COUNT:
        raise ValueError("Short old-task panel.")
    return rows[:COUNT]


def masks(depth):
    if depth not in (3, 4):
        raise ValueError("Expected native deployment depth.")
    return {"all": (1,) * depth} | {
        f"t{j + 1}": tuple(int(i == j) for i in range(depth)) for j in range(depth)
    }


def endpoints(old, end, factors):
    if not old or not old.keys() == end.keys() == factors.keys():
        raise ValueError("Different Q/V projections.")
    start, folded, delta = {}, {}, {}
    for k, x in old.items():
        a, b = factors[k]
        if (
            x.dtype != torch.bfloat16
            or end[k].dtype != x.dtype
            or x.shape != end[k].shape
            or x.shape != (b.size(0), a.size(1))
            or a.dtype != torch.float64
            or b.dtype != torch.float64
        ):
            raise ValueError("Unexpected factor precision or shape.")
        start[k], folded[k] = x.float(), end[k].float()
        delta[k] = torch.addmm(x.double(), b, a).float()
    return start, folded, delta


def distance_check(before, after, reconstructed):
    x, y, z = [np.asarray(t, dtype=float) for t in (before, after, reconstructed)]
    if (
        x.ndim != 1
        or not len(x)
        or not np.array_equal(x, y)
        or x.shape != z.shape
        or not np.isfinite([x, y, z]).all()
        or np.any(x <= 0)
        or np.any(z <= 0)
    ):
        raise ValueError("Inconsistent endpoint distance records.")
    return float(np.max(np.abs(z / x - 1.0)))


def fingerprints(bank):
    return inp.digest({k: ev.worker.fingerprint(x) for k, x in bank.items()})


def identity(pair, ids, pairs, proof):
    names = (
        Path(__file__),
        Path(ev.__file__),
        Path(num.__file__),
        Path(inp.__file__),
        Path(op.__file__),
        Path(ev.worker.__file__),
    )
    return dict(
        pair=pair.signature(),
        inputs=inp.digest(pairs),
        ids=inp.ids_hash(ids),
        n=COUNT,
        budget=TOKENS,
        source=run.source_hash(),
        modules={p.name: inp.sha(p) for p in names},
        torch=str(torch.__version__),
        threads=torch.get_num_threads(),
        proof=proof,
        references={key: inp.sha(ev.directory(pair) / f"{key}.json") for key in ("zero", "raw")},
    )


def measure(be, plan, reference, original, current, depth):
    scores = {}
    for label, mask in masks(depth).items():
        with ev.switched(be, {0: original, 1: current}, mask):
            hidden = plan.hidden(be, depth)
        scores[label] = plan.metrics(be, reference, hidden)["kl"].tolist()
    return scores


@torch.inference_mode()
def cell(be, state, base, plan, pair):
    old = ev.fold(base, pair, pair.old)
    end = ev.fold(base, pair, pair.end)
    expected = []
    for k, key in (("zero", "change"), ("raw", "retained")):
        doc = inp.read(ev.directory(pair) / f"{k}.json")
        if doc["identity"] != ev.marker(ev.identity(pair, ev.__file__), k):
            raise ValueError("Deployment conditions changed.")
        expected.append(doc["folded"][key])
    reconstructed = ev.fold_energy(old, end, end)["retained"]
    drift = distance_check(*expected, reconstructed)
    x, y, z = endpoints(old, end, pair.delta)
    if x.keys() != state.targets.keys() or any(w.dtype != torch.float32 for w in state.targets.values()):
        raise ValueError("CPU FP32 reference not materialized.")
    ev.assign(state, x)
    if any(not torch.equal(x[k], w) for k, w in state.targets.items()):
        raise ValueError("Old Q/V state did not load.")
    observations = {}
    # The reference comes from the native, recomputing router in both cases.
    # freeze_selection independently replays that reference before yielding.
    with num.freeze_selection(be, plan, pair.depth) as reference:
        if pair.model == "inkling":
            observations["fixed"] = measure(be, plan, reference, x, z, pair.depth)
    for label, endpoint in (("rounded", y), ("delta", z)):
        observations[label] = measure(be, plan, reference, x, endpoint, pair.depth)
    return dict(
        rows=observations,
        ref=ev.worker.fingerprint(reference),
        start=fingerprints(x),
        rounded=fingerprints(y),
        delta=fingerprints(z),
        reconstructed=reconstructed,
        deployed=expected[0],
        max_distance_error=drift,
        lengths=plan.lengths,
        padded=plan.padded,
    )


def destination(model, bench, i, arm):
    return inp.ROOT / "precision" / f"{model}-{bench}" / f"{i:02}-{arm}.json"


def main(model, stages, arms):
    if torch.cuda.is_available():
        raise ValueError("Run with CUDA_VISIBLE_DEVICES empty.")
    torch.manual_seed(11)
    torch.set_float32_matmul_precision("highest")
    start = monotonic()
    be, proof = num.backend(model)
    base = ev.worker.Checkpoints(be).base  # freeze before promotion
    if any(x.dtype != torch.bfloat16 for x in base.values()):
        raise ValueError("Wrong reference precision.")
    be.model.float().eval()
    state = ev.worker.Checkpoints(be)
    print(model, "loaded", round(monotonic() - start, 2), flush=True)
    for b, i in ev.stages(model, stages):
        task = inp.order(model, b)[i - 1]
        examples, tokens = map(select, inp.panel(model, b, task, be.tokenizer))
        ids = [row["id"] for row in examples]
        plan = ev.PrefixBatch(be, tokens, TOKENS)
        for arm in arms:
            pair = op.Pair(model, b, i, i + 1, arm)
            path = destination(model, b, i, arm)
            meta = identity(pair, ids, tokens, proof)
            if path.is_file():
                doc = inp.read(path)
                if doc["identity"] != meta or inp.digest(doc["data"]) != doc["sha256"]:
                    raise ValueError(f"Conflicting precision record {path}.")
                continue
            then = monotonic()
            data = cell(be, state, base, plan, pair)
            seconds = monotonic() - then
            path.parent.mkdir(exist_ok=True, parents=True)
            inp.write_if_unset(path, dict(identity=meta, data=data, sha256=inp.digest(data), seconds=seconds))
            print(model, b, i, arm, plan.padded, round(seconds, 2), data["max_distance_error"], flush=True)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=inp.MODELS)
    parser.add_argument("pairs", nargs="*")
    parser.add_argument("--arms", nargs="+", choices=inp.ARMS, default=inp.ARMS)
    args = parser.parse_args()
    main(args.model, args.pairs, args.arms)
