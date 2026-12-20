"""Generate from six frozen displacements at a common anchor in the native vLLM engines."""

from argparse import ArgumentParser
from functools import partial
from hashlib import sha256
from importlib.metadata import version
import math
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic
from uuid import uuid4

import torch

from . import replicate as rp, transfer as t
from .replicate import deferred, ev, gen, inp, op, run

STUDY = "transfer_generation"
RAW = inp.BASE + ".natural"
PLAN = t.labels() | {"repeat-" + tag: t.labels()[tag] for tag in (RAW, "zero")}


def extend(before, delta):
    """Keep signed and historical terms, splitting the rank dimension without re-factorization."""
    if not before or before.keys() != delta.keys():
        raise ValueError("Different transfer factors.")
    out, counts = {}, set()
    for key, part in before.items():
        x, y = delta[key]
        prior = part["all"]["branches"]
        if (
            x.ndim != 2
            or y.ndim != 2
            or not prior
            or x.dtype != torch.float32
            or y.dtype != torch.float32
            or x.shape[0] != y.shape[1]
            or not x.shape[0]
            or x.shape[0] % 8
            or x.shape[1] != prior[0]["a"].shape[1]
            or y.shape[0] != prior[0]["b"].shape[0]
        ):
            raise ValueError("Incompatible rank or shape in the source update.")
        add = [
            dict(a=a.contiguous(), b=b.contiguous()) for a, b in zip(x.split(8), y.split(8, 1), strict=True)
        ]
        out[key] = {"all": dict(branches=prior + add, history=[])}
        counts.add(len(prior) + len(add))
    if len(counts) != 1:
        raise ValueError("Different ranks across transferred projections.")
    return out, counts.pop()


def state(cases, plans, tag):
    base = cases[inp.BASE]
    arm, kind = PLAN[tag]
    label = tag.removeprefix("repeat-")
    source = ev.directory(base, "transfer") / f"{label}.json"
    forced = inp.read(source)
    plan = plans[arm][kind] if arm else None
    if forced["plan"] != plan:
        raise ValueError("Different energy budget from the activation-side transfer.")
    if arm:
        factors, error = t.factors(cases[arm], plan["scale"], "cpu")
        bank, count = extend(base.old, factors)
    else:
        bank, count, error = base.old, base.i, 0.0
    digest = op.factor_hash(bank)
    if label in ("zero", RAW):
        original = base.old if label == "zero" else base.end
        if digest != op.factor_hash(original):
            raise ValueError("Transfer anchor or raw factors differ from the original checkpoint.")
    if error != forced["fp32"]:
        raise ValueError("Different rounded source displacement.")
    return bank, dict(branches=count, factors=digest, transfer=inp.sha(source))


def energy(anchor, deployed):
    if not (anchor.shape == deployed.shape and anchor.dtype == deployed.dtype == torch.bfloat16):
        raise ValueError("Expected comparable deployed BF16 weights.")
    return (anchor.double() - deployed.double()).square().sum()


@torch.inference_mode()
def measured(worker, *, backbone, weights, old):
    """Compare actual slices to the BF16 anchor. Recompute and fingerprint that anchor on the same GPU."""
    from safetensors import safe_open

    h, distances = sha256(), {}
    with safe_open(weights, framework="pt", device="cpu") as source:
        for key in sorted(old):
            _, i, target = key.split(".")
            block = worker.model.layers[int(i)]
            query = target == "q_proj"
            if backbone == "ouro":
                attn = block.self_attn
                merged = attn.qkv_proj.weight
                actual = merged[: attn.q_size] if query else merged[-attn.kv_size :]
                name = f"model.layers.{i}.self_attn.{target}.weight"
            else:
                attn = block.attn
                actual = attn.qkvr.weight.split(attn.split_sizes, dim=0)[0 if query else 5]
                name = f"model.llm.layers.{i}.attn.{'wq_du' if query else 'wv_dv'}.weight"
            base = source.get_tensor(name).to(actual)
            (branch,) = old[key]["all"]["branches"]
            delta = branch["b"].to(actual.device) @ branch["a"].to(actual.device)
            anchor = (base.float() + delta).to(actual.dtype)
            h.update(key.encode())
            h.update(anchor.contiguous().view(torch.uint8).cpu().numpy().tobytes())
            distances[key] = energy(anchor, actual)
    return h.hexdigest(), torch.stack([distances[k] for k in old]).tolist()


def identity(cases, session):
    base = cases[inp.BASE]
    cfg = inp.config(base.model, base.bench)
    source = t.identity(cases)
    for label in t.labels():
        path = ev.directory(base, "transfer") / f"{label}.json"
        if not ev.saved(path, source | dict(name=label)) or not inp.read(path).get("rows"):
            raise ValueError("Missing or incomplete reference transfer.")
    return source | dict(
        engine=session,
        module_generation=inp.sha(Path(__file__)),
        scorer=inp.sha(Path(gen.__file__)),
        deployment=rp.identity(base, session),
        configuration=rp.configuration(base) | dict(eval_batch=cfg.eval_batch, eval_seed=cfg.eval_seed),
        version=version("vllm"),
        torch=str(torch.__version__),
    )


def replay(engine, cases, stage, session):
    base = cases[inp.BASE]
    meta = identity(cases, session)
    if any(getattr(engine.config, k) != v for k, v in meta["configuration"].items()):
        raise ValueError("Different generation configuration.")
    tasks = {k: inp.panel(base.model, base.bench, k, engine.tokenizer)[0] for k in base.tasks}
    # Match the reduction order in the saved transfer measurements after vLLM initialization.
    torch.set_num_threads(1)
    plans = t.budgets(cases)
    collapsed = {k: rp.checker.collapse(v, base.i) for k, v in base.old.items()}
    inspect = partial(measured, backbone=base.model, old=collapsed, weights=engine.weights)
    hashes = {}
    (stage / "predictions").mkdir()
    for tag in PLAN:
        start = monotonic()
        bank, info = state(cases, plans, tag)
        engine.restore(bank)
        n = info["branches"]
        hashes[tag] = rp.check_fold(engine, base, bank, n)
        (result,) = engine.engine.apply_model(inspect)
        anchor, distances = result
        if anchor != hashes["zero"] or any(
            (v != 0 if tag.endswith("zero") else not v > 0) for v in distances
        ):
            raise ValueError("Incorrect or missing energy measurement at the deployed checkpoint.")
        items, points, samples = {}, {}, {}
        for task, rows in tasks.items():
            items[task] = gen.records(rows, *engine.predict_details(rows, base.depth, task))
            samples[task], points[task] = gen.score(task, rows, items[task])
        if rp.check_fold(engine, base, bank, n) != hashes[tag]:
            raise ValueError("Deployment changed during generation.")
        if tag.startswith("repeat-") and hashes[tag] != hashes[tag.removeprefix("repeat-")]:
            raise ValueError("Repeated checkpoint has different weights.")
        path = stage / f"{tag}.json"
        raw = stage / "predictions" / path.name
        run.write_json(raw, items)
        ev.store(
            path,
            meta | dict(name=tag),
            samples,
            **info,
            projection=hashes[tag],
            anchor=anchor,
            distances=distances,
            predictions=inp.sha(raw),
            tasks=points,
            seconds=monotonic() - start,
        )
        ev.worker.log(
            "generated", m=base.model, b=base.bench, i=base.i, name=tag, seconds=monotonic() - start
        )
    (stage / "proof").mkdir()
    run.write_json(
        stage / "proof" / "engine.json",
        dict(
            engine=session,
            order=list(PLAN),
            projections=hashes,
            gpu=int(os.environ["LOOPLORA_PHYSICAL_GPU"]),
            device=torch.cuda.get_device_name(0),
        ),
    )


def completed(cases, path):
    doc = inp.read(path / "proof" / "engine.json")
    meta = identity(cases, doc["engine"])
    if (
        doc["order"] != list(PLAN)
        or doc["gpu"] not in range(4)
        or set(doc["projections"]) != set(PLAN)
        or not doc["device"]
    ):
        raise ValueError("Different transfer generation run.")
    torch.set_num_threads(1)
    plans = t.budgets(cases)
    base = cases[inp.BASE]
    distances = {}
    for tag in PLAN:
        target = path / f"{tag}.json"
        if not ev.saved(target, meta | dict(name=tag)):
            raise ValueError("Incomplete transfer replay.")
        rec = inp.read(target)
        _, expected = state(cases, plans, tag)
        values = rec["distances"]
        if (
            not rec.get("rows")
            or not rec.get("predictions")
            or not 0 < rec["seconds"] < math.inf
            or any(rec[key] != value for key, value in expected.items())
            or set(rec["tasks"]) != set(base.tasks)
            or len(values) != len(base.keys)
            or not all(v == 0 if tag.endswith("zero") else 0 < v < math.inf for v in values)
            or distances.setdefault(tag.removeprefix("repeat-"), values) != values
            or rec["projection"] != doc["projections"][tag.removeprefix("repeat-")]
            or rec["projection"] != doc["projections"][tag]
            or rec["anchor"] != doc["projections"]["zero"]
        ):
            raise ValueError("Incomplete state record.")
    return doc


def main(model, pairs):
    session, engine = uuid4().hex, None
    for bench, i in ev.stages(model, pairs):
        cases = t.pairs(model, bench, i)
        base = cases[inp.BASE]
        path = ev.directory(base, STUDY)
        lease = ev.directory(base, STUDY + "-leases")
        with ev.lease(lease) as locked:
            if not locked:
                raise RuntimeError("Transfer replay already in progress.")
            if path.exists():
                completed(cases, path)
                continue
            if engine is None:
                engine = deferred._vllm_backend(inp.config(model, bench), base.depth, len(base.order))
            path.parent.mkdir(exist_ok=True, parents=True)
            with TemporaryDirectory(dir=lease) as tmp:
                stage = Path(tmp)
                replay(engine, cases, stage, session)
                completed(cases, stage)
                stage.rename(path)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=inp.MODELS)
    parser.add_argument("pairs", nargs="*")
    args = parser.parse_args()
    main(args.model, args.pairs)
