"""Small FP32 directional-derivative checks on the full CPU backbones, without taking a step."""

from argparse import ArgumentParser
from contextlib import contextmanager
from importlib import import_module
from pathlib import Path
from time import monotonic
from unittest.mock import patch

import torch
from torch.nn import functional as F

from looplora import run
from looplora.backends import model_snapshot
from looplora.inkling import InklingBackend
from . import evaluate as ev
from . import inputs as inp
from . import jacobian as j
from . import updates as op

STEPS = (.04, .02, .01, .005, .0025, .00125)


def fixed(router, x, indices):
    logits = F.linear(x.float().reshape(-1, router.hidden_dim), router.weight)
    weights = router.score_fn(logits).gather(1, indices)
    weights = weights / (weights.sum(-1, keepdim=True) + 1e-20)
    return logits, weights * router.routed_scaling_factor, indices


@contextmanager
def freeze_selection(be, plan, depth):
    """Stay on the anchor's smooth top-k branch only for central differences."""
    if not isinstance(be, InklingBackend):
        yield plan.hidden(be, depth)
        return
    from transformers.models.inkling2_loop.modeling_inkling2_loop import Inkling2LoopTopKRouter as Router
    observed, calls = [], []
    original = Router.forward

    def record(router, x):
        logits, weights, ids = original(router, x)
        observed.append((router, ids.clone()))
        return logits, weights, ids

    def repeat(router, x):
        recorded, ids = observed[len(calls) % len(observed)]
        calls.append(len(calls))
        if router is not recorded:
            raise ValueError("Router order changed.")
        return fixed(router, x, ids)

    with patch.object(Router, "forward", record):
        reference = plan.hidden(be, depth)
    if not observed:
        raise ValueError("No reference experts.")
    with patch.object(Router, "forward", repeat):
        if not torch.equal(plan.hidden(be, depth), reference):
            raise ValueError("Gating control changed the reference branch.")
        yield reference
    if len(calls) % len(observed):
        raise ValueError("Partial routing replay.")


def relative(x, y):
    return float(torch.linalg.norm(x.double()-y.double()) / torch.linalg.norm(y.double()))


def direct_signs(be, plan, ref, delta, k):
    measured, expected = [], []
    for mask in j.signed(k.size(1)):
        direction = j.derivative(be, plan, ref, delta, mask)
        measured.append(j.measure(be, plan, ref, [direction])[:, 0, 0])
        signs = k.new_tensor(mask)
        expected.append((signs @ k) @ signs)
    trace = k.diagonal(dim1=-2, dim2=-1).sum(1).mean()
    a, b = torch.stack(measured), torch.stack(expected)
    return dict(count=len(measured), mean_error=abs(float(a.mean()/trace)-1.),
                worst_error=float(((a-b).abs()/b.abs().clamp_min(1.e-18)).max()))


def mean_kl(a, z, lengths):
    tokens = (a.exp() * (a-z.log_softmax(-1))).sum(-1)
    return torch.stack([values.mean() for values in tokens.split(lengths)]).mean().item()


@torch.no_grad()
def check(be, plan, delta, depth):
    with freeze_selection(be, plan, depth) as ref:
        mask = (1,) * depth
        columns = [j.derivative(be, plan, ref, delta, steps) for steps in torch.eye(depth).int().tolist()]
        full = j.derivative(be, plan, ref, delta, mask)
        z, v = j.projected(be, ref, full)
        summed = sum(j.projected(be, ref, x)[1] for x in columns)
        error = relative(v, summed)
        k = j.measure(be, plan, ref, columns)
        total = j.validate(k)
        signs = direct_signs(be, plan, ref, delta, k)
        a = z.double().log_softmax(-1)
        rows = []
        for eps in STEPS:
            vals = []
            for direction in (eps, -eps):
                with j.inject(be, delta, mask, eps=direction):
                    vals.append(be.project(plan.hidden(be, depth)).double())
            observed = relative((vals[0] - vals[1]) / (2 * eps), v)
            curvature = sum(mean_kl(a, x, plan.lengths) for x in vals) / eps**2
            rows.append(dict(eps=eps, relative_error=observed, curvature=curvature,
                             kl_error=abs(curvature/total["J"]-1)))
    return dict(additivity=error, derivatives=total, direct_signs=signs, central=rows,
                best_relative_error=min(r["relative_error"] for r in rows),
                best_kl_error=min(r["kl_error"] for r in rows))


def backend(model):
    cfg = inp.config(model, "crg")
    if model == "ouro":
        return run.load_backend(model, "cpu", torch.bfloat16, cache_dir=cfg.cache_dir), {}
    from transformers import AutoTokenizer, Inkling2LoopForCausalLM
    storage = import_module("experiments.trace-native-ce-seed11.inkling_storage")
    snapshot = model_snapshot(model, cfg.cache_dir)
    storage.identity(snapshot)
    tokenizer = AutoTokenizer.from_pretrained(str(snapshot), local_files_only=True)
    # Sparse eager matmuls keep the full FP32 check small on CPU.
    network, info = Inkling2LoopForCausalLM.from_pretrained(
        str(snapshot), config=storage.text_config(snapshot), dtype=torch.bfloat16, attn_implementation="eager",
        experts_implementation="eager", use_kernels=False, output_loading_info=True, local_files_only=True)
    if (info["missing_keys"] or info["mismatched_keys"]
            or any(not k.startswith("model.visual.") for k in info["unexpected_keys"])):
        raise ValueError("Unexpected official text checkpoint.")
    signature = storage.state_digest({k: storage.tensor_record(v) for k, v in network.state_dict().items()})
    if signature != storage.STATE_SHA256:
        raise ValueError("Different native frozen weights.")
    return InklingBackend(network, tokenizer), dict(weights=signature)


def main(model):
    start = monotonic()
    torch.set_float32_matmul_precision("highest")
    be, proof = backend(model)
    print(f"{model} loaded {monotonic()-start:.1f}s", flush=True)
    pair = op.Pair(model, "crg", 1, 2)
    restore = ev.worker.Checkpoints(be)
    ev.assign(restore, ev.fold(restore.base, pair, pair.old))
    del restore
    be.model.float()
    prompts = inp.panel(model, pair.bench, pair.tasks[0], be.tokenizer)[1]
    order = sorted(range(len(prompts)), key=lambda n: len(prompts[n][0]))
    ids = [order[0], next(i for i in order[1:] if len(prompts[i][1]) > 1)]
    selected = [(prompts[i][0], prompts[i][1][:limit]) for i, limit in zip(ids, [1, 3], strict=True)]
    plan = ev.PrefixBatch(be, selected, 2048)
    delta = {k: (b @ a).float() for k, (a, b) in pair.delta.items()}
    result = check(be, plan, delta, pair.depth)
    meta = dict(pair=pair.signature(), source=inp.sha(Path(__file__)), jvp=inp.sha(Path(j.__file__)),
                examples=ids, lengths=plan.lengths, prefix=inp.digest(selected), seconds=monotonic()-start,
                torch=str(torch.__version__), **proof)
    path = inp.ROOT / "numerical" / f"{model}.json"
    path.parent.mkdir(exist_ok=True, parents=True)
    run.write_json(path, meta | result)
    print(result, flush=True)
    if (result["additivity"] > .001 or result["direct_signs"]["worst_error"] > .001
            or max(result["best_relative_error"], result["best_kl_error"]) > .05):
        raise ValueError("FP32 finite-difference check failed.")


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=inp.MODELS)
    main(parser.parse_args().model)
