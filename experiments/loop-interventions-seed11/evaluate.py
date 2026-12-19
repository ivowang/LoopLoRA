"""Native final-readout interventions with full-vocabulary teacher-forced KL and NLL."""

import argparse
from copy import copy
from contextlib import contextmanager, ExitStack
import fcntl
from itertools import product
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import monotonic
from unittest.mock import patch

import numpy as np
import torch
from torch.nn import functional as F

from looplora import run, training
from looplora.adapters import Basis
from looplora.vllm_backend import projection_state
from . import inputs as inp
from . import updates as op
from .directions import linears
from .calibrate import worker, stages, destination, partition

GRID = (25, 50, 75)
SUITES = ("primary", "coupled", "gain", "stress", "calls", "single", "direct")
BUDGET = dict(worker.BUDGET)
CHUNK = 128


def signed(d):
    return tuple(product((-1, 1), repeat=d))


def singles(d, label):
    return {f"{label}.t{t+1}": (label, None, False, 100, tuple(int(t == j) for j in range(d))) for t in range(d)}


def conditions(model, suite):
    """Return stable names mapped to source, repeat, paired Q/V, percentage and per-call mask."""
    if suite not in SUITES:
        raise ValueError(suite)
    d = inp.depth[model]
    if suite == "direct":
        return {"direct." + k: v for k, v in conditions(model, "primary").items()}
    if suite == "single":
        return {name: value for label in op.DIRECTIONS for name, value in singles(d, label).items()}
    if suite == "calls":
        values = {"zero": ("raw", None, False, 0, None), **singles(d, "raw")}
        for sign in signed(d):
            tag = "raw" if min(sign) == 1 else "sign." + "".join("p" if x > 0 else "m" for x in sign)
            values[tag] = ("raw", None, False, 100, None if tag == "raw" else sign)
        return values
    coupled = suite == "coupled"
    if coupled and model != "ouro":
        return {}
    values = {} if coupled or suite == "gain" else {"zero": ("raw", None, False, 0, None)}
    for step in GRID if suite == "gain" else (100,):
        scale = "" if step == 100 else f"@{step}"
        if not coupled:
            values["raw" + scale] = ("raw", None, False, step, None)
            for label in op.DIRECTIONS:
                values[label + scale] = (label, None, False, step, None)
        for r in range(op.REPEATS):
            tag = "c" if coupled else "r"
            for label in op.DIRECTIONS:
                values[f"{label}.{tag}{r+1}{scale}"] = (label, r, coupled, step, None)
    return values


class PrefixBatch:
    """Cache the exact reference prefixes, native answer positions, order and target masks."""

    def __init__(self, be, pairs, tokens, max_rows=64, *, split=None):
        self.lengths = [len(a) for p, a in pairs]
        if not self.lengths or min(self.lengths) < 1 or any(not p for p, a in pairs):
            raise ValueError("Empty prompt or answer.")
        offsets = np.cumsum([0, *self.lengths])
        self.count = int(offsets[-1])
        self.device = be.model.lm_head.weight.device
        self.targets = torch.tensor([j for _, a in pairs for j in a], device=self.device)
        self.groups = []
        self.padded = 0
        source = [training.Encoded(p + a, a) for p, a in pairs]
        if split is None:
            split = len(pairs)
        if not 1 <= split <= len(pairs):
            raise ValueError("Invalid old panel size.")
        first = partition([len(e.ids) for e in source[:split]], tokens, max_rows)
        second = partition([len(e.ids) for e in source[split:]], tokens, max_rows) if split < len(pairs) else []
        for group in first + [[i+split for i in ids] for ids in second]:
            batch = training.pack_examples([source[j] for j in group], be.tokenizer.pad_token_id, self.device)
            dest = torch.tensor(np.concatenate([np.arange(offsets[j], offsets[j+1]) for j in group]), device=self.device)
            row, col = torch.where(batch.labels[:, 1:] != -100)
            if not torch.equal(batch.labels[row, col+1], self.targets[dest]):
                raise ValueError("Wrong answer positions.")
            self.padded += batch.ids.numel()
            self.groups.append((batch, row, col, dest))
        self.old = copy(self)
        self.old.groups = self.groups[:len(first)]
        self.old.padded = sum(x[0].ids.numel() for x in self.old.groups)
        self.old.lengths = self.lengths[:split]
        self.old.count = int(offsets[split])
        self.old.targets = self.targets[:self.old.count]

    def hidden(self, be, d):
        head = be.model.lm_head
        result = head.weight.new_empty(self.count, head.in_features)
        for batch, i, j, dest in self.groups:
            x = be.hidden(batch.ids, batch.attention, d)
            result[dest] = x[i, j]
            del x
        return result

    def metrics(self, be, ref, current, chunk=CHUNK):
        if ref.size(0) != self.count or current.shape != ref.shape:
            raise ValueError("Unpaired answer states.")
        scores = []
        for x, y, ids in zip(ref.split(chunk), current.split(chunk), self.targets.split(chunk), strict=True):
            a = F.log_softmax(be.project(x), -1, dtype=torch.float64)
            b = F.log_softmax(be.project(y), -1, dtype=torch.float64)
            kl = (a.exp() * (a - b)).sum(-1)
            nll = -b.gather(1, ids[:, None]).flatten()
            scores.append(torch.stack((kl, nll)))
            del a, b
        words = torch.cat(scores, 1).cpu().numpy()
        if not np.isfinite(words).all() or words.min() < -1.e-11:
            raise ValueError("Invalid predictive divergence or target log probability.")
        start = np.cumsum([0, *self.lengths[:-1]])
        means = np.add.reduceat(words, start, axis=1) / np.array(self.lengths)
        return dict(kl=means[0], nll=means[1], kl_first=words[0, start], nll_first=words[1, start])


@contextmanager
def switched(be, weights, steps):
    """Select an entire Q/V endpoint on this call only. Original computations elsewhere."""
    layers = linears(be)
    if set(steps) - weights.keys() or any(set(v) != layers.keys() for v in weights.values()):
        raise ValueError("Missing step-specific parameters.")
    paths = []

    def forward(name, layer):
        history = []
        paths.append(history)

        def project(inputs):
            step = be.step
            if step != len(history) % len(steps) + 1:
                raise ValueError("Incorrect intervention sequence.")
            history.append(step)
            return F.linear(inputs, weights[steps[step-1]][name], layer.bias)
        return project

    with ExitStack() as stack:
        for key, layer in layers.items():
            stack.enter_context(patch.object(layer, "forward", forward(key, layer)))
        yield
    if (not paths[0] or len(paths[0]) % len(steps) or any(p != paths[0] for p in paths)):
        raise ValueError("A step or projection was bypassed.")


@contextmanager
def additive(be, factors):
    """Keep the old deployment weights, adding the FP32 update in activation space."""
    layers = linears(be)
    if factors.keys() != layers.keys():
        raise ValueError("Different projection manifest.")

    def increment(a, b):
        def hook(_, args, output):
            addition = F.linear(F.linear(args[0].float(), a), b)
            return (output.float() + addition).to(output.dtype)
        return hook

    with ExitStack() as stack:
        for k, layer in layers.items():
            handle = layer.register_forward_hook(increment(*factors[k]))
            stack.callback(handle.remove)
        yield


def fold_energy(old, end, current):
    """Squared distances to both true BF16 endpoints, per Q/V projection."""
    stats = {}
    for field, values in (("retained", old), ("change", end)):
        stats[field] = torch.stack([
            (current[k].double() - w.double()).square().sum() for k, w in values.items()]).tolist()
    return stats


def fold(base, pair, bank):
    cfg = inp.config(pair.model, pair.bench, pair.arm)
    method = training.METHODS[cfg.method]
    basis = Basis(method.basis, cfg.train_depth, cfg.half_life, cfg.continuation)
    out = {}
    for key, weight in base.items():
        merged, extra = projection_state(weight, bank[key], method, basis, pair.depth)
        if any(x is not None for x in extra):
            raise ValueError("Expected purely shared updates.")
        out[key] = merged
    return out


def opposite(base, pair):
    """Mirror the actual pre-rounding displacement around the unrounded old endpoint."""
    result = {}
    for key, weight in base.items():
        x = weight.float().clone()
        for a, b, c in op.factors(pair.arm, pair.old[key]):
            x.addmm_(b.to(x), a.to(x), alpha=c)
        a, b = pair.delta[key]
        x.addmm_(b.to(x), a.to(x), alpha=-1.)
        result[key] = x.to(weight)
    return result


def assign(state, weights):
    for key, param in state.targets.items():
        param.copy_(weights[key])


def batch_for(pair, be, *, old_only=False):
    old, new = pair.tasks
    a = inp.panel(pair.model, pair.bench, old, be.tokenizer)[1]
    b = [] if old_only else inp.panel(pair.model, pair.bench, new, be.tokenizer)[1]
    return PrefixBatch(be, a+b, BUDGET[pair.model], split=len(a)), len(a)


def directory(pair, study="forced"):
    return inp.ROOT / study / f"{pair.model}-{pair.bench}" / pair.arm / f"{pair.i:02}-{pair.k:02}"


def identity(pair, code):
    info = pair.signature() | dict(module=inp.sha(Path(code)), source=run.source_hash())
    path = destination(pair.model, pair.bench, pair.i).with_suffix(".json")
    if pair.arm == inp.BASE and path.exists():
        info["directions"] = inp.sha(path)
    return info


def saved(path, meta):
    if not path.exists():
        return False
    data = inp.read(path)
    if data["identity"] != meta:
        raise ValueError(f"Different receipt at {path}.")
    if "predictions" in data:
        inp.require_digest(path.parent / "predictions" / path.name, data["predictions"])
    if "rows" in data:
        inp.require_digest(path.with_suffix(".npz"), data["rows"])
    return True


def store(path, meta, scores, **details):
    with NamedTemporaryFile(dir=path.parent, delete=False) as f:
        np.savez_compressed(f, **scores)
    output = path.with_suffix(".npz")
    Path(f.name).replace(output)
    run.write_json(path, dict(identity=meta, rows=inp.sha(output), **details))


class Editor:
    """Recompute every counterfactual from the original pair. Cache one frame family at a time."""

    def __init__(self, pair):
        self.pair = pair
        self.index = self.edits = self.stats = None

    def prepare(self, spec):
        label, repeat, shared, step, _ = spec
        if label == "raw":
            return (self.pair.old if step == 0 else self.pair.end) if step in (0, 100) else self.pair.state(
                None, label, step/100.)
        if self.index != (repeat, shared):
            self.edits, self.stats = self.pair.edits(repeat, shared)
            self.index = repeat, shared
        return self.pair.state(self.edits, label, step/100.)


def jobs(model, pairs, suites):
    for suite in suites:
        for bench, i in stages(model, pairs):
            n = len(inp.order(model, bench))
            if suite == "stress" and i == n-1:
                continue
            if suite == "coupled" and model != "ouro":
                continue
            for arm in inp.ARMS if suite == "calls" else (inp.BASE,):
                yield bench, i, n if suite == "stress" else i+1, arm, suite


def marker(meta, name):
    label = name.removeprefix("direct.").removeprefix("repeat-").split(".")[0].split("@")[0]
    if label in ("raw", "zero", "sign"):
        meta = {k: v for k, v in meta.items() if k != "directions"}
    elif "directions" not in meta:
        raise ValueError("Missing calibration for a directional intervention.")
    return meta | {"name": name}


@torch.inference_mode()
def evaluate(state, pair, suite, requested, meta, path):
    be = state.backend
    editor = Editor(pair)
    d = pair.depth
    both, cut = batch_for(pair, be, old_only=all(spec[-1] is not None for spec in requested.values()))
    old = fold(state.base, pair, pair.old)
    end = fold(state.base, pair, pair.end)
    assign(state, old)
    initial = both.hidden(be, d)
    ref = worker.fingerprint(initial[:both.old.count])
    new_ref = worker.fingerprint(initial[both.old.count:]) if both.count > both.old.count else None
    for name, spec in requested.items():
        output = path / f"{name}.json"
        start = monotonic()
        label, _, _, step, steps = spec
        # Single-call effects and sign patterns are old-task interference checks.
        # For all native full-step comparisons measure the new task as well.
        batch = both.old if steps is not None else both
        anchor = initial[:batch.count]
        bank = editor.prepare(spec)
        folded = None
        before = old if step == 0 else (end if bank is pair.end else None)
        if suite == "direct":
            if step == 0:
                h = anchor
            else:
                factors = {k: tuple(x.float().to(batch.device) for x in op.displacement(pair.arm, pair.old[k], v))
                           for k, v in bank.items()}
                with additive(be, factors):
                    h = batch.hidden(be, d)
                del factors
        else:
            if before is None:
                before = fold(state.base, pair, bank)
            if steps is None and step in (0, 100):
                folded = fold_energy(old, end, before)
        if suite != "direct" and steps is None:
            if step == 0:
                h = anchor
            else:
                assign(state, before)
                h = batch.hidden(be, d)
        elif steps is not None:
            weights = {0: old, 1: before}
            if -1 in steps:
                weights[-1] = opposite(state.base, pair)
            with switched(be, weights, steps):
                h = batch.hidden(be, d)
        if name == "raw":
            # The mixed-step dispatcher must recover BOTH exact deployed endpoints.
            tiny, r, c, idx = batch.groups[-1]
            for code, exact in ((0, anchor), (1, h)):
                with switched(be, {0: old, 1: before}, (code,) * d):
                    test = be.hidden(tiny.ids, tiny.attention, d)[r, c]
                torch.testing.assert_close(test, exact[idx], rtol=0, atol=0)
        scores = batch.metrics(be, anchor, h)
        digest = op.factor_hash(bank) if pair.arm == inp.BASE else None
        if step == 0 and (scores["kl"] != 0).any():
            raise ValueError("Anchor comparison must be zero.")
        means = dict(old_kl=float(scores["kl"][:cut].mean()),
                     new_nll=None if steps is not None else float(scores["nll"][cut:].mean()))
        store(output, marker(meta, name), scores, spec=spec, ref=ref, ref_new=None if steps else new_ref,
              inputs=cut, padded=batch.padded,
              factors=digest, seconds=monotonic()-start, peak=torch.cuda.max_memory_allocated(),
              geometry=editor.stats if label != "raw" else None, folded=folded, **means)
        worker.log("forced", m=pair.model, b=pair.bench, i=pair.i, k=pair.k, a=pair.arm, name=name,
                   seconds=monotonic()-start, **means)
        del h, before


def subset(model, suite, levels):
    return {n: spec for n, spec in conditions(model, suite).items() if suite != "gain" or spec[3] in levels}


def pending(pair, suite, code, study="forced", levels=GRID):
    path = directory(pair, study)
    meta = identity(pair, code)
    todo = {name: spec for name, spec in subset(pair.model, suite, levels).items()
            if not saved(path / f"{name}.json", marker(meta, name))}
    return todo, meta, path


@contextmanager
def lease(path):
    path.mkdir(exist_ok=True, parents=True)
    with (path / "run.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            yield False
            return
        yield True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=inp.MODELS)
    parser.add_argument("pairs", nargs="*")
    parser.add_argument("--suites", nargs="+", choices=SUITES, default=["primary"])
    parser.add_argument("--gain-levels", nargs="+", type=int, choices=GRID, default=GRID)
    args = parser.parse_args()
    torch.set_num_threads(1)
    with ExitStack() as stack:
        state = None
        for bench, i, k, arm, suite in jobs(args.model, args.pairs, args.suites):
            pair = op.Pair(args.model, bench, i, k, arm)
            with lease(directory(pair)) as claimed:
                if not claimed:
                    continue
                todo, meta, path = pending(pair, suite, __file__, levels=args.gain_levels)
                if not todo:
                    continue
                if state is None:
                    be, evidence = stack.enter_context(worker.runtime(args.model))
                    state = worker.Checkpoints(be)
                evaluate(state, pair, suite, todo, meta, path)
    if state is not None:
        worker.log("verified", model=args.model, runtime=evidence)


if __name__ == "__main__":
    main()
