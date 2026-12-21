"""Cross-fitted teacher-forced interventions. Keep train, calibration, and test generation separate."""

from argparse import ArgumentParser
from contextlib import contextmanager, ExitStack
from pathlib import Path
from time import monotonic

import numpy as np
import torch

from . import probes
from .common import artifact, cal, directions, ev, inp, op, restore, run, training, worker, lease, sources
from .mechanism import PRIMARY, EXTRA, GRID, TARGET, action


def folds_for(ids, task):
    f = np.zeros(len(ids), dtype=int)
    for group in np.unique(task):
        where = np.flatnonzero(task == group)
        ordered = where[np.argsort(np.asarray(ids)[where], kind="stable")]
        f[ordered] = np.arange(len(where)) % 4
    return f


def crossing(values, target, grid=GRID):
    for j, (a, b) in enumerate(zip(values, values[1:])):
        if a < target <= b:
            return j, float(grid[j] + (target - a) / (b - a) * (grid[j + 1] - grid[j]))
    return None


def cost(values, task, fold, held):
    return float(np.mean([values[(task == t) & (fold != held)].mean() for t in range(int(task.max()))]))


def choose(grid_kl, task, fold, held, evaluate, grid=GRID):
    """Calibration data only. Caller supplies measurements for the three non-held folds."""
    curve = [cost(kl, task, fold, held) for kl in grid_kl]
    rec = dict(
        curve=curve, fold=int(held), trials=[], alpha=None, nonmonotone=bool((np.diff(curve) < 0).any())
    )
    choice = crossing(curve, TARGET, grid)
    if choice is None:
        return rec
    j, x = choice
    left, right = grid[j : j + 2]
    trials = rec["trials"]
    for _ in range(5):
        kl = evaluate(x, [i for i in range(4) if i != held])
        y = cost(kl, task, fold, held)
        if not np.isfinite(y) or y < 0:
            raise ArithmeticError("Invalid old calibration KL.")
        trials.append((float(x), float(y)))
        if abs(y - TARGET) <= 0.025 * TARGET:
            break
        if y < TARGET:
            left = x
        else:
            right = x
        x = (left + right) * 0.5
    # Endpoints are also actual observations. No borrowing another fold's search points.
    memo = [*trials, (grid[j], curve[j]), (grid[j + 1], curve[j + 1])]
    rec["alpha"], rec["achieved"] = min(memo, key=lambda p: abs(p[1] - TARGET))
    return rec


@contextmanager
def inject(be, probe, alpha, depth):
    """Retain one z per projection between consecutive loops within a single model call."""
    cache = {}
    count = {k: 0 for k in probe}

    def hook(name):
        item = probe[name]

        def add(_, args, out):
            d = be.step
            if d != count[name] % depth + 1:
                raise ValueError(f"Misaligned loop {d} on {name}.")
            last = None if d == 1 else cache.pop(name)
            y, z = action(args[0], out, item, last, alpha)
            if d != depth:
                cache[name] = z
            count[name] += 1
            return y

        return add

    layers = directions.linears(be)
    if layers.keys() != probe.keys():
        raise ValueError("Wrong probe keys.")
    handles = [layer.register_forward_hook(hook(k)) for k, layer in layers.items()]
    try:
        yield
        if cache or len(set(count.values())) != 1 or not min(count.values()):
            raise ValueError("Incomplete or missing injected pass.")
    finally:
        for handle in handles:
            handle.remove()


def moved(probe, device):
    return {k: (a.to(device), b.to(device), r.to(device), first) for k, (a, b, r, first) in probe.items()}


class Panel:
    """Each target has identical batch neighbors at every alpha, including held-out recomputations."""

    def __init__(self, pair, be, smoke=False):
        self.tasks = pair.order[: pair.k]
        self.depth = pair.depth
        self.ids, self.pairs, labels = [], [], []
        for i, t in enumerate(self.tasks):
            rows, pairs = inp.panel(pair.model, pair.bench, t, be.tokenizer)
            if smoke:
                choose_ids = list(
                    dict.fromkeys([*range(4), max(range(len(rows)), key=lambda j: len(pairs[j][0]))])
                )
                rows, pairs = [rows[j] for j in choose_ids], [pairs[j] for j in choose_ids]
            self.ids.extend(x["id"] for x in rows)
            self.pairs.extend(pairs)
            labels.extend([i] * len(rows))
        self.task = np.asarray(labels)
        self.fold = folds_for(self.ids, self.task)
        self.groups = {}
        self.smoke = smoke
        self.budget = ev.BUDGET[pair.model]
        self.ref = {}
        self.fingerprint = {}
        for f in range(4):
            sub = np.flatnonzero(self.fold == f)
            nold = np.sum(self.task[sub] < pair.i)
            if not 0 < nold < len(sub):
                raise ValueError("Empty old or new panel.")
            self.groups[f] = (
                sub,
                ev.PrefixBatch(be, [self.pairs[i] for i in sub], self.budget, split=int(nold)),
            )

    def reference(self, be):
        for f, (_, batch) in self.groups.items():
            ref = batch.hidden(be, self.depth)
            self.ref[f] = ref
            self.fingerprint[str(f)] = worker.fingerprint(ref)

    def measure(self, be, probe=None, alpha=0.0, folds=range(4), only_old=False):
        n = len(self.ids)
        kl, nll = np.full((2, n), np.nan)
        with ExitStack() as stack:
            if probe is not None and alpha != 0:
                stack.enter_context(inject(be, probe, alpha, self.depth))
            for f in folds:
                idx, batch = self.groups[f]
                if only_old:
                    batch = batch.old
                    idx = idx[: len(batch.lengths)]
                ref = self.ref[f][: batch.count]
                h = ref if probe is None or alpha == 0 else batch.hidden(be, self.depth)
                stats = batch.metrics(be, ref, h)
                kl[idx] = stats["kl"]
                nll[idx] = stats["nll"]
        return kl, nll


def parity(be, pair, group, path, bank, sha):
    """Fixed continuations for the native vLLM backend, with no prompt-logit BOS ambiguity."""
    prompts = []
    for task in [pair.order[0], pair.order[pair.i - 1], pair.order[pair.i]]:
        _, rows = inp.panel(pair.model, pair.bench, task, be.tokenizer)
        seqs = sorted([p + a for p, a in rows], key=len)
        for seq in (seqs[0], seqs[len(seqs) // 2], seqs[-1]):
            if seq[:2047] not in prompts:
                prompts.append(seq[:2047])
    # Exercise chunked prefill even in short CRG panels, using only development tokens.
    longest = max(prompts, key=len)
    if len(longest) < 1900:
        prompts.append((longest * (2047 // len(longest) + 1))[:2047])
    n = [min(8, len(s) - 1) for s in prompts]
    alpha = 0.25
    refs = {}
    for name in ("zero", "paired", "diff", "all"):
        values = []
        with ExitStack() as stack:
            if name != "zero":
                stack.enter_context(inject(be, moved(bank[name], "cuda"), alpha, pair.depth))
            for seq, last in zip(prompts, n, strict=True):
                ids = torch.tensor([seq], device="cuda")
                hidden = be.hidden(ids, torch.ones_like(ids), pair.depth)
                logits = be.project(hidden[0, -1 - last : -1]).float()
                values.append(logits.log_softmax(-1).gather(1, ids[0, -last:, None]).flatten().tolist())
        refs[name] = values
    run.write_json(
        path / "parity.json", dict(sequences=prompts, n=n, reference=refs, alpha=alpha, probes=sha)
    )


def regional_grams(z, mask):
    """Question means, same offset, two successive calls. Position mask is [batch,time]."""
    features = torch.cat((z[:, 1:], z[:, :-1]), -1)
    weights = mask.to(z.dtype) / mask.sum(-1, keepdim=True).clamp_min(1)
    return features.mT @ (features * weights[:, :, None])


def energies(cov, r):
    op = torch.cat([torch.eye(r.size(-1), device=r.device, dtype=r.dtype).expand_as(r), -r], dim=2)
    op = op[:, None, None]
    return ((op @ cov) * op).sum((-1, -2)).clamp_min(0)


@torch.no_grad()
def activation_panel(be, pair, group, bank, path):
    """Measure the conditional response with the original hidden trajectory held fixed."""
    keys = pair.keys
    names = ["state", "current", "arch_state", "arch_current"]
    a = {k: torch.cat([bank[n][k][0] for n in names]).cuda() for k in keys}
    r = {
        n: torch.stack([item[k][2] for k in keys]).cuda() for n, item in bank.items() if not n.endswith("all")
    }
    result = {n: torch.empty((len(group.ids), 2, len(keys), pair.depth - 1), device="cuda") for n in r}
    positions = np.zeros((len(group.ids), 2), int)
    chunks = cal.partition([len(p) + len(y) for p, y in group.pairs], group.budget, 64)
    captured = {k: [] for k in keys}

    def record(name):
        def pre(_, xs):
            if be.step != len(captured[name]) + 1:
                raise ValueError("Misaligned same-token observations.")
            captured[name].append(xs[0].float() @ a[name].T)

        return pre

    handles = [layer.register_forward_pre_hook(record(k)) for k, layer in directions.linears(be).items()]
    try:
        for idx in chunks:
            for arr in captured.values():
                arr.clear()
            batch = training.pack_examples(
                [training.Encoded(group.pairs[j][0] + group.pairs[j][1], group.pairs[j][1]) for j in idx],
                be.tokenizer.pad_token_id,
                "cuda",
            )
            be.hidden(batch.ids, batch.attention, pair.depth)
            if any(len(x) != pair.depth for x in captured.values()):
                raise ValueError("Missed loop in activation capture.")
            states = torch.stack([x for name in keys for x in captured[name]]).unflatten(
                0, (len(keys), pair.depth)
            )
            # Disjoint regions: predictions of context tokens, then predictions of answer tokens.
            valid = batch.attention[:, 1:] != 0
            gold = batch.labels[:, 1:] != -100
            for region, mask in enumerate((valid & ~gold, gold)):
                positions[idx, region] = mask.sum(1).cpu().numpy()
                for tag, z in zip(names, states[:, :, :, :-1].split(8, dim=-1), strict=True):
                    grams = regional_grams(z.double(), mask)
                    targets = (
                        [tag]
                        if tag.endswith("current")
                        else [
                            n
                            for n in r
                            if not n.endswith("current") and n.startswith("arch_") == tag.startswith("arch_")
                        ]
                    )
                    for name in targets:
                        result[name][idx, region] = energies(grams, r[name].double()).float().permute(2, 0, 1)
                    del grams
            del states
    finally:
        for h in handles:
            h.remove()
    if np.any(positions[:, 1] < 1) or not torch.isfinite(torch.stack(list(result.values()))).all():
        raise ValueError("Invalid energy values or no answer.")
    save_npz(
        path / "activation.npz", positions=positions, **{name: x.cpu().numpy() for name, x in result.items()}
    )


def save_npz(path, **values):
    from tempfile import NamedTemporaryFile

    with NamedTemporaryFile(dir=path.parent, delete=False) as f:
        tmp = Path(f.name)
        np.savez_compressed(f, **values)
    tmp.replace(path)


def identity(pair, smoke, path):
    return dict(
        model=pair.model,
        bench=pair.bench,
        i=pair.i,
        smoke=smoke,
        source=sources("evaluate", "probes", "history"),
        panel=inp.sha(inp.ROOT / f"panel-{pair.bench}.json"),
        probes=inp.sha(path / "probes.json"),
    )


def saved(path, ident):
    meta = inp.read(path)
    if meta["identity"] != ident:
        raise ValueError(f"Input or code mismatch: {path}")
    inp.require_digest(path.with_suffix(".npz"), meta["arrays"])
    return meta


def initialize(be, group, bank, pair, folder, ident, meta):
    if (folder / "anchor.json").exists():
        rec = saved(folder / "anchor.json", ident)
        inp.require_digest(folder / "activation.npz", rec["activation"])
        if rec["fingerprint"] != group.fingerprint:
            raise ValueError("Frozen anchor states differ on restart.")
        return
    activation_panel(be, pair, group, bank, folder)
    zero, nll = group.measure(be)
    if np.max(np.abs(zero)) > 1e-10 or not np.isfinite(nll).all():
        raise ValueError("Unexpected zero-probe response.")
    if group.smoke:
        parity(be, pair, group, folder, bank, meta["sha256"])
    out = folder / "anchor.npz"
    save_npz(out, task=group.task, fold=group.fold, nll=nll)
    run.write_json(
        folder / "anchor.json",
        dict(
            identity=ident,
            ids=group.ids,
            tasks=group.tasks,
            keys=pair.keys,
            activation=inp.sha(folder / "activation.npz"),
            arrays=inp.sha(out),
            fingerprint=group.fingerprint,
        ),
    )


def compare(be, group, bank, name, base, path, ident):
    start = monotonic()
    probe = moved(bank[name], "cuda")
    grid = GRID if name in PRIMARY else (0.0, 1.0)
    scores = [(np.zeros_like(base), base)]
    for alpha in grid[1:]:
        scores.append(group.measure(be, probe, alpha))
    kl, nll = np.asarray(scores).transpose(1, 0, 2)
    values = dict(kl=kl, gain=base - nll)
    matches = []
    if name in PRIMARY:
        test_kl = np.full_like(base, np.nan)
        test_nll = np.full_like(base, np.nan)

        def curve(x, folds):
            return group.measure(be, probe, x, folds, True)[0]

        for f in range(4):
            rec = choose(kl, group.task, group.fold, f, curve)
            matches.append(rec)
            if rec["alpha"] is None:
                continue
            idx = group.fold == f
            y, z = group.measure(be, probe, rec["alpha"], [f])
            test_kl[idx], test_nll[idx] = y[idx], z[idx]
        values.update(held_kl=test_kl, held_gain=base - test_nll)
    out = path.with_suffix(".npz")
    save_npz(out, **values)
    sec = monotonic() - start
    run.write_json(
        path,
        dict(
            identity=ident,
            arrays=inp.sha(out),
            name=name,
            grid=grid,
            matches=matches,
            anchor=inp.sha(path.parent / "anchor.json"),
            seconds=sec,
        ),
    )
    worker.log(
        "curve",
        m=ident["model"],
        b=ident["bench"],
        i=ident["i"],
        arm=name,
        seconds=sec,
        hits=sum(x["alpha"] is not None for x in matches),
        peak=torch.cuda.max_memory_allocated(),
    )


@torch.inference_mode()
def measure(state, pair, smoke, arms):
    path = artifact(pair.model, pair.bench, pair.i, smoke)
    bank, meta = probes.load(pair, smoke)
    ident = identity(pair, smoke, path)
    be = state.backend
    restore(state, pair.model, pair.bench, pair.i)
    torch.cuda.reset_peak_memory_stats()
    group = Panel(pair, be, smoke)
    group.reference(be)
    with (path / "anchor.lock").open("a") as lock:
        import fcntl

        fcntl.flock(lock, fcntl.LOCK_EX)
        initialize(be, group, bank, pair, path, ident, meta)
    with np.load(path / "anchor.npz") as ref:
        base = ref["nll"]
    for name in arms:
        out = path / f"tf-{name}.json"
        with lease(out.with_suffix(".lock")) as own:
            if not own:
                continue
            if out.exists():
                saved(out, ident)
                continue
            compare(be, group, bank, name, base, out, ident)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=inp.MODELS)
    parser.add_argument("pairs", nargs="*")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--arms", nargs="+", choices=(*PRIMARY, *EXTRA, *probes.ARCHIVE))
    args = parser.parse_args()
    model = args.model
    arms = args.arms or (
        ("paired",)
        if args.smoke
        else ("state", "paired", "shuffle", "diff", "current", "all", *EXTRA, *probes.ARCHIVE)
    )
    state, evidence = None, {}
    with ExitStack() as stack:
        for bench, i in cal.stages(model, args.pairs):
            pair = op.Pair(model, bench, i, i + 1)
            path = artifact(model, bench, i, args.smoke)
            if all((path / f"tf-{name}.json").exists() for name in arms):
                for name in arms:
                    saved(path / f"tf-{name}.json", identity(pair, args.smoke, path))
                continue
            if state is None:
                be, evidence = stack.enter_context(worker.runtime(model))
                be.model.eval()
                state = worker.Checkpoints(be)
            measure(state, pair, args.smoke, arms)
    worker.log("verified", model=model, runtime=evidence)


if __name__ == "__main__":
    main()
