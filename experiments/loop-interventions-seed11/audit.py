"""Reconstruct the full study inventory, verify receipts, and rescore the original generations."""

from argparse import ArgumentParser
from collections import Counter
from importlib.metadata import version
import json
from pathlib import Path
from time import monotonic

import numpy as np
import torch

from looplora import run
from . import calibrate as cal
from . import evaluate as ev
from . import generate as gen
from . import inputs as inp
from . import jacobian as j
from . import numerical, statistics, tangent, updates as op


def cells(i, n):
    return [(i+1, a) for a in inp.ARMS] + ([(n, inp.BASE)] if i+1 < n else [])


def inventory(model, i, k, arm):
    if k != i+1:
        if arm != inp.BASE:
            raise ValueError("Unexpected cumulative comparison.")
        return ev.conditions(model, "stress")
    if arm != inp.BASE:
        return ev.conditions(model, "calls")
    result = {}
    for suite in ev.SUITES:
        if suite != "stress":
            for name, spec in ev.conditions(model, suite).items():
                bind(result, name, spec)
    return result


def validate_forced(rec, data, name, old, new):
    if set(data) != {"kl", "nll", "kl_first", "nll_first"} or not old:
        raise ValueError("Missing metrics or reference questions.")
    if (rec["inputs"] != old or len(rec["ref"]) != 64 or
            (len(rec["ref_new"] or "") != (64 if new else 0))):
        raise ValueError("Mismatched panel fingerprint.")
    for x in data.values():
        if (x.shape != (old+new,) or x.dtype != np.float64 or not np.isfinite(x).all()
                or x.min() < -1.e-11):
            raise ValueError("Invalid metric values.")
    if name.removeprefix("direct.") == "zero" and any(data[key].any() for key in ("kl", "kl_first")):
        raise ValueError("Nonzero anchor KL.")
    if (rec["old_kl"] != data["kl"][:old].mean() or
            rec["new_nll"] != (data["nll"][old:].mean() if new else None)):
        raise ValueError("Inconsistent question means.")


def bind(store, key, value):
    if store.setdefault(key, value) != value:
        raise ValueError(f"Inconsistent fingerprints or intervention specifications for {key}.")


def difference(a, b):
    x = np.abs(a - b)
    return dict(changed=int(np.count_nonzero(x)), max=float(x.max()), avg=float(x.mean()))


def read_cell(pair, study, name, meta, table):
    key = ev.directory(pair, study) / f"{name}.json"
    identity = (meta | {"name": name}) if study == "transfer" else ev.marker(meta, name)
    if not ev.saved(key, identity):
        raise FileNotFoundError(key)
    rec = inp.read(key)
    if not (0 < rec["seconds"] and 0 < rec.get("peak", 1) <= 40 * 2**30):
        raise ValueError(f"Missing duration or unexpected device at {key}.")
    bind(table, str(key.relative_to(inp.ROOT)), inp.sha(key))
    with np.load(key.with_suffix(".npz"), allow_pickle=False) as raw:
        return rec, dict(raw)


def require_inventory(path, names, suffixes=(".json", ".npz")):
    for suffix in suffixes:
        present = {x.stem for x in path.glob("*"+suffix)}
        diff = sorted(present ^ set(names))
        if diff:
            raise ValueError(f"Incorrect {suffix} inventory in {path}, {len(diff)} different e.g. {diff[:4]}.")


def check_forced(pair, panel, refs, table):
    old, new = [len(panel[x]["ids"]) for x in pair.tasks]
    meta = ev.identity(pair, ev.__file__)
    all_specs = inventory(pair.model, pair.i, pair.k, pair.arm)
    require_inventory(ev.directory(pair), all_specs)
    editor = ev.Editor(pair)
    hashes = {}
    endpoints = {}
    # One conditional joint rotation per family for all amplitudes and directions.
    def sort(item):
        label, r, coupled, step, mask = item[1]
        return (label == "raw", coupled, -1 if r is None else r, label, step)
    for name, spec in sorted(all_specs.items(), key=sort):
        rec, data = read_cell(pair, "forced", name, meta, table)
        label, _, _, step, mask = spec
        validate_forced(rec, data, name, old, 0 if mask else new)
        bind(refs, (pair.arm, pair.i, pair.i), rec["ref"])
        if mask is None:
            bind(refs, (pair.arm, pair.i, pair.k), rec["ref_new"])
        if rec["spec"] != json.loads(json.dumps(spec)):
            raise ValueError("Incorrect condition name.")
        if pair.arm == inp.BASE:
            bank = editor.prepare(spec)
            expected = op.factor_hash(bank)
            if expected != rec["factors"]:
                raise ValueError(f"Different factors {pair.tasks} {name}.")
            bind(hashes, name.removeprefix("direct."), expected)
            if label != "raw":
                geo = rec["geometry"]
                for key in ("removed", "fp32"):
                    np.testing.assert_allclose(geo[key][label], editor.stats[key][label], rtol=1.e-10, atol=1.e-15)
                np.testing.assert_allclose(geo["energy"], editor.stats["energy"], rtol=1.e-10)
                if spec[1] is not None and not (len(geo["errors"]) == 4 and max(geo["errors"]) < 1.e-5):
                    raise ValueError("Unmatched left Gram.")
        folded = mask is None and step in (0, 100) and not name.startswith("direct.")
        if folded != (rec["folded"] is not None):
            raise ValueError("Missing deployment energy audit.")
        if folded:
            for field in ("retained", "change"):
                values = np.asarray(rec["folded"][field])
                if (values.shape != (len(pair.keys),) or not np.isfinite(values).all() or (values < 0).any() or
                        (name == {"retained": "zero", "change": "raw"}[field] and values.any())):
                    raise ValueError("Bad deployment distance.")
        if name in ("zero", "raw"):
            endpoints[name] = data["nll"][:old], data["nll"][old:]
    return hashes, endpoints


def check_tangents(pair, panel, hashes, refs, table):
    meta = tangent.identity(pair)
    old = panel[pair.tasks[0]]
    errors = {}
    require_inventory(ev.directory(pair, "tangent"), tangent.variants(pair.arm))
    for name in tangent.variants(pair.arm):
        rec, data = read_cell(pair, "tangent", name, meta, table)
        d = pair.depth
        if (set(data) != {"K"} or data["K"].shape != (len(old["ids"]), d, d) or
                rec["inputs"] != len(old["ids"]) or rec["positions"] != old[pair.model]["answers"]
                or rec["factors"] != hashes.get(name)):
            raise ValueError(f"Different tangent batch {pair.tasks} {name}.")
        bind(refs, (pair.arm, pair.i, pair.i), rec["ref"])
        observed = j.validate(torch.from_numpy(data["K"]))
        for field, x in (observed | statistics.components(data["K"])).items():
            y = rec[field]
            if x != y and (x is None or y is None or not np.isclose(x, y, rtol=1.e-10, atol=1.e-12)):
                raise ValueError(f"Different derivative summary {field}.")
        if name == "raw":
            errors = rec["additivity"]
            if (set(errors) != {"hidden", "logits", "metric", "full"} or
                    not np.isfinite(list(errors.values())).all()):
                raise ValueError("Missing simultaneous-injection check.")
    return errors


def generation_delta(previous, current):
    """Check the exact same ordered IDs at repeated or adjacent checkpoint endpoints."""
    task, left, before = previous
    other, right, after = current
    if (task != other or before.shape != after.shape or before.shape != (len(left),)
            or not left or [x["id"] for x in left] != [x["id"] for x in right]):
        raise ValueError("Different task or panel at a common checkpoint.")
    return dict(task=task, count=len(left),
                text=sum(x["prediction"] != y["prediction"] for x, y in zip(left, right, strict=True)),
                finish=sum(x["finish_reason"] != y["finish_reason"] for x, y in zip(left, right, strict=True)),
                **difference(before, after))


def check_generation(pair, panel, hashes, rows, table, endpoints=None):
    meta = gen.identity(pair)
    values, records = {}, {}
    count = 0
    directory = ev.directory(pair, "generation")
    require_inventory(directory, gen.inventory(pair.model))
    require_inventory(directory / "predictions", gen.inventory(pair.model), (".json",))
    for name, spec in gen.inventory(pair.model).items():
        rec, values[name] = read_cell(pair, "generation", name, meta, table)
        output = records[name] = inp.read(directory / "predictions" / f"{name}.json")
        if (rec["spec"] != json.loads(json.dumps(spec)) or rec["factors"] != hashes[name.removeprefix("repeat-")]
                or rec["version"] != version("vllm") or set(output) != set(pair.tasks)
                or set(values[name]) != set(pair.tasks)):
            raise ValueError("Mismatched vLLM intervention or template.")
        for task in pair.tasks:
            if task not in rows:
                index = {r["id"]: r for r in inp.rows(pair.model, pair.bench, task, "dev")}
                rows[task] = [index[k] for k in panel[task]["ids"]]
            scores, point = gen.score(task, rows[task], output[task])
            if point != rec["tasks"][task] or not np.array_equal(scores, values[name][task]):
                raise ValueError("Generated texts differ from saved scores.")
            count += len(scores)
    def result(name, task):
        return task, records[name][task], values[name][task]

    if endpoints is not None:
        endpoints["start"] = result("zero", pair.tasks[0])
        endpoints["end"] = result("raw", pair.tasks[1])
    noises = []
    for name in ("zero", "raw"):
        for task in pair.tasks:
            delta = generation_delta(result(name, task), result(f"repeat-{name}", task))
            noises.append(dict(i=pair.i, name=name, **delta))
    return noises, count


def fp32(model):
    record = inp.read(inp.ROOT / "numerical" / f"{model}.json")
    if (record["source"] != inp.sha(Path(numerical.__file__)) or record["jvp"] != inp.sha(Path(j.__file__))
            or record["pair"] != op.Pair(model, "crg", 1, 2).signature() or len(record["examples"]) != 2
            or record["lengths"][0] == record["lengths"][1]
            or record["direct_signs"]["count"] != 2**inp.depth[model]
            or record["direct_signs"]["worst_error"] > .001 or record["additivity"] > .001
            or [row["eps"] for row in record["central"]] != list(numerical.STEPS)
            or max(record["best_relative_error"], record["best_kl_error"]) > .05):
        raise ValueError(f"Numerical audit failed for {model}.")
    return record


def check_group(model, bench):
    start = monotonic()
    panel = inp.read(inp.ROOT / f"panel-{bench}.json")["tasks"]
    order = inp.order(model, bench)
    if set(panel) != set(order):
        raise ValueError("Incorrect task manifest.")
    n = len(order)
    table, refs, rows = {}, {}, {}
    endpoints, continuity, run_errors, noise = {}, [], [], []
    generated_continuity = []
    previous = None
    completions = 0
    for study in ("forced", "tangent", "generation"):
        expected = {f"{arm}/{i:02}-{k:02}" for i in range(1, n) for k, arm in cells(i, n)
                    if (study == "forced" or (k == i+1 and (study == "tangent" or arm == inp.BASE)))}
        root = inp.ROOT / study / f"{model}-{bench}"
        observed = {str(path.parent.relative_to(root)) for path in root.glob("*/*/*.json")}
        if expected != observed:
            raise ValueError(f"Wrong set of stage pairs under {root}.")
    for i in range(1, n):
        direction = cal.destination(model, bench, i).with_suffix(".json")
        table[str(direction.relative_to(inp.ROOT))] = inp.sha(direction)
        for k, arm in cells(i, n):
            pair = op.Pair(model, bench, i, k, arm)
            hashes, scores = check_forced(pair, panel, refs, table)
            if k == i+1:
                errors = check_tangents(pair, panel, hashes, refs, table)
                run_errors.append(dict(i=i, arm=arm, **errors))
                if i > 1:
                    prev_hash, prev_nll = endpoints[arm]
                    if prev_hash != hashes.get("zero"):
                        raise ValueError("Raw endpoint not recovered at the next anchor.")
                    continuity.append(dict(i=i, arm=arm, **difference(prev_nll, scores["zero"][0])))
                endpoints[arm] = hashes.get("raw"), scores["raw"][1]
                if arm == inp.BASE:
                    generated = {}
                    checks, count = check_generation(pair, panel, hashes, rows, table, generated)
                    if i > 1:
                        result = generation_delta(previous, generated["start"])
                        generated_continuity.append(dict(i=i, **result))
                    previous = generated["end"]
                    noise.extend(checks)
                    completions += count
            print(model, bench, i, k, arm, len(table), round(monotonic()-start, 2), flush=True)
    expected = sum(len(panel[t]["ids"]) * (1 if t in (order[0], order[-1]) else 2) for t in order)
    if completions != expected*len(gen.inventory(model)):
        raise ValueError("Unexpected generation count.")
    counters = Counter(key.split("/")[0] for key in table)
    receipt = dict(model=model, bench=bench, depth=inp.depth[model], order=order, counts=dict(counters),
                   completions=completions, continuity=continuity, additivity=run_errors, repeats=noise,
                   generation_continuity=generated_continuity,
                   fp32=fp32(model), vllm=version("vllm"), torch=str(torch.__version__),
                   manifest=inp.digest(table), refs=inp.digest(sorted(refs.items())),
                   panel=inp.sha(inp.ROOT / f"panel-{bench}.json"))
    root = inp.ROOT / "verified" / f"{model}-{bench}"
    root.mkdir(exist_ok=True, parents=True)
    run.write_json(root / "records.json", table)
    run.write_json(root / "receipt.json", receipt)
    return counters


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=inp.MODELS)
    parser.add_argument("bench", nargs="?", choices=inp.BENCH)
    args = parser.parse_args()
    torch.set_num_threads(1)
    for bench in (args.bench,) if args.bench else inp.BENCH:
        print(check_group(args.model, bench))
