"""Verify and compare the two-task mechanism runs."""

import argparse
from hashlib import sha256
import json
import math
from pathlib import Path
import random

import torch

from looplora.inflora_study import MEMORIES, ROUTES, _archive
from looplora.metrics import summarize_run
from looplora.run import Config, dataset_hash, write_json


BUDGETS = {"order1": (315, 315), "order2": (50, 280)}


def read(path):
    return json.loads(path.read_bytes())


def micro_mean(rows, depth, metric):
    return sum(x["by_depth"][depth][metric] for x in rows) / sum(x["tokens"] for x in rows)


def paired_difference(left, right, depth, metric):
    clusters = {}
    for a, b in zip(left, right, strict=True):
        identity = ("id", "group", "tokens")
        if any(a[k] != b[k] for k in identity):
            raise ValueError("Readout unit identities differ.")
        group = clusters.setdefault(a["group"], [0., 0])
        group[0] += a["by_depth"][depth][metric] - b["by_depth"][depth][metric]
        group[1] += a["tokens"]
    values = list(clusters.values())
    mean = sum(x[0] for x in values) / sum(x[1] for x in values)
    rng = random.Random(11)
    samples = []
    for _ in range(2000):
        draw = rng.choices(values, k=len(values))
        samples.append(sum(x[0] for x in draw) / sum(x[1] for x in draw))
    samples.sort()
    return {"mean": mean, "interval95": [samples[50], samples[1949]], "prompt_groups": len(values)}


def memory_audit(directory, archive, recorded):
    before, after = [torch.load(directory / f"stage-{i}.pt", map_location="cpu", weights_only=True,
                                mmap=True)["bank"] for i in (1, 2)]
    assert len(before) == 48 and before.keys() == after.keys() == archive["bank"].keys() == recorded.keys()
    residuals, norms = [], []
    for name, entry in before.items():
        (initial,), (original,) = entry["updates"], archive["bank"][name]["updates"]
        assert all(torch.equal(a, b) for a, b in zip(initial, original, strict=True))
        persist, (a, b) = after[name]["updates"]
        assert all(torch.equal(x, y) for x, y in zip(persist, initial, strict=True))
        assert len(a) == 8
        memory = entry["subspace"]
        v = memory["vectors"].double()
        assert memory["vectors"].dtype == torch.float64
        protected = v.shape[1] if memory["mode"] == "remove" else v.shape[0] - v.shape[1]
        assert protected == recorded[name]["protected"]
        a, b = a.double(), b.double()
        leak = a @ v if memory["mode"] == "remove" else a - (a @ v) @ v.T
        residuals.append(float(leak.norm(dim=1).max()))
        norms.append(float(((a @ a.T) * (b.T @ b)).sum()))
    assert max(residuals) < 1e-5
    return {"protected_span_max_row_residual": max(residuals),
            "update_frobenius_rms_per_projection": math.sqrt(sum(norms) / len(norms))}


def spectral_projections(checkpoint):
    bank = torch.load(checkpoint, map_location="cpu", weights_only=True, mmap=True)["bank"]
    assert len(bank) == 48
    return {name: entry["all"] for name, entry in bank.items()}


def routing_audit(directory, reference, gamma):
    before, after = [spectral_projections(directory / f"stage-{i}.pt") for i in (1, 2)]
    assert before.keys() == after.keys() == reference.keys()
    nonzero, first_span, residuals = [], [], []
    for name, entry in before.items():
        (old,) = entry["branches"]
        frozen, new = after[name]["branches"]
        assert all(torch.equal(value, frozen["factors"][key]) for key, value in old["factors"].items())
        assert all(branch["gamma"] == gamma and branch["spectral"] for branch in (old, frozen, new))
        ref = reference[name]
        a = old["factors"]["a"].double()
        first_span.append(float((a - (a @ ref) @ ref.T).norm(dim=1).max()))
        for branch in (old, new):
            sigma = branch["factors"]["sigma"]
            assert len(sigma) == 8 and bool((sigma >= 0).all()) and bool((sigma[:-1] >= sigma[1:]).all())
            nonzero.append(int((sigma > 0).sum()))
        memory = entry["subspace"]
        v = memory["vectors"].double()
        a = new["factors"]["a"].double()
        leak = a @ v if memory["mode"] == "remove" else a - (a @ v) @ v.T
        residuals.append(float(leak.norm(dim=1).max()))
    assert max(first_span) < 1e-5 and max(residuals) < 1e-5
    return {"first_stage_span_max_row_residual": max(first_span),
            "protected_span_max_row_residual": max(residuals),
            "nonzero_singular_directions": [min(nonzero), max(nonzero)]}


def group(directory, order, kind):
    options = ROUTES if kind == "routing" else MEMORIES
    plan = read(directory / "plan.json")
    metrics, data, budgets, sample_units, old_teacher = {}, {}, {}, {}, {}
    if kind == "memory":
        common, sha = _archive(Config(**plan["recipe"]))
        memory = read(directory / "memory.json")
        assert memory["provenance"]["parent_sha256"] == sha
        dims = [p["protected"] for p in memory["projections"].values()]
        caps = sum(p["target"] != p["protected"] for p in memory["projections"].values())
    else:
        first = spectral_projections(directory / "hard/stage-1.pt")
        reference = {name: torch.linalg.qr(x["branches"][0]["factors"]["a"].T.double()).Q
                     for name, x in first.items()}
    for key in options:
        arm = directory / key
        result, views = read(arm / "results.json"), read(arm / "readouts.json")
        assert result["meta"]["source_sha256"] == views["lineage"]["source"] == plan["source"]
        assert result["meta"]["config"]["order"] == order
        if kind == "routing":
            assert result["meta"]["config"].get("spectral_gamma", 1.) == ROUTES[key]
        assert views["lineage"]["stage_sha256"] == [dataset_hash(arm / f"stage-{i}.pt") for i in (1, 2)]
        assert views["fields"] == ["teacher_nll", "student_nll", "forward_kl"]
        counts = tuple(step["updates"] for step in result["steps"].values())
        assert counts == BUDGETS[order], counts
        budgets[key] = [[x["updates"], x["tokens"], x["padded_tokens"]] for x in result["steps"].values()]
        old, new = result["meta"]["order"]
        assert len(result["scores"]) == 3
        assert result["summary"] == summarize_run(result["scores"], [old, new], [2, 4], 4)
        assert views["tasks"].keys() == {old, new}
        data[key] = views["tasks"]
        metrics[key] = {}
        for task, rows in views["tasks"].items():
            identities = [(r["id"], r["group"], r["tokens"]) for r in rows]
            assert sample_units.setdefault(task, identities) == identities
            expected = sha256(json.dumps([x["id"] for x in rows], separators=(",", ":")).encode()).hexdigest()
            for depth in ("2", "4"):
                if kind == "memory":
                    nll = [r["by_depth"][depth][0] for r in rows]
                    reference_nll = old_teacher.setdefault((task, depth), nll)
                    assert all(math.isclose(a, b, rel_tol=1e-5, abs_tol=5e-6)
                               for a, b in zip(nll, reference_nll, strict=True))
                for stage in ("0", "1", "2"):
                    pts = result["scores"][stage][depth][task]
                    assert (pts["count"], pts["ids_sha256"]) == (len(rows), expected)
        for d in ("2", "4"):
            stats = result["summary"][d]
            metrics[key][d] = {"first_task_nll": micro_mean(data[key][old], d, 0),
                               "first_task_score": stats["per_task"][old]["acquired"],
                               "old_kl": micro_mean(data[key][old], d, 2), "bwt": stats["bwt"],
                               "new_nll": micro_mean(data[key][new], d, 1),
                               "new_score": stats["per_task"][new]["acquired"]}
        if kind == "memory":
            metrics[key]["protection"] = memory_audit(arm, common, memory["projections"])
        else:
            metrics[key]["routing"] = routing_audit(arm, reference, ROUTES[key])

    assert all(x == next(iter(budgets.values())) for x in budgets.values())
    contrasts = {}
    pairs = (("soft", "hard"), ("shared", "hard")) if kind == "routing" else (("tied", "activation"), ("tied", "diag"))
    for a, b in pairs:
        contrasts[f"{a}_minus_{b}"] = {
            d: paired_difference(data[a][old], data[b][old], d, 0 if kind == "routing" else 2) for d in ("2", "4")
        }
    out = {"order": order, "tasks": [old, new], "arms": metrics, "contrasts": contrasts, "training": budgets}
    if kind == "routing":
        reroutes = read(directory / "reroutes.json")
        assert reroutes["lineage"] == read(directory / "hard/readouts.json")["lineage"]
        for d in ("2", "4"):
            assert math.isclose(reroutes["nll"]["native_hard"][d], metrics["hard"][d]["first_task_nll"],
                                rel_tol=1e-5, abs_tol=5e-6)
        out["fixed_spectrum_nll"] = reroutes["nll"]
    else:
        out["protected_dimensions"] = [min(dims), max(dims)]
        out["capped_projections"] = caps
        out["parent_sha256"] = sha
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--kind", nargs="+", choices=("routing", "memory"), default=("routing", "memory"))
    parser.add_argument("--order", nargs="+", choices=("order1", "order2"), default=("order1", "order2"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    summary = {kind: {order: group(args.root / kind / order, order, kind) for order in args.order}
               for kind in args.kind}
    write_json(args.output, summary)
    print(f"Verified {len(args.kind) * len(args.order)} comparison groups.")


if __name__ == "__main__":
    main()
