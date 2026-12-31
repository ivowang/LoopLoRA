"""Regenerate every active training schedule in the receiving tree, then check every archived batch."""
import argparse
from contextlib import nullcontext
import json
import os
from pathlib import Path
import subprocess
import tempfile

if __package__:
    from .compare import digest
else:  # Worker executed with the isolated, pinned experiments package.
    from compare import digest


def plan_receipt(tag, family, width, budget, batches, files):
    step = seen = tokens = 0
    for f in files:
        record = json.loads(f.read_bytes())
        for u in record["updates"]:
            step += 1
            if (step > len(batches) or u.get("g", u.get("step")) != step
                    or u["batch"] != digest(batches[step-1])):
                raise ValueError(f"Different batch at {tag} {family} step {step}")
            tokens += u["tokens"]
            seen += len(batches[step-1])
        if int(f.stem) != record["step"] or step != record["step"] or seen != record["examples"]:
            raise ValueError("Different cumulative count")
    if step != len(batches) or seen != budget:
        raise ValueError("Not the complete matched segment")
    return dict(tag=tag, family=family, tasks=width, steps=step, examples=seen, tokens=tokens,
                schedule=digest(batches))


def worker(tag):
    from experiments.inflora_scaling import train
    from experiments.inflora_scaling import protocol as p
    from experiments.inflora_scaling.extra.runtime import short_inputs
    from experiments.inflora_scaling.plain.runtime import serial
    from experiments.ouro_crg_full_sft.common import read
    work = Path(os.environ["WORK"])
    source = work / "source"
    total = len(p.settings(tag)[2])
    p.check(p.REPO == work / "reproduction" and p.root() == work / "reproduction-runs", "Wrong plan source")
    jobs = [("inflora", n, None) for n in p.GRID]
    if tag == "ouro-crg":
        jobs += [("sequential_lora", n, total) for n in p.GRID]
        jobs += [(family, None, k) for family in ("prefix-lora", "extra-lora") for k in range(1, total)]
    for family, n, k in jobs:
        plain = family == "sequential_lora"
        context = serial(n) if plain else short_inputs() if family == "extra-lora" else nullcontext()
        with context:
            budget = None if plain else n
            folder, plan, labels = train.job(tag, budget, k)
            ident = train.manifest(tag, budget, k, plan, labels)
        original = source / "series/inflora-20261222" / folder.relative_to(p.root())
        previous = read(original / "manifest.json")
        # Host-specific pilot and code manifests have their own verification.
        def experiment(m):
            return {a: b for a, b in m.items() if a not in ("code", "pilot", "producer")}
        p.check(experiment(previous) == experiment(ident), f"Different training identity: {family} {n} {k}")
        files = sorted((original / "records").glob("*.json"))
        p.check(files and len(plan.batches) == read(original / "latest.json")["step"], "Incomplete run")
        stop = n if n else max(plan.outputs.values()) * k // total
        yield plan_receipt(tag, family, k or total, stop, plan.batches, files)
    # The four reused mixed controls were trained continuously. Stop the comparison
    # at 256k, including on Inkling TRACE where the original 512k tail is partial.
    n = p.GRID[-1]
    if tag == "ouro-crg":
        original = source / "mixed/motivation-handoff-b861352/scale-run/train/mixed"
        stop = p.crg.STEPS[n]
        batches = p.crg.plan("mixed")[:stop]
    else:
        name = "replication-ouro-native-20261218" if tag == "ouro-trace" else "replication-20261217"
        original = source / "mixed" / name / "training" / tag / "mixed"
        plan = p.rep.plan(tag, "mixed")
        p.check(plan.key == read(original / "manifest.json")["schedule"], "Different continuous mixture")
        stop, = [g for g, value in plan.outputs.items() if value == n]
        batches = plan.batches[:stop]
        original = original / "records"
    files = sorted((x for x in original.glob("*.json") if x.stem.isdigit() and int(x.stem) <= stop),
                   key=lambda x: int(x.stem))
    receipt = plan_receipt(tag, "mixed", total, n, batches, files)
    p.check(receipt["tokens"] == p.target(tag, n), "Mixed supervision mismatch")
    yield receipt


def main(check):
    from .archive import TAGS, DOCS, emit_csv
    work = Path(os.environ.get("WORK", Path.home() / "looplm-scaling")).resolve()
    jobs = []
    with tempfile.TemporaryDirectory(dir=work) as d:
        for tag in TAGS:
            target = Path(d) / f"{tag}.json"
            env = dict(os.environ, WORK=str(work), INF_ROOT=str(work / "reproduction-runs"),
                       PYTHONPATH=str(work / "reproduction"), CUDA_VISIBLE_DEVICES="", HF_HUB_OFFLINE="1",
                       PYTHONNOUSERSITE="1", OPENBLAS_NUM_THREADS="3", MKL_NUM_THREADS="3", OMP_NUM_THREADS="3",
                       REP_DATA=str(work / "source/audit/inputs"), E1_INPUT_ROOT=str(work / "source/audit/inputs"),
                       LOOPLORA_OURO_SNAPSHOT=str(work / "source/ouro"), INKLING_SNAPSHOT=str(work / "source/inkling"))
            py = work / f"venv-{tag.partition('-')[0]}/bin/python"
            subprocess.run([py, "-B", Path(__file__).resolve(), "--worker", tag, "--out", target],
                           env=env, cwd=work / "reproduction", check=True)
            current = json.loads(target.read_bytes())
            if len(current) != (37 if tag == "ouro-crg" else 10):
                raise ValueError("Incomplete schedule family")
            jobs.extend(current)
    emit_csv(DOCS / "replication/plans.csv", jobs, check)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--worker")
    cli.add_argument("--out", type=Path)
    cli.add_argument("--check", action="store_true")
    args = cli.parse_args()
    if args.worker:
        with args.out.open("x") as stream:
            json.dump(list(worker(args.worker)), stream)
    else:
        main(args.check)
