"""Construct sealed synthetic trajectories in memory. No model, source corpus or replies."""

from copy import deepcopy
from hashlib import sha256
from pathlib import Path

import pytest

from experiments.order_scale.design import (
    DOMAINS,
    batches,
    fork_at,
    path,
    prompt_order,
    sampling,
    step_owner,
    training,
)
from experiments.posttraining.common import digest, encode


POOL = [
    dict(uid=f"private-{key}-{i}", domain=domain)
    for key, domain in DOMAINS.items()
    for i in range(768)
]


def supervision(g):
    return {"math": 130, "code": 70, "if": 30}[g["domain"]] + int(g["uid"].split("-")[-1]) % 20


def encoded(data):
    return (encode(data) + "\n").encode()


def outcomes(groups):
    n = len(groups)
    return dict(
        all_wrong=sum(g["wins"] == 0 for g in groups) / n,
        all_right=sum(g["wins"] == 8 for g in groups) / n,
        mixed=sum(0 < g["wins"] < 8 for g in groups) / n,
        reward=sum(g["wins"] for g in groups) / (8 * n),
    )


def add_run(files, run):
    schedule = batches(run, POOL)
    draws = 8 if run.rl else 1
    config = dict(
        arm=run.key,
        steps=run.steps,
        shared=run.shared,
        parent=run.parent.key if run.parent else None,
        order=digest(prompt_order(schedule)),
        warm="warm",
        code="code",
        corpus="corpus",
        verifier="verifier",
        model="model",
        initial=f"init-{run.seed}",
        settings=dict(
            group=draws,
            batch=12,
            seed=run.seed,
            adapter_seed=run.seed + 1,
            engine_seed=101,
            objective="grpo" if run.rl else "ce",
            limit=1024,
            sampling_stream=sampling(run.seed) if run.rl else None,
        ),
    )
    rows, groups = [], []
    for t, prompts in enumerate(schedule, 1):
        owner = step_owner(run, t)
        row = dict(
            arm=owner.key,
            step=t,
            step_s=0.25,
            adapter=f"{owner.key}-{t}",
            prompts=[r["uid"] for r in prompts],
            counts={d: sum(r["domain"] == d for r in prompts) for d in DOMAINS.values()},
        )
        if run.rl:
            block = []
            for r in prompts:
                i = int(r["uid"].split("-")[-1])
                rnd = (i * 479 + t * 73 + run.seed * 13 + sum(map(ord, owner.order))) % 100
                wins = 0 if rnd < 30 else 8 if rnd > 80 else rnd % 7 + 1
                limited = int(i % 63 == 0)
                block.append(dict(**r, wins=wins, tokens=2048 + rnd, limit=limited))
            groups.extend(block)
            row.update(
                **outcomes(block),
                tokens=sum(g["tokens"] for g in block),
                truncation=sum(g["limit"] for g in block) / 96,
                domains={
                    d: outcomes([g for g in block if g["domain"] == d])
                    for d, n in row["counts"].items()
                    if n
                },
            )
        else:
            row.update(tokens=sum(supervision(g) for g in prompts))
        row.update(inputs=row["tokens"] + draws * sum(5 + supervision(r) for r in prompts))
        rows.append(row)
        p = path(run, t)
        assert files.setdefault(p, encoded(row)) == encoded(row)

    def summary(journal):
        return dict(
            completed=len(journal),
            tokens=sum(r["tokens"] for r in journal),
            inputs=sum(r["inputs"] for r in journal),
            active_s=sum(r["step_s"] for r in journal),
        )

    seal = dict(
        signature=config,
        steps=digest(rows),
        adapter=rows[-1]["adapter"],
        branches={str(i): "state" for i in fork_at(run)},
    )
    audit = dict(
        arm=run.key,
        signature=digest(config),
        initial=config["initial"],
        order=config["order"],
        trajectory=seal["steps"],
        shared=run.shared,
        physical=summary(rows[run.shared :]),
        **summary(rows),
    )
    if run.rl:
        payload = encoded(groups)
        audit.update(groups=sha256(payload).hexdigest(), replayed=8 * len(groups))
        files[run.folder / "groups.json"] = payload
    for name, data in (("audit", audit), ("complete", seal), ("config", config)):
        files[run.folder / f"{name}.json"] = encoded(data)


@pytest.fixture(scope="session")
def synthetic():
    root = Path(__file__).parent / ".private" / "in-memory"
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("OS_ROOT", str(root))
        files = {}
        for r in training():
            add_run(files, r)
    return root, files


def mount(monkeypatch, synthetic):
    root, baseline = synthetic
    files = baseline.copy()
    original = Path.read_bytes

    def read(name):
        if name.is_relative_to(root):
            if name not in files:
                raise FileNotFoundError(name)
            return files[name]
        return original(name)

    monkeypatch.setenv("OS_ROOT", str(root))
    monkeypatch.setattr(Path, "read_bytes", read)
    return files


@pytest.fixture
def archive(monkeypatch, synthetic):
    return mount(monkeypatch, synthetic)


@pytest.fixture(scope="session")
def baseline(synthetic):
    from experiments.feedback_signal.source import extract

    with pytest.MonkeyPatch.context() as patch:
        mount(patch, synthetic)
        return extract()


@pytest.fixture
def complete(baseline):
    return deepcopy(baseline)
