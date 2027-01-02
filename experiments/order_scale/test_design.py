import pytest
from .design import (
    Run,
    SEEDS,
    ORDERS,
    spec,
    batches,
    training,
    step_owner,
    budgets,
    timeline,
)

DATA = [
    dict(domain=d, uid=f"{d}-{i}") for d in ("math", "code", "if") for i in range(768)
]


def prompts(b):
    return [x["uid"] for x in b]


def test_design():
    runs = training()
    assert len(runs) == len(set(runs)) == 60
    assert all(Run.parse(r.key) == r for r in runs)
    assert len(ORDERS) == 6
    assert set(SEEDS) == {211, 307, 401}
    for bad in (
        "101-rl-MCI",
        "211-rl-CCM",
        "chr-rl-MCI",
        "211-sft-mix",
        "0307-rl-MCI",
        "307-ce-RR",
        "401-rl-MCI48",
        "211-rl-../r",
    ):
        with pytest.raises(ValueError):
            Run.parse(bad)
    for r in runs:
        row = spec(r)
        assert row["adapter_seed"] not in (101, 102)
        assert (
            row["batch"] == 12
            and row["depth"] == 4
            and row["lr"] == (5e-5 if r.rl else 2e-4)
        )
        assert row["seed"] == r.seed
        assert r.steps == max(timeline(r))
    assert sum(r.steps - r.shared for r in runs if r.rl) == (7 * 192 + 96) * 3


def test_paired_orders():
    for seed in SEEDS:
        runs = {r.order: r for r in training() if r.seed == seed and r.rl}
        sched = {name: batches(r, DATA) for name, r in runs.items()}

        def by_domain(batches, d):
            return [u["uid"] for b in batches for u in b if u["domain"] == d]

        mix, alt = sched["MIX"], sched["RR"]
        for r in runs.values():
            schedule = sched[r.order]
            assert len(schedule) == r.steps
            assert all(len(b) == 12 for b in schedule)
            assert schedule == batches(Run(seed, "sft", r.order), DATA)
            for d in ("math", "code", "if"):
                assert by_domain(schedule, d) == by_domain(mix, d)[: 4 * r.steps]
            if r.shared:
                assert schedule[: r.shared] == sched[r.parent.order][: r.shared]
                assert step_owner(r, r.shared) == r.parent
                assert step_owner(r, r.shared + 1) == r
            if r.order in ORDERS:
                assert sorted(map(prompts, schedule)) == sorted(map(prompts, alt))
        for i in range(0, 192, 3):
            assert sorted(sum(map(prompts, mix[i : i + 3]), [])) == sorted(
                sum(map(prompts, alt[i : i + 3]), [])
            )
        for n in (48, 96, 192):
            items = budgets(seed, "rl", n)
            assert len(items) == (8 if n == 192 else 3)
            assert all(n in timeline(r) for r in items)
            assert (
                len(
                    {
                        tuple(sorted(sum(map(prompts, sched[r.order][:n]), [])))
                        for r in items
                    }
                )
                == 1
            )


def test_seeds_and_validation():
    first = [batches(Run(s, "rl", "MCI"), DATA)[0] for s in SEEDS]
    assert len({tuple(prompts(x)) for x in first}) == len(first)
    for bad in (
        DATA[:-1],
        DATA[:-1] + DATA[:1],
        DATA[:-1] + [{"uid": "k", "domain": "math"}],
    ):
        with pytest.raises(ValueError):
            batches(Run(211, "rl", "MCI"), bad)
