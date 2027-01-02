"""Independent checks of logical views, exposure windows and aggregate denominators."""

import json
from statistics import mean

import pytest

from experiments.order_scale.design import DOMAINS, SEEDS, Run, batches
from .conftest import POOL, supervision


def one(rows, **where):
    (row,) = [r for r in rows if all(r[k] == v for k, v in where.items())]
    return row


@pytest.fixture(scope="module")
def report(baseline):
    from experiments.feedback_signal.report import reports

    return reports(baseline)


def test_full_grid_size_and_work_exclude_snapshot_double_counting(report):
    assert {key: len(rows) for key, rows in report.items()} == dict(
        schedules=4 * 14 * 4,
        quarters=4 * 14 * 3 * 4,
        positions=4 * 3 * 3,
        pairs=4 * 2 * 4 * 5,
        workloads=4 * 2 * 11,
    )
    rows = report["workloads"]
    for obj, draws in (("sft", 1), ("rl", 8)):
        all_runs = one(rows, seed="all", objective=obj, order="all")
        assert all_runs["trials"] == 30
        assert (all_runs["logical_steps"], all_runs["physical_steps"]) == (5040, 4320)
        assert all_runs["logical_answers"] == 60480 * draws
        assert all_runs["physical_answers"] == 51840 * draws
        assert all_runs["physical_active_s"] == 1080
        for order, steps in (("MIC", 192), ("MCI16", 48), ("MCI32", 96)):
            run = one(rows, seed=211, objective=obj, order=order)
            assert (run["logical_steps"], run["physical_steps"]) == (steps, steps * 2 // 3)
            assert run["logical_prompts"] == steps * 12
            assert run["shared_steps"] == steps // 3


def test_small_and_medium_mci_are_branches_but_rr_and_mix_are_snapshots(report, archive):
    for steps in (48, 96, 192):
        for order in ("MCI", "RR", "MIX"):
            branch = {48: "MCI16", 96: "MCI32", 192: "MCI"}[steps] if order == "MCI" else order
            actual = Run(211, "rl", branch)
            prompts = [r for batch in batches(actual, POOL)[:steps] for r in batch]
            groups = json.loads(archive[actual.folder / "groups.json"])[: steps * 12]
            for d in DOMAINS.values():
                row = one(report["schedules"], seed=211, steps=steps, schedule=order, domain=d)
                expected = [g for g in groups if g["domain"] == d]
                assert row["groups"] == 4 * steps
                assert row["tokens"] == sum(g["tokens"] for g in expected)
                assert row["sft_tokens"] == sum(supervision(p) for p in prompts if p["domain"] == d)
                assert row["successes"] == sum(g["wins"] for g in expected)
                for q in range(1, 5):
                    part = one(
                        report["quarters"],
                        seed=211,
                        steps=steps,
                        schedule=order,
                        domain=d,
                        quarter=q,
                    )
                    assert (part["first"], part["last"]) == ((q - 1) * steps + 1, q * steps)
                    window = expected[(q - 1) * steps : q * steps]
                    assert part["varied"] == sum(0 < g["wins"] < 8 for g in window)
                    assert part["tokens"] == sum(g["tokens"] for g in window)


def test_equal_position_weights_include_same_prefix_twice_without_independence_claim(report):
    rows = report["positions"]
    for d in DOMAINS.values():
        for position in (1, 2, 3):
            group = one(rows, seed="all", domain=d, position=position)
            assert group["groups"] == 3 * 2 * 768
            assert group["distinct_groups"] == 3 * 768 * (1 if position == 1 else 2)
            raw = [
                one(report["schedules"], seed=s, schedule=k, steps=192, domain=d)
                for s in SEEDS
                for k in group["orders"].split("+")
            ]
            assert len(raw) == 6
            assert group["varied_pct"] == pytest.approx(mean(r["varied_pct"] for r in raw))
            if position == 1:
                for r, alt in zip(raw[::2], raw[1::2], strict=True):
                    assert r["tokens"] == alt["tokens"] and r["c2"] == alt["c2"]


def test_same_question_pair_totals_match_each_exposure(report):
    for row in report["pairs"]:
        assert row["both"] + row["only_left"] + row["only_mix"] + row["neither"] == row["groups"]
        assert row["only_left"] == row["only_left_mix0"] + row["only_left_mix8"]
        assert row["only_mix"] == row["only_mix_left0"] + row["only_mix_left8"]
        if row["quarter"] == "all":
            key = dict(seed=row["seed"], steps=192, domain=row["domain"])
            left = one(report["schedules"], **key, schedule=row["left"])
            mix = one(report["schedules"], **key, schedule="MIX")
            assert row["net_pp"] == pytest.approx(left["varied_pct"] - mix["varied_pct"])
            assert row["both"] + row["only_left"] == left["varied"]
            assert row["both"] + row["only_mix"] == mix["varied"]


def test_partial_inputs_do_not_suggest_extra_budgets_or_sft(report, archive):
    from experiments.feedback_signal.report import reports
    from experiments.feedback_signal.source import extract

    partial = reports(extract(main_seed=211))
    assert not partial.get("positions")
    assert {r["seed"] for r in partial["schedules"]} == {211, "all"}
    assert len(partial["schedules"]) == 2 * 3 * 4
    assert all(r["sft_tokens"] == "" and r["steps"] == 192 for r in partial["schedules"])
    assert {r["schedule"] for r in partial["quarters"]} == {"RR", "MCI", "MIX"}
    for row in partial["schedules"]:
        assert row["n_seeds"] == 1
        original = one(
            report["schedules"], seed=211, steps=192, schedule=row["schedule"], domain=row["domain"]
        )
        assert row["tokens"] == original["tokens"]


@pytest.mark.parametrize(
    "corrupt",
    [
        "duplicate",
        "missing",
        "bad_owner",
        "left_margin",
        "mix_margin",
        "negative",
        "frequency",
        "token_cost",
        "sft",
        "work_header",
    ],
)
def test_recompute_rejects_inconsistent_anonymous_counts(complete, corrupt):
    from experiments.feedback_signal.report import reports

    hist, work = complete["histograms"], complete["work"]
    if corrupt == "duplicate":
        hist.append(hist[0])
    elif corrupt == "missing":
        work.pop()
    elif corrupt == "bad_owner":
        hist[0]["order"] = "MIC"
    elif corrupt.endswith("_margin"):
        row = next(r for r in complete["paired"] if r["varied_varied"] > 0)
        row["varied_varied"] -= 1
        row["zero_varied" if corrupt == "left_margin" else "varied_zero"] += 1
    elif corrupt == "negative":
        hist[0]["limit"] = -1
    elif corrupt == "frequency":
        hist[0]["c6"] += 1
    elif corrupt == "token_cost":
        hist[0]["tokens"] += 1
    elif corrupt == "sft":
        row = next(r for r in work if r["objective"] == "sft" and r["order"] == "MIX")
        row["tokens"] += 1
        row["inputs"] += 1
    else:
        work[0]["uid"] = "extra"
    with pytest.raises(ValueError):
        reports(complete)


@pytest.mark.parametrize("order,ends", [("IMC", (16, 32)), ("RR", (144, 192)), ("MIX", (144, 192))])
def test_sft_cost_cannot_move_between_matched_windows(complete, order, ends):
    from experiments.feedback_signal.report import reports

    for step, delta in zip(ends, (1, -1), strict=True):
        row = one(complete["work"], seed=211, objective="sft", order=order, end_step=step)
        row["tokens"] += delta
        row["inputs"] += delta
    with pytest.raises(ValueError, match="supervision"):
        reports(complete)


@pytest.mark.parametrize("delta", [1, 8])
def test_partial_prompt_cost_still_matched_without_sft(archive, delta):
    from experiments.feedback_signal.report import reports
    from experiments.feedback_signal.source import extract

    data = extract(main_seed=211)
    row = one(data["work"], seed=211, objective="rl", order="MIX", end_step=16)
    row["inputs"] += delta
    with pytest.raises(ValueError, match="prompt"):
        reports(data)
