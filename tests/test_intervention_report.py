from hashlib import sha256
from importlib import import_module
import json

import pytest

P = "experiments.loop-interventions-seed11"


def test_exact_record_lookup_rejects_ambiguous_or_absent_contrast():
    report = import_module(P + ".reading")
    rows = [
        {"scheme": "adjacent", "left": "joint", "metric": m, "mean": str(y)}
        for m, y in (("L", -0.12), ("G", 0.4))
    ]
    assert report.one(rows, left="joint", scheme="adjacent", metric="L") == rows[0]
    with pytest.raises(ValueError):
        report.one(rows, left="joint")
    with pytest.raises(ValueError):
        report.one(rows, scheme="terminal")


@pytest.mark.parametrize(
    "k,depth,forced,completions",
    [(7, 4, 3017, 71192), (9, 4, 3891, 101376), (7, 3, 2359, 71192), (9, 3, 3045, 101376)],
)
def test_aggregate_inventories_are_derived_from_task_counts(k, depth, forced, completions):
    report = import_module(P + ".reading")
    sizes = [128] * (k + 1)
    if k == 7:
        sizes[5] = 41
    totals, n, n_transfer = report.inventory(sizes, depth)
    assert totals == dict(directions=k, forced=forced, generation=k * 44, tangent=14 * k)
    assert n == completions and n_transfer == 19 * completions // 44


def test_median_rank_summary_skips_only_undefined_coefficients():
    report = import_module(P + ".reading")
    values = [{"rank_correlation": s} for s in ("1.0", "0", "", "0.3")]
    assert report.defined(values, "rank_correlation") == pytest.approx([1.0, 0.0, 0.3])
    with pytest.raises(ValueError):
        report.defined([{"metric": "NaN"}], "metric")


def test_support_and_multiplicative_terms_checked_before_display():
    report = import_module(P + ".reading")
    row = dict(L=1.0, U=2.0, per_energy=1.0, rho=0.5, residual=1.0, n=5, omitted=2)
    report.check_product(row, 7)
    with pytest.raises(ValueError):
        report.check_product(row | dict(L=0.999), 7)
    with pytest.raises(ValueError):
        report.check_product(row | dict(omitted=0), 7)
    report.check_product(dict(n=0, omitted=7), 7)


def test_binary_rates_use_original_correct_and_wrong_denominators_only():
    module = import_module(P + ".present")
    rows = [
        dict(metric="accuracy", n="4", original_pp="75", wrong="1", right="0"),
        dict(metric="accuracy", n="6", original_pp="16.66666666666667", wrong="1", right="3"),
        dict(metric="sari", n="200", original_pp="60", wrong="", right=""),
    ]
    assert module.flips(rows) == ("2/4", "3/6")
    assert module.flips(rows[-1:]) == ("—", "—")
    with pytest.raises(ValueError):
        module.flips([rows[0] | dict(wrong="4")])


def test_conditional_intervals_keep_sign_without_printing_negative_zero():
    module = import_module(P + ".present")
    assert module.interval({"mean": "-0.0", "lo": "-1.234", "hi": ".2"}, 2) == "0.00 [−1.23, 0.20]"
    assert module.interval({"n": "0"}, 3) == "—"
    assert module.fmt("", 5) == "—"
    assert module.fmt("-0.00003", 2) == "0.00"
    with pytest.raises(ValueError):
        module.fmt("inf", 2)


def test_markdown_tables_require_matched_columns():
    module = import_module(P + ".present")
    with pytest.raises(ValueError):
        module.table(["a", "b"], [["a"]])
    assert module.table(["t", "v"], [["a", 1]]).splitlines()[2] == "| a | 1 |"


def test_new_task_diagnostic_separates_format_failures_and_answer_accuracy():
    from types import SimpleNamespace
    import numpy as np

    t = import_module(P + ".tables")
    case = SimpleNamespace(
        bench="crg",
        i=1,
        k=2,
        tasks=("old", "new"),
        after={"raw": np.array([1, 1, 0, 1]), "joint": np.array([0, 0, 1, 1])},
        valid={"raw": np.ones(4), "joint": np.array([0, 1, 1, 1])},
        new={"zero": np.full(4, 3.0), "raw": np.full(4, 1.0), "joint": np.array([2.0, 0.5, 0.5, 0.5])},
        first_new={"raw": np.full(4, 1.0), "joint": np.full(4, 0.8)},
    )
    row = t.new_task(case, "joint")
    assert row["G_raw"] == 2.0
    assert row["G_delta"] == pytest.approx(0.125)
    assert row["first_delta"] == pytest.approx(0.2)
    assert row["median_delta"] == pytest.approx(0.5)
    assert row["down"] == 2 and row["up"] == 1 and row["delta_pp"] == -25.0
    assert row["down_with_gain"] == 1 and row["format_loss"] == 1 and row["valid"] == 3
    case.valid["joint"][2] = 0
    with pytest.raises(ValueError):
        t.new_task(case, "joint")
    del case.valid
    case.bench = "trace"
    assert t.new_task(case, "joint")["valid"] is None


def test_only_crg_next_task_has_per_question_format_indicators():
    f = import_module(P + ".facts")
    plan = f.expected(4, True, "without-fisher", bench="crg")
    assert plan["valid"] == plan["first_new"] == set(f.a.HEAD)
    assert "valid" not in f.expected(3, True, "without-fisher", bench="trace")
    for family in ("valid", "first_new"):
        assert family not in f.expected(4, True, "lora", bench="crg")
        assert family not in f.expected(3, False, "without-fisher", bench="crg")


def test_matched_old_score_decomposition_uses_identical_transitions_for_losses_and_gains():
    m = import_module(P + ".reading")

    def entry(metric, original, edited):
        return dict(
            metric=metric,
            left="joint",
            right="raw",
            n="2",
            switches="1 3",
            support="pair",
            goal="0.5",
            left_value=str(edited),
            right_value=str(original),
            mean=str(edited - original),
            lo=str(edited - original - 0.5),
            hi=str(edited - original + 0.5),
        )

    rows = [
        entry("old", 0.2, -0.3),
        entry("loss", 3, 1),
        entry("new", 4, 4),
        entry("L", 0.1, 0.02),
        entry("old", 2, 2) | dict(support="common"),
    ]
    result = m.score_balance(rows, 0.5)
    assert result["n"] == 2 and result["target"] == 4
    assert result["recovery"] == pytest.approx([3.2, 0.7])
    assert result["loss"] == pytest.approx([3, 1])
    assert result["kl"] == pytest.approx([0.1, 0.02])
    assert result["effect"] == pytest.approx([-0.5, -1.0, 0.0])
    for key, value in [("n", "3"), ("switches", "2 3"), ("left_value", "-1.0")]:
        with pytest.raises(ValueError):
            m.score_balance([rows[0], rows[1] | {key: value}, *rows[2:]], 0.5)
    with pytest.raises(ValueError):
        m.score_balance([*rows[:2], entry("new", 4, 6), rows[3]], 0.5)
    with pytest.raises(ValueError):
        m.score_balance([entry("old", -3.1, -0.3), *rows[1:]], 0.5)
    assert m.score_balance([r | dict(n="0", switches="") for r in rows], 0.5) is None


@pytest.mark.parametrize("name", ["history", "ordering"])
def test_source_and_published_titles_for_archived_diagnostics(name, tmp_path):
    report = import_module(P + ".reading")
    present = import_module(P + ".present")
    digest = sha256((report.HERE / f"{name}.py").read_bytes()).hexdigest()
    for group in report.GROUPS:
        receipt = report.OUT / name / group / "verification.json"
        assert json.loads(receipt.read_bytes())["implementation"] == digest
    present.write_supplement(name, report.load(report.OUT), tmp_path)
    assert (tmp_path / f"{name}.md").read_text() == (report.OUT / f"{name}.md").read_text()
