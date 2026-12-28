"""Synthetic questions only. No model, GPU, archive or development data required."""
import csv
import hashlib
import io
import json

import numpy as np
import pytest
from sklearn.metrics import average_precision_score


def row(q, *, arm="lora-adam", split="train", i=1, k=2, y=None, **kw):
    y = q % 2 if y is None else y
    return dict(dict(
        arm=arm, split=split, i=i, k=k, q=q, y=y, group=f"{split}-{i}-{q}",
        pos=0, length=2, eos=0, reachable=1, oo=2., on=-1. if y else 2., no=2.,
        nn=2., old_gap=1., now_gap=1., third_gap=-1., old_third=-2., current_c=0,
    ), **kw)


def example():
    return [row(j) for j in range(60)] + [
        row(j, split="dev", i=2, k=3, reachable=int(j < 12)) for j in range(20)
    ]


def pick(records, **where):
    result = [r for r in records if all(r[c] == value for c, value in where.items())]
    assert len(result) == 1, (where, result)
    return result[0]


def run(rows, *, extra=(), n_boot=16):
    from experiments.loop_continuation.forecast import run_forecast

    dev = {r["group"] for r in rows if r["split"] == "dev"}
    return run_forecast(rows, dev.union(extra), n_boot=n_boot)


def test_frozen_comparisons_and_denominators():
    rows = example()
    result = run(rows)
    assert result.keys() == {"fits", "predictions", "metrics", "rates"}
    json.dumps(result, allow_nan=False)
    for records in result.values():
        assert records and all(list(r) == list(records[0]) for r in records)

    metrics = result["metrics"]
    overall = pick(metrics, split="dev", subset="all", level="overall")
    assert (overall["n"], overall["events"], overall["scored_n"], overall["scored_events"]) == (20, 10, 20, 10)
    assert overall["ll_base"] == pytest.approx(np.log(2))
    assert overall["ap_base"] == .5
    assert overall["ap_on"] == 1.
    assert overall["dll_on"] == pytest.approx(overall["ll_base"] - overall["ll_on"])
    assert overall["dll_on_lo"] > 0
    assert overall["dap_on"] == .5
    assert overall["dll_no"] == pytest.approx(0)
    for comparison in ("both", "on_given_no", "flex_on"):
        assert overall[f"dll_{comparison}"] == pytest.approx(overall["dll_on"])
    assert overall["dll_no_given_on"] == pytest.approx(0)
    assert pick(metrics, split="dev", subset="reachable", level="task", i=2)["n"] == 12
    assert pick(metrics, split="dev", subset="all", level="stage", k=3)["events"] == 10
    assert pick(metrics, split="dev", subset="all", level="cell", k=3, i=2)["events"] == 10
    assert pick(metrics, split="dev", subset="all", level="cell", k=9, i=8)["n"] == 0
    rates = [r for r in result["rates"] if r["split"] == "dev" and r["level"] == "overall" and r["subset"] == "all"]
    assert pick(rates, condition="on<=0")["events"] == 10
    assert pick(rates, condition="on>0")["events"] == 0
    assert pick(rates, condition="on<oo")["n"] == 10
    assert pick(rates, condition="no<=0")["n"] == 0
    assert pick(rates, condition="no>=oo")["n"] == 20
    assert run(list(reversed(rows))) == result


def test_historical_training_only_whole_prompt_folds_and_global_dev_exclusion():
    group = "same prompt across multiple questions"
    rows = example() + [
        row(70, group=group, y=0), row(71, group=group, y=0),
        row(72, group="dev-2-1"), row(73, group="dev-without-eligible-position"),
        row(70, group=group, k=3, y=0), row(80, k=3, i=2),
        row(70, group=group, k=4, y=1),
        row(0, arm="inflora-penalty", k=2),
    ]
    before = run(rows, extra=["dev-without-eligible-position"])
    preds = before["predictions"]
    for q in (72, 73):
        item = pick(preds, split="train", q=q)
        assert item["status"] == "dev_overlap" and item["p_on"] is None
    assert pick(preds, split="train", q=70, k=2)["status"] == "no_history"
    target = pick(preds, split="train", q=70, k=3)
    assert target["status"] == "ok"
    fold = int(hashlib.sha256(group.encode()).hexdigest(), 16) % 5
    assert fold == target["fold"] == pick(preds, split="train", q=71)["fold"]
    fit = pick(before["fits"], arm="lora-adam", split="train", fold=fold, k=3)
    assert fit["train_n"] == sum(
        r["arm"] == "lora-adam" and r["split"] == "train" and r["k"] == 2
        and r["status"] != "dev_overlap" and r["fold"] != fold for r in preds
    )
    devfit = pick(before["fits"], arm="lora-adam", split="dev", k=3)
    assert (devfit["train_n"], devfit["train_max_k"]) == (62, 2)
    edited = [
        dict(r, on=100., nn=150., third_gap=3.) if r["q"] in (71, 72, 73, 80)
        or r["split"] == "dev" or r["k"] > 3 or r["arm"] == "inflora-penalty"
        else r for r in rows
    ]
    after = run(edited, extra=["dev-without-eligible-position"])
    assert pick(after["predictions"], split="train", q=70, k=3) == target


def test_ineligible_fits_and_sparse_cells_are_explicit_and_never_encoded_as_zero_ap():
    rows = [row(j, y=0) for j in range(10)] + [row(j, i=2, k=3) for j in range(10)]
    rows += [row(j, i=3, k=4, split="dev", y=0) for j in range(12)]
    rows += [row(j, i=4, k=5, split="dev", y=1) for j in range(12)]
    rows += [row(j, i=5, k=6, split="dev", y=int(j == 1)) for j in range(12)]
    result = run(rows)
    assert pick(result["predictions"], split="train", q=1, k=3)["status"] == "one_class"
    for k, events in ((4, 0), (5, 12), (6, 1)):
        rec = pick(result["metrics"], split="dev", subset="all", level="stage", k=k)
        assert (rec["scored_n"], rec["scored_events"]) == (12, events)
        assert rec["ap_base"] is None and rec["dll_on"] is None
        assert pick(result["predictions"], split="dev", q=0, k=k)["ll_on"] is not None
    pooled = pick(result["metrics"], split="dev", subset="all", level="overall")
    assert pooled["scored_n"] == 36 and pooled["ap_base"] is not None


def test_bootstrap_repeats_whole_prompts_and_handles_tied_scores():
    from experiments.loop_continuation.forecast import _evaluate, MODELS

    g = np.repeat(np.arange(14), np.arange(14) % 3 + 1)
    groups = [f"g{j:02d}" for j in g]
    y = (g % 2).astype(int)
    p = np.column_stack([.2 + .1 * ((g + j) % 5) for j in range(len(MODELS))])
    actual = _evaluate(y, groups, p, n_boot=51)
    rng = np.random.default_rng(101)
    delta_ll, delta_ap = [], []
    for _ in range(51):
        counts = np.bincount(rng.integers(0, 14, 14), minlength=14)
        idx = np.repeat(np.arange(len(g)), counts[g])
        loss = -np.log(np.where(y[idx, None], p[idx], 1 - p[idx]))
        delta_ll.append((loss[:, 0] - loss[:, 1]).mean())
        if len(np.unique(y[idx])) == 2:
            delta_ap.append(average_precision_score(y[idx], p[idx, 1]) - average_precision_score(y[idx], p[idx, 0]))
    for metric, values in (("dll_on", delta_ll), ("dap_on", delta_ap)):
        np.testing.assert_allclose([actual[metric + "_lo"], actual[metric + "_hi"]],
                                   np.quantile(values, [.025, .975]), atol=1e-12)
    assert actual["ap_draws"] == len(delta_ap)


def test_predeclared_features_and_training_only_hinges():
    from experiments.loop_continuation.forecast import _design

    train = [row(j, oo=2. + j, nn=1. + 2*j, on=3. + j, no=1. + j) for j in range(5)]
    test = [row(8, nn=60., oo=7., on=9., no=-4., i=2, k=4, reachable=0, current_c=1)]
    x, z = _design(train, test)
    assert x.shape[1] == z.shape[1]
    np.testing.assert_allclose(z[0, :11], [7, 60, 1, 1, -1, -2, 1, 0, 0, 2, 0])
    assert z[0, 11] == 2  # elapsed stages
    np.testing.assert_array_equal(z[0, 12:20], [0, 1, 0, 0, 0, 0, 0, 0])
    np.testing.assert_array_equal(z[0, 20:22], [2, -11])
    assert z[0, 22] == 4  # oo minus the training lower quartile, 7 - 3
    more = test + [row(9, oo=500.)]
    _, extra = _design(train, more)
    np.testing.assert_allclose(extra[0], z[0])


@pytest.mark.parametrize("bad", [dict(i=2), dict(k=10), dict(y=2), dict(group=""),
                                 dict(on=float("nan")), dict(pos=2), dict(reachable=2)])
def test_malformed_rows_are_never_silently_dropped(bad):
    with pytest.raises(ValueError):
        run([row(1, **bad)])


def test_cannot_reenter_risk_set_or_duplicate_an_observation():
    with pytest.raises(ValueError, match="duplicate"):
        run([row(0), row(0)])
    with pytest.raises(ValueError, match="first loss"):
        run([row(0, k=2, y=1), row(0, k=3, y=0)])


def test_audit_rows_roundtrip_through_csv_and_cannot_omit_observed_dev_groups():
    from experiments.loop_continuation.forecast import run_forecast

    rows = example() + [row(71, group="dev-without-eligible-position")]
    with pytest.raises(ValueError, match="all_dev_groups"):
        run_forecast(rows, set())
    result = run(rows, extra=["dev-without-eligible-position"])
    assert all("status" not in r for r in rows)
    records = result["predictions"]
    stream = io.StringIO()
    writer = csv.DictWriter(stream, fieldnames=list(records[0]))
    writer.writeheader()
    writer.writerows(records)
    stream.seek(0)
    audit = list(csv.DictReader(stream))
    excluded = {r["group"] for r in audit if r["status"] == "dev_overlap"}
    assert run(audit, extra=excluded) == result


def test_single_class_bootstrap_draw_keeps_log_loss_only():
    from experiments.loop_continuation.forecast import _evaluate, MODELS

    y = np.arange(10) % 2
    p = np.full((len(y), len(MODELS)), .5)
    s = _evaluate(y, list("abcdefghij"), p, n_boot=300)
    # With seed 101, draw 22 has only one class. Batch splitting must preserve it.
    assert (s["ll_draws"], s["ap_draws"]) == (300, 299)
    assert s["ap_base"] == .5
    assert s["dap_on_lo"] == s["dap_on_hi"] == 0
