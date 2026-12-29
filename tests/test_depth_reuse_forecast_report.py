"""Audit the forecast on CPU, including the exact records shipped with the report."""
import pytest


def test_recompute_both_old_means_from_individual_task_cells():
    from experiments.depth_reuse.forecast_report import scores

    cells = [dict(task="first", rows=1, tokens=3, ce=1.),
             dict(task="second", rows=2, tokens=9, ce=5.),
             dict(task="current", rows=2, tokens=7, ce=2.)]
    sample = dict(per_task=cells, old_ce=4., new_ce=2., old_tokens=12, new_tokens=7)
    panel = [("first", 1, 3), ("second", 2, 9), ("current", 2, 7)]
    assert scores(sample, panel) == dict(old_token=4., old_task=3., new=2.)
    with pytest.raises(ValueError, match="old_ce"):
        scores(dict(sample, old_ce=3.), panel)
    with pytest.raises(ValueError, match="panel"):
        scores(dict(sample, per_task=cells[::-1]), panel)


def test_macro_is_unweighted_and_ties_never_count_as_success():
    from experiments.depth_reuse.forecast_report import summarize

    rows = [dict(predicted=2., new=1., old_token=0., old_task=-1., budget=40., spent=40., response=20.),
            dict(predicted=1., new=0., old_token=3., old_task=0., budget=1., spent=1., response=.2),
            dict(predicted=0., new=-.25, old_token=-1., old_task=1., budget=1., spent=1., response=.2)]
    result = summarize(rows)
    assert result["new"] == .25
    assert result["median_new"] == 0.
    assert result["predicted"] == 1.
    assert result["old_token"] == pytest.approx(2 / 3)
    assert result["old_task"] == 0.
    assert result["share"] == pytest.approx(.3)
    assert result["agree"] == 1
    assert result["both"] == 0
    assert result["positive"] == dict(predicted=2, new=1, old_token=1, old_task=1)
    assert result["negative"] == dict(predicted=0, new=1, old_token=1, old_task=1)


def test_pairwise_contrast_matches_stages_and_checks_rank_reversals():
    from experiments.depth_reuse.forecast_report import contrast

    a = [dict(stage=i, predicted=3., new=1., old_token=-2., old_task=2.) for i in (2, 3, 4)]
    b = [dict(a[2], predicted=4., new=2.), dict(a[1], predicted=1.), dict(a[0], predicted=1., new=2.)]
    result = contrast(a, b)
    assert result["new"] == pytest.approx(-2 / 3)
    assert result["old_token"] == 0.
    assert result["positive"]["predicted"] == 2
    assert result["positive"]["new"] == 0
    assert result["negative"]["new"] == 2
    assert result["agree"] == 1
    with pytest.raises(ValueError, match="stage"):
        contrast(a, [b[1], b[1], b[0]])


def test_panel_reconstruction_includes_short_trace_task_and_uses_the_same_prefix():
    from experiments.depth_reuse.forecast_report import design

    crg = design("ouro-crg")
    assert crg[0]["inputs"] == 42148 and crg[1]["calibration_tokens"] == 269
    trace = design("ouro-trace")
    assert len(trace) == 8 and trace[5]["task"] == "NumGLUE-cm"
    assert len(trace[5]["panel"]) == 26
    for task in crg + trace:
        ids = set(task["panel"])
        assert len(ids) == len(task["panel"])
        assert len(set(task["cal"])) == 128
        assert not ids.intersection(task["cal"])


@pytest.fixture
def crg():
    from experiments.depth_reuse.forecast_report import REPORT, load

    return load(REPORT / "ouro-crg.json.gz")


def test_crg_includes_every_transition_mode_and_fraction(crg):
    from experiments.depth_reuse.forecast_report import audit

    rows = audit("ouro-crg", crg)
    assert len(rows) == 9 * 3 * 2
    item, = [r for r in rows if r["stage"] == 3 and r["mode"] == "ours" and r["fraction"] == 1e-5]
    assert item["predicted"] == pytest.approx(87.6629237180817)
    assert item["new"] == pytest.approx(.750598570731946)
    assert item["old_token"] == pytest.approx(-4.315502200807844)
    assert item["old_task"] == pytest.approx((.485670280456543 - 3.5575355529785155
                                              + .13456952571868896 - 7.559164047241211) / 2)


@pytest.mark.parametrize("path,value,error", [
    (("schedule",), "wrong", "schedule"),
    (("sources", "experiments/depth_reuse/forecast.py"), "wrong", "source"),
    (("signature",), "wrong", "checkpoint"),
    (("arm",), "wrong", "schedule"),
    (("weights",), "a"*64, "checkpoint"),
    (("task",), "base_conversion", "stage"),
    (("panel", 1, 5), -1, "panel"),
    (("calibration",), "wrong", "calibration"),
    (("calibration_tokens",), 99, "calibration"),
    (("replay", 0, "memory_matches"), 47, "replay"),
    (("replay", 0, "max_residual_error"), .1, "replay"),
    (("replay", 0, "inputs"), 1, "replay"),
    (("proposals", "ours", "core.0.q_proj", "effective_rank"), 3, "rank"),
    (("proposals", "ours", "core.0.q_proj", "blocked_fraction"), -.2, "geometry"),
    (("proposals", "tied", "core.0.q_proj", "gain"), 1e20, "optimum"),
    (("proposals", "ours", "core.0.q_proj", "cost"), 0., "cost"),
    (("results", 0, "mode"), "pooled", "mode"),
    (("results", 1, "fraction"), 1e-5, "mode"),
    (("results", 0, "predicted_gain"), 0., "predicted_gain"),
    (("results", 0, "new_delta"), -.01, "new_delta"),
    (("results", 4, "old_delta"), 0., "old_delta"),
    (("results", 2, "spent"), .1, "spent"),
    (("results", 1, "response"), 5., "response"),
    (("results", 0, "budget"), 10., "budget"),
    (("results", 0, "per_task", 0, "ce"), float("nan"), "task CE"),
    (("baseline", "per_task", 1, "tokens"), 999, "panel"),
    (("prompt",), "leaked text", "field"),
])
def test_reject_changed_or_inconsistent_evidence(crg, path, value, error):
    from experiments.depth_reuse.forecast_report import audit

    obj = crg["rows"][0]
    for field in path[:-1]:
        obj = obj[field]
    obj[path[-1]] = value
    with pytest.raises(ValueError, match=error):
        audit("ouro-crg", crg)


def test_reject_missing_transition_and_changed_history(crg):
    from experiments.depth_reuse.forecast_report import audit

    with pytest.raises(ValueError, match="incomplete"):
        audit("ouro-crg", dict(crg, rows=crg["rows"][:-1]))
    crg["rows"][1]["replay"][0]["weights"] = "b" * 64
    with pytest.raises(ValueError, match="replay"):
        audit("ouro-crg", crg)


def test_geometry_is_equal_weighted_across_q_and_v_not_averaged_over_modes(crg):
    from experiments.depth_reuse.forecast_report import geometry

    stage = crg["rows"][0]
    names = ["core.0.q_proj", "core.0.v_proj"]
    stats = geometry([stage], names)
    q, v = [stage["proposals"]["ours"][name] for name in names]
    assert stats["count"] == 2
    assert stats["ranks"] == [2., 2., 2.]
    for name in ("protected_dim", "blocked_fraction", "depth_dispersion", "coherence"):
        assert stats[name] == pytest.approx((q[name] + v[name]) / 2)
    assert stats["predicted"][0] == pytest.approx(sum(p["gain"] * (1e-5 * p["energy"])**.5
                                                        for p in (q, v)) / 2)


def test_rebuild_markdown_and_per_task_csv_offline(tmp_path, monkeypatch):
    import csv
    import shutil

    from experiments.depth_reuse.forecast_report import REPORT, run

    monkeypatch.delenv("DEPTH_REUSE_ROOT", raising=False)
    monkeypatch.delenv("LOOP_ADAM_ROOT", raising=False)
    with pytest.raises(ValueError, match="archive"):
        run(tmp_path)
    shutil.copy(REPORT / "ouro-crg.json.gz", tmp_path)
    run(tmp_path)
    run(tmp_path, check=True)
    index = (tmp_path / "README.md").read_text()
    for term in ("4/9", "3/9", "+0.1112", "-1.7057", "-1.1458", "FP32", "BF16", "48/48", "128"):
        assert term in index
    assert "中位数" in index and "-0.0654" in index
    assert "depth-reuse-ouro-packed-101" in index and "DEPTH_REUSE_ROOT" in index
    assert "ouro-trace.md" not in index
    detail = (tmp_path / "ouro-crg.md").read_text()
    assert "binary_matrix" in detail and "string_manipulation" in detail
    assert "0.7506" in detail and "-4.3155" in detail
    with (tmp_path / "ouro-crg-tasks.csv").open() as stream:
        cells = list(csv.DictReader(stream))
    assert len(cells) == 6 * sum(range(2, 11))
    for cell in cells:
        assert float(cell["gain"]) == pytest.approx(float(cell["before_ce"]) - float(cell["after_ce"]))
    (tmp_path / "ouro-crg.md").write_text("old report")
    with pytest.raises(ValueError, match="ouro-crg.md"):
        run(tmp_path, check=True)


def test_archived_records_have_receipts_and_no_text_or_machine_paths(crg, tmp_path):
    import gzip
    import json

    from experiments.depth_reuse.forecast_report import load

    encoded = json.dumps(crg)
    assert all(value not in encoded for value in ("prompt", "/root/", "/data0/", "/home/", "target_ids"))
    path = tmp_path / "changed.json.gz"
    path.write_bytes(gzip.compress(json.dumps(dict(crg, receipt="missing")).encode()))
    with pytest.raises(ValueError, match="receipt"):
        load(path)


def test_detect_missing_archive_when_outputs_remain(tmp_path):
    from experiments.depth_reuse.forecast_report import REPORT, run

    name = "ouro-crg.json.gz"
    (tmp_path / name).write_bytes((REPORT / name).read_bytes())
    (tmp_path / "ouro-trace.md").write_text("old data")
    with pytest.raises(ValueError, match="ouro-trace"):
        run(tmp_path)


def test_reject_unexpected_provenance_text_and_paths(crg):
    from experiments.depth_reuse.forecast_report import audit

    crg["checkpoints"][0]["closed"]["prompt"] = "text"
    with pytest.raises(ValueError, match="field"):
        audit("ouro-crg", crg)
    del crg["checkpoints"][0]["closed"]["prompt"]
    crg["manifest"]["path"] = "/machine/path"
    with pytest.raises(ValueError, match="field"):
        audit("ouro-crg", crg)


def test_distinguish_packed_training_from_ordinary_trace_and_check_frozen_source():
    from experiments.depth_reuse.forecast_report import training_kind

    native = dict(tag="ouro-trace", sources={"experiments/depth_reuse/train.py": "x"})
    assert training_kind(dict(native, tag="ouro-crg")) == "原生"
    with pytest.raises(ValueError, match="packed"):
        training_kind(native)
    packed = dict(native, compute="packed", sources={**native["sources"], "experiments/depth_reuse/packed.py": "y"},
                  packed_source="2d1757c8a9ad35ba480b3119109c9bae8bb3b64284c82f515e54c4b8103afceb")
    assert "packed" in training_kind(packed)
    for stale in (dict(packed, tag="ouro-crg"), dict(packed, packed_source="changed"),
                  dict(packed, sources=native["sources"]), dict(native, compute="packed")):
        with pytest.raises(ValueError, match="packed"):
            training_kind(stale)


def test_cross_terms_detect_net_cancellation_only_below_a_quarter():
    from experiments.depth_reuse import forecast_report as f
    rows=f.load(f.REPORT/'ouro-crg.json.gz')['rows']
    counts = f.destructive(rows)
    assert sum(counts)==48 and counts[6]==32
    q = {'blocked_fraction':1.,'coherence':.25}
    x = dict(a=q,b=dict(q,coherence=.21),c=dict(q,coherence=.26),
             d=dict(q,coherence=0.,blocked_fraction=0.))
    assert f.destructive([dict(proposals=dict(ours=x))])==[1]


def test_trace_requires_an_independent_snapshot_even_if_probe_and_own_receipt_agree():
    from experiments.depth_reuse.forecast_report import REPORT, load, audit

    evidence = load(REPORT / "ouro-trace.json.gz")
    assert len(audit("ouro-trace", evidence)) == 7*3*2
    evidence["checkpoints"][4]["weights"] = evidence["rows"][4]["weights"] = "a"*64
    for row in evidence["rows"][4:]:
        row["replay"][4]["weights"] = "a"*64
    with pytest.raises(ValueError, match="Changed archived TRACE checkpoint"):
        audit("ouro-trace", evidence)
