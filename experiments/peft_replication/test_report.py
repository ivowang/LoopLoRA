"""Archived CRG points are a numeric fixture, never part of the new measurements."""
import csv
from .protocol import HERE, GRID
from .report import first_reached, tables


def test_missing_and_repeated_threshold():
    s = [(1000, 2.), (2000, 6.), (4000, 5.), (8000, 5.5), (16000, 7.)]
    assert first_reached(s, 8) == (None, None)
    assert first_reached(s, 6) == (2000, "4000 8000")
    assert first_reached(s, 0) == (1000, "")


def test_archived_crg():
    base = HERE.parent/"ouro_peft_scaling"/"report"
    def read(name):
        with (base/f"{name}.csv").open() as f:
            return list(csv.DictReader(f))
    series = read("series")
    pairs = []
    for row in read("comparison"):
        if row["task"] == "mean":
            continue
        metric = dict(examples=int(row['examples']), task=row["task"], count=256, target_tokens=0, updates=0)
        a, b = (dict(metric, score_pct=float(row[x])) for x in ("mixed_pct","cl_pct"))
        pairs.append((a, b, {}))
    data = tables("inkling-crg", pairs)
    assert len(data["averages"]) == 10
    for k, r in enumerate(data["averages"]):
        assert r["examples"] == GRID[k]
        assert (r["mixed_pct"],r["sequential_pct"]) == tuple(float(x["mean_pct"]) for x in series[2*k:2*k+2])
        assert r["delta_pp"] == r["sequential_pct"] - r["mixed_pct"]
    assert data["averages"][7]["other_nine_delta_pp"] == data["averages"][8]["other_nine_delta_pp"]
    binary = {r["threshold_pct"] : r for r in data["thresholds"] if r['task'] == 'binary_alternation'}
    for count, ratio in ((100, .5), (183, 2)):
        assert binary[100*count/256]["exposure_ratio_mixed_over_sequential"] == ratio
    assert all(r["change_in_contribution_pp"] is None for r in data["comparison"][:10])


def test_preflight_files_are_not_the_earlier_prototypes():
    import json
    from experiments.ouro_crg_full_sft.common import sha
    from .inkling_recipe import MODULES
    for tag in ('inkling-crg', 'inkling-trace'):
        folder = HERE/'preflight'/tag
        identities = json.loads((folder/'dependencies.json').read_text())
        assert identities['checks']['softcap.json'] == sha(HERE/'diagnostics'/'inkling'/'softcap.json')
        assert identities['checks']['prefill.json'] == sha(folder/'prefill.json')
        for method in ('mixed', 'cl'):
            path = folder/f"{method}.json"
            assert identities['preflight'][path.name] == sha(path)
            pilot = json.loads(path.read_text())
            entry = pilot['recipe']
            assert entry['vocab_offload'] == tag.endswith('trace')
            assert entry['gate'] == entry['relative_bias'] == 'transformers'
            assert entry['transformers_sources'] == identities['transformers_sources']
            assert entry['code'] == {m:sha(HERE/f'{m}.py') for m in MODULES}
            assert entry['experts'] == 'grouped_mm' and entry['depth'] == 3
            assert pilot['restart_identical'] and pilot['merge_identical']


def test_display_matches_original_half_up():
    from .report import fmt
    assert fmt(-3.125, True) == "−3.13"
    assert fmt(3.125, True) == "+3.13"
    assert fmt(0., True) == "0.00"


def test_eos_empty_whitespace_and_cap_counts_overlap_as_intended():
    import pytest
    from .audit import response_counts
    def item(text, n, reason="stop"):
        return dict(prediction=text, generated_tokens=n, finish_reason=reason)
    xs = [item("", 1), item("", 2), item(" \n", 3), item("a", 1, "length"), item("\t", 1, "length")]
    assert response_counts(xs) == dict(first_eos=1, empty=2, whitespace_only=2, length_stops=2)
    with pytest.raises(ValueError, match="EOS"):
        response_counts([item("nonempty", 1)])


def test_fold_comparison_checks_all_tokens_and_both_eos_directions():
    import pytest
    from .first_token import compare
    xs = [3, 3, 2, 1]
    assert compare(xs, xs, [3, 2, 3, 1], 3) == dict(
        questions=4, identical=2, folded_first_eos=2, separate_first_eos=2, both_first_eos=1)
    with pytest.raises(ValueError, match="differs"):
        compare(xs, [3, 3, 1, 1], xs, 3)
    with pytest.raises(ValueError):
        compare(xs, xs, xs[:2], 3)


def test_no_chunk_check_keeps_row_order_and_pad_width():
    from .first_token import unchunked, PREFILL
    ix = list(range(127, -1, -1))
    old = [(ix, 257, 32), ([128], 330, None)]
    new = unchunked(old)
    assert all(c is None and len(j) * w <= PREFILL for j, w, c in new)
    pairs = lambda groups: [(row, w) for js, w, _ in groups for row in js]
    assert pairs(new) == pairs(old)


def test_archived_first_token_diagnostic_matches_scored_endpoints():
    from experiments.ouro_crg_full_sft.common import read, sha
    tag = "inkling-crg"
    check = read(HERE/"diagnostics"/tag/"first_token_1000.json")
    assert check["code"] == sha(HERE/"first_token.py")
    assert check["eos"] == 199999 and check["depth"] == 3 and check["examples"] == 1000
    with (HERE/"report"/tag/"scores.csv").open() as f:
        records = [r for r in csv.DictReader(f) if int(r["examples"]) == check["examples"]]
    assert len(records) == 20 and set(check["arms"]) == {"mixed","cl001"}
    assert len({d["inputs"] for d in check["arms"].values()}) == 1
    for r in records:
        d = check["arms"][r["arm"]]
        assert d["model"] == r["model"] and d["total"]["questions"] == 2560
        assert d["tasks"][r["task"]]["folded_first_eos"] == int(r["first_eos"])
        for k, v in d["total"].items():
            assert v == sum(t[k] for t in d["tasks"].values())


def test_whitespace_effect_compares_per_id_only_on_preset_trace_metrics():
    import pytest
    from .audit import whitespace_effect
    labels = [dict(target="A"), dict(target="B"), dict(target="C"), dict(target="D")]
    texts = [" A ", "\nB has a reason", "C", "\t "]
    exact, accuracy = whitespace_effect("FOMC", texts, labels)
    letter, science = whitespace_effect("ScienceQA", texts, labels)
    assert exact == letter == [0, 0, 1, 0]
    assert accuracy["trimmed_correct"] == 2 and accuracy["gained_after_trim"] == 1
    assert science["trimmed_correct"] == 3 and science["gained_after_trim"] == 2
    assert science["lost_after_trim"] == accuracy["lost_after_trim"] == 0
    with pytest.raises(ValueError, match="No whitespace check"):
        whitespace_effect("Py150", texts, labels)
