import numpy as np
import pytest

from .comparisons import contrasts, mean_contrast, terminal, depth_interaction, cap_sensitivity
from .records import DEV
from .test_report import fake


def data():
    panels = {}
    for d in (3, 4):
        for k in DEV:
            panels["start", d, "dev", k] = fake([1, 0])
            for arm in ("seq-sft", "mixed-sft", "seq-rl", "mixed-rl"):
                v = [1, 0] if d == 3 or arm != "seq-sft" else [1, 1]
                items = fake(v)
                if k == "if" and arm == "seq-sft":
                    items[-1]["end"] = "length"
                panels[arm + "-192", d, "dev", k] = items
    return panels


def test_average_stratified():
    z = mean_contrast([(np.ones(3), np.zeros(3)), (np.zeros(6), np.zeros(6))])
    assert z["first"] == z["diff"] == z["low"] == z["high"] == 50
    assert z["n"] == 9 and z["win"] == 3 and z["tie"] == 6 and z["loss"] == 0
    with pytest.raises(ValueError):
        mean_contrast([])
    with pytest.raises(ValueError):
        mean_contrast([(np.ones(2), np.ones(3))])


def test_interactions():
    panels = data()
    a = terminal(panels)
    # 2 depths, 4 tasks + 1 equal-weight three-domain average, 2 objectives + 1 interaction
    assert len(a) == 30
    r = next(
        z
        for z in a
        if z["suite"] == "dev3" and z["depth"] == 4 and z["objective"] == "rl_gap_minus_sft_gap"
    )
    assert r["diff"] == -50 and r["n"] == 6
    matches = depth_interaction(panels)
    assert len(matches) == 15
    assert all(z["depth"] == 4 and z["reference"] == 3 for z in matches)
    assert all(z["diff"] == 50 for z in matches if z["objective"] == "sft")
    z = cap_sensitivity(panels)
    assert all(r["diff"] == 0 for r in z if r["suite"] == "if")
    assert next(
        r["diff"] for r in z if r["suite"] == "dev3" and r["depth"] == 4 and r["objective"] == "sft"
    ) == pytest.approx(100 / 3)
    del panels["mixed-rl-192", 4, "dev", "if"]
    assert {r["objective"] for r in terminal(panels) if r["suite"] == "dev3" and r["depth"] == 4} == {
        "sft"
    }


def test_must_pair_even_if_scores_match():
    panels = data()
    panels["seq-rl-192", 4, "dev", "math"].reverse()
    with pytest.raises(ValueError):
        contrasts(panels, 4, "dev", "math")


def test_skip_external_averages():
    panels = data()
    for (point, d, mode, suite), rows in list(panels.items()):
        if suite == "math" and d == 4:
            panels[point, d, "external", "math500"] = rows
    assert sum(r["mode"] == "external" for r in terminal(panels)) == 3


def test_compare_later_change_across_depth():
    from .comparisons import compare_windows

    panels = data()
    for d in (3, 4):
        for step in ("064", "128"):
            panels[f"seq-sft-{step}", d, "dev", "math"] = fake([0, 1])
    rows = compare_windows(panels)
    assert len(rows) == 3
    z = next(a for a in rows if a["quantity"] == "remaining")
    assert z["depth"] == 4 and z["reference"] == 3
    assert z["first"] == 50 and z["second"] == 0 and z["diff"] == 50
    assert z["win"] == 1 and z["loss"] == 0
    panels["start", 4, "dev", "math"].reverse()
    with pytest.raises(ValueError):
        compare_windows(panels)


def test_average_change_across_depth_preserves_domain_strata():
    from .comparisons import compare_windows

    panels = data()
    for d in (3, 4):
        for step in ("064", "128"):
            for k in DEV[:3]:
                panels[f"seq-sft-{step}", d, "dev", k] = fake([1, 0])
    rows = [r for r in compare_windows(panels) if r["suite"] == "dev3"]
    assert len(rows) == 1 and rows[0]["quantity"] == "net"
    assert rows[0]["diff"] == 50 and rows[0]["n"] == 6 and rows[0]["win"] == 3


def test_each_endpoint_against_common_start():
    from .comparisons import vs_start

    p = data()
    results = vs_start(p)
    assert len(results) == 40
    by_key = {(x["arm"], x["depth"], x["suite"]): x for x in results}
    item = by_key["seq-sft", 4, "dev3"]
    assert item["win"] == 3 and item["loss"] == 0 and item["diff"] == 50
    assert by_key["mixed-sft", 4, "math"]["diff"] == 0
    del p["seq-sft-192", 4, "dev", "math"]
    other = vs_start(p)
    assert not any(x["arm"] == "seq-sft" and x["depth"] == 4 and x["suite"] == "dev3" for x in other)


def test_interim_development_pairs_keep_time_and_order():
    from .comparisons import interim

    panels = data()
    assert interim(panels) == []
    for (p, d, m, k), rows in list(panels.items()):
        if p != "start":
            panels[p.replace("192", "064"), d, m, k] = rows
            if p.endswith("sft-192"):
                panels[p.replace("192", "128"), d, m, k] = rows
    results = interim(panels)
    first = [{k: v for k, v in r.items() if k != "step"} for r in results if r["step"] == 64]
    assert first == terminal(panels)
    assert len(results) == 40
    assert all(x["objective"] == "sft" for x in results if x["step"] == 128)
    panels["seq-rl-064", 3, "dev", "math"].reverse()
    with pytest.raises(ValueError):
        interim(panels)
