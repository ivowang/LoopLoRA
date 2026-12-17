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
