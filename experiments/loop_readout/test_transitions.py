import csv
from copy import deepcopy
import numpy as np
import pytest
from .transitions import FOLDER, tables, record, directions


def test_roundtrip():
    x = np.zeros((4, 4, 4), int)
    x[1, 2] = [6, 5, 4, 0]
    x[2, 0] = [7, 6, 3, 0]
    x[0, 1] = [4, 0, 5, 0]
    x[2, 2] = [4, 0, 0, 20]
    rows = record(x, "fixed", "all", "rl", 4)
    s, b = tables(rows)
    assert s[0]["total"] == sum(x.ravel())
    assert s[0]["flips"] == 23 and s[0]["net"] == -1
    assert s[0]["outside"] == 9 and s[0]["outside_flips"] == 5
    assert b[0]["outside"] == 9
    q = directions(rows)
    assert [(r["type"], r["net"]) for r in q] == [
        ("to_A", 3),
        ("from_A", -5),
        ("between_non_A", 1),
    ]
    with pytest.raises(ValueError):
        tables([*rows, rows[0]])
    bad = deepcopy(rows)
    bad[0]["both"] = 1
    with pytest.raises(ValueError):
        tables(bad)


def test_pilot_reference():
    with (FOLDER / "pilot-letter-counts.csv").open() as f:
        rows = list(csv.DictReader(f))
    s, _ = tables(rows, require_pilot=True)
    assert all(r["changed"] == 0 for r in s if r["readout"] == "layout")
    raw = next(
        r
        for r in s
        if r["scope"] == "all" and r["comparison"] == "rl" and r["readout"] == "fixed"
    )
    assert raw["net"] == -573 and raw["flips"] == 985 and raw["outside"] == 204
    with (FOLDER.parent.parent / "ouro-pilot/tables/mmlu-original.csv").open() as f:
        archived = list(csv.DictReader(f))
    for r in s:
        if r["scope"] != "all" or r["readout"] not in ("primary", "fixed", "original"):
            continue
        mode = "unshifted" if r["readout"] == "original" else r["readout"]
        src = {x["point"]: x for x in archived if x["version"] == mode}
        pair = [src[f"{arm}-{r['comparison']}-192"] for arm in ("seq", "mixed")]
        assert int(pair[0]["correct"]) - int(pair[1]["correct"]) == r["net"]
        assert (
            int(pair[0]["select_A"]) - int(pair[1]["select_A"])
            == r["to_A"] - r["from_A"]
        )
    p = directions(rows)
    for r in s:
        q = [
            d
            for d in p
            if all(d[k] == r[k] for k in ("readout", "scope", "comparison"))
        ]
        assert (
            sum(x["changed"] for x in q) == r["changed"]
            and sum(x["net"] for x in q) == r["net"]
        )
