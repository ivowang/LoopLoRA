"""The writing index must have one row per run, including shared controls only once."""

from collections import Counter
import csv
import io
import json

import pytest

from experiments import result_index as index


def test_index_counts_and_published_matrices():
    text = index.render()
    assert text == index.OUTPUT.read_text()
    rows = list(csv.DictReader(io.StringIO(text)))
    assert len({(r["model"], r["benchmark"], r["archive_key"]) for r in rows}) == 72
    assert len({r["matrix"] for r in rows}) == 72
    assert Counter(r["role"] for r in rows) == {
        "baseline": 32, "capacity": 4, "ours": 4, "combination": 8,
        "readout_control": 8, "path_control": 12, "offline": 4,
    }
    for r in rows:
        assert (index.ROOT / r["matrix"].split("#")[0]).is_file()
        assert r["depth"] == ("4" if r["model"] == "Ouro" else "3")
        assert r["seed"] == "11"
        assert bool(r["lora_rank"]) == (r["method"] not in ("HiDe-Prompt", "CODA-Prompt", "Ours"))
        assert 0 < float(r["final"]) <= 100
        for name in ["immediate", "acquisition", "bwt", "fwt"]:
            assert bool(r[name]) == (r["role"] != "offline")
        for name in ["prediction_mnat", "refinement_mnat", "terminal_kl_mnat"]:
            assert bool(r[name]) == (r["role"] not in ("offline", "ours", "combination"))
        if r["role"] in ("ours", "combination"):
            assert r["method"] == index.TRAJECTORY.working_memory.LABELS[r["archive_key"]]
            assert r["lora_rank"] == ("" if r["role"] == "ours" else "8")
        if r["role"] != "offline":
            k = 8 if r["benchmark"] == "TRACE" else 10
            later = (k - 1) * float(r["bwt"]) / k
            assert float(r["final"]) == pytest.approx(float(r["immediate"]) + later, abs=2e-6)
    ff = [r for r in rows if r["method"] == "Final Fisher"]
    mdf = [r for r in rows if r["method"] == "Multi-depth Fisher" and r["role"] == "baseline"]
    assert [r["lora_rank"] for r in ff + mdf] == ["8"] * 8
    assert [round(float(r["final"]), 3) for r in ff] == [56.849, 44.725, 65.884, 47.8]
    assert [round(float(r["refinement_mnat"]), 2) for r in ff] == [14.21, 5.24, 6.44, 4.26]
    assert [round(float(r["refinement_mnat"]), 2) for r in mdf] == [23.94, 3.56, 7.07, 3.05]


def test_contradictory_repeated_drift_observation_is_rejected(tmp_path):
    p = tmp_path / "cells.csv"
    fields, first, *_ = index.DRIFT[0].read_text().splitlines()
    row = next(csv.DictReader([fields, first]))
    row["R"] = "0.0000001"
    p.write_text(fields + "\n" + ",".join(row.values()) + "\n")
    with pytest.raises(ValueError, match="Conflicting"):
        index.drift_cells([index.DRIFT[0], p])


@pytest.mark.parametrize("field", ["model", "rank", "seed", "train_depth", "auxiliary_depth_weight", "order", "estimator"])
def test_path_control_metadata_must_match_exported_fields(tmp_path, monkeypatch, field):
    source = index.DRIFT[-1].parent / "ouro-trace/final-local.json"
    document = json.loads(source.read_bytes())
    order = list(document["order"])
    if field == "order":
        document["order"].reverse()
    elif field == "estimator":
        document["run"]["estimator"]["estimator"] = "multi-local"
    else:
        document["run"]["config"][field] = -1
    target = tmp_path / "ouro-trace/final-local.json"
    target.parent.mkdir()
    target.write_text(json.dumps(document))
    monkeypatch.setattr(index, "DRIFT", (tmp_path / "cells.csv",))
    with pytest.raises(ValueError, match="Mismatched path control"):
        index.path_control("ouro", "trace", 4, "final-local", order)
