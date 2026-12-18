"""CPU guards for the isolated native run and its full exposure schedule."""
import csv
from types import SimpleNamespace

import pytest
from experiments.ouro_crg_full_sft.common import read, sha

from . import engine, ouro_native as native, preflight, train
from .exposure import pieces
from .ledger import micro_count
from .protocol import ARMS, GRID, HERE, lengths, plan
from .variant import archive_name, report_dir


def test_isolation(tmp_path, monkeypatch):
    tag = native.TAG
    monkeypatch.setenv("REP_ROOT", str(tmp_path))
    assert report_dir(tag).name == "ouro-trace-packed"
    assert archive_name(tag) == "ouro-trace"
    with pytest.raises(ValueError, match="initialized"):
        native.require_root()
    native.prepare()
    native.prepare()
    native.require_root()
    assert report_dir(tag).name == "ouro-trace"
    assert archive_name(tag) == "ouro-trace-native"
    assert report_dir("inkling-trace").name == "inkling-trace"
    assert archive_name("inkling-crg") == "inkling-crg"
    with native.session():
        assert train.Engine is preflight.Engine is native.NativeOuro
        assert train.initialize is preflight.initialize is native.native_backend
        code = train.code_id(tag)
        assert "ouro_native" in code and "ouro" not in code
        assert native.NativeOuro.calibrate is engine.Engine.calibrate
        assert native.NativeOuro.restore is engine.Engine.restore
    assert preflight.Engine is train.Engine is engine.Engine
    assert "ouro_native" not in train.code_id(tag)


@pytest.mark.parametrize("name", ["training","preflight","eval","identity"])
def test_refuse_old_artifacts(tmp_path, monkeypatch, name):
    monkeypatch.setenv("REP_ROOT", str(tmp_path))
    (tmp_path/name).mkdir()
    with pytest.raises(ValueError, match="new REP_ROOT"):
        native.prepare()
    assert not (tmp_path/native.MARKER).exists()


def test_native_limits_are_entire_padded_rows():
    tag = native.TAG
    cases = [([2048]*5,[4,1]), ([2048,1795],[2]), ([511]*16,[16]), ([1+512]*16,[15,1])]
    for lengths_in, expected in cases:
        batch = [SimpleNamespace(ids=range(n)) for n in lengths_in]
        parts = list(pieces(tag, batch, native=True))
        assert [len(x) for x in parts] == expected
        assert [ex for g in parts for ex in g] == batch
        assert micro_count(tag, lengths_in, native=True) == len(expected)


def test_all_native_prefixes_and_costs():
    tag = native.TAG
    with (HERE/"diagnostics"/native.ARCHIVE/"cost.csv").open() as f:
        costs = {(r["arm"],int(r["examples"])):r for r in csv.DictReader(f)}
    with (HERE/"diagnostics"/tag/"cost.csv").open() as f:
        previous = {(r["arm"],int(r["examples"])):r for r in csv.DictReader(f)}
    assert costs.keys() == previous.keys() and len(costs) == len(GRID)*2
    sizes = lengths(tag)
    total = 0
    for arm in ARMS:
        p = plan(tag, arm)
        micros = 0
        for g, group in enumerate(p.batches, 1):
            micros += micro_count(tag, (sizes[t][j][0] for t,j in group), native=True)
            if g in p.outputs:
                key = arm,p.outputs[g]
                new, old = costs[key], previous[key]
                assert int(new["microbatches"]) == micros
                assert new.keys() == old.keys()
                for k in new.keys()-{"microbatches","forward_positions","largest_microbatch_target_tokens"}:
                    assert new[k] == old[k]
        total += micros
    assert total == 251039


def test_reject_packed_rows_in_native_table(monkeypatch):
    from . import cross_model
    monkeypatch.setattr(cross_model, "read_table", lambda *args:[dict(training_path="packed")])
    with pytest.raises(ValueError, match="training implementations"):
        cross_model.points("ouro-trace")


def test_figure_uses_row_provenance_even_after_copy(tmp_path):
    from .figure import read_series
    source = HERE/"report"/"ouro-trace-packed"
    scores = (source/"scores.csv").read_text()
    comparison = (source/"comparison.csv").read_text()
    (tmp_path/"comparison.csv").write_text(comparison)
    (tmp_path/"scores.csv").write_text(scores)
    assert read_series(native.TAG, tmp_path)[2]
    (tmp_path/"scores.csv").write_text(scores.replace(",packed", ",native-sdpa", 1))
    with pytest.raises(ValueError, match="training paths"):
        read_series(native.TAG, tmp_path)
    (tmp_path/"scores.csv").write_text(scores)
    rows = list(csv.DictReader(comparison.splitlines()))
    rows[0]["mixed_pct"] = "99.99"
    with (tmp_path/"comparison.csv").open("w") as fp:
        out = csv.DictWriter(fp, fieldnames=rows[0].keys())
        out.writeheader()
        out.writerows(rows)
    with pytest.raises(ValueError, match="scored rows"):
        read_series(native.TAG, tmp_path)


def test_archived_native_pilots_and_source():
    folder = HERE/"preflight"/native.ARCHIVE
    proof = read(folder/"dependencies.json")
    assert proof["recipe"] == native.RECIPE
    assert proof["recipe"]["attention"] == "sdpa"
    assert proof["recipe"]["readouts"] == [2,2,3,3,4,4]
    assert set(proof["preflight"]) == {"mixed.json","cl.json"}
    paths = proof["sources"]
    assert not any(k.endswith(("/ouro.py","/precision.py")) for k in paths)
    for source in native.MODULES:
        assert paths[f"experiments/peft_replication/{source}.py"] == sha(HERE/f"{source}.py")
    previous = HERE/"preflight"/native.TAG
    reference = read(previous/"precision.json")
    for method, key in (("mixed","mixed-1"), ("cl","cl512-1")):
        name = f"{method}.json"
        p = read(folder/name)
        assert sha(folder/name) == proof["preflight"][name]
        assert p["recipe"] == proof["recipe"] and p["code"] == native.code_id(native.TAG)
        assert p["initial"] == read(previous/name)["initial"]
        assert p["merge_identical"] and p["restart_identical"]
        assert p["batches"][-3] == p["batches"][-2]
        first = p["batches"][0]
        assert first["ce"] == pytest.approx(reference[key]["scores"]["native"], abs=2e-6)
        assert first["micro"] == len(reference[key]["sizes"]["native"])
        if method == "cl":
            assert p["batches"][-1]["tokens"] == 4559 and p["batches"][-1]["micro"] == 1
            assert len(p["calibration"]) == 2 and p["batches"][-1]["reg"] > 0


def test_native_calibration_never_builds_the_packed_engine(tmp_path, monkeypatch):
    from pathlib import Path
    from . import calibration_replay, native_calibration
    model = object()
    previous = engine.Engine, engine.initialize, calibration_replay.write
    loader = sha(Path(calibration_replay.__file__))
    monkeypatch.setattr(native, "verify", lambda **kwargs:"identity")
    monkeypatch.setattr(native, "native_backend", lambda tag:model)

    def fake(arm, stage):
        assert engine.Engine is native.NativeOuro and engine.initialize(native.TAG) is model
        with pytest.raises(ValueError, match="Unexpected replay model"):
            engine.initialize("inkling-trace")
        calibration_replay.write(tmp_path/"proof.json",
                                 dict(tag=native.TAG, arm=arm, stage=stage, code=loader,
                                      matrices=48, exact=True))

    monkeypatch.setattr(calibration_replay, "replay", fake)
    native_calibration.replay("cl512", 3)
    assert previous == (engine.Engine, engine.initialize, calibration_replay.write)
    proof = read(tmp_path/"proof.json")
    assert proof["loader"] == loader and proof["identity"] == "identity"
    assert proof["code"] == sha(Path(native_calibration.__file__))



def test_native_and_packed_destination_guards(tmp_path, monkeypatch):
    from . import ledger, report
    from .variant import check_destination
    monkeypatch.setenv("REP_ROOT", str(tmp_path))
    opposite = HERE/"report"/native.TAG
    for variant in ("packed", "native"):
        if variant == "native":
            native.prepare()
            opposite = HERE/"report"/"ouro-trace-packed"
        check_destination(native.TAG, report_dir(native.TAG))
        check_destination(native.TAG, tmp_path/"scratch")
        with pytest.raises(ValueError, match="Wrong experiment output"):
            ledger.collect(native.TAG, opposite)
        with pytest.raises(ValueError, match="Wrong experiment output"):
            report.export(native.TAG, {}, opposite)
