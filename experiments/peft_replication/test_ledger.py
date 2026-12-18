"""Match every reconstructed count against the independently planned exposure costs."""
import csv
import pytest
from .ledger import micro_count
from .protocol import ARMS, GRID, HERE, TAGS, lengths, plan


def test_packed_boundaries():
    assert micro_count("ouro-trace", [2048,1794]) == 1
    assert micro_count("ouro-trace", [2048,1795]) == 2
    assert micro_count("inkling-trace", [260]*9) == 2
    assert micro_count("inkling-crg", [130]*16) == 1
    assert micro_count("inkling-crg", [130]*15+[131]) == 2
    with pytest.raises(ValueError):
        micro_count("inkling-trace", [2049])


@pytest.mark.parametrize("tag", TAGS)
def test_all_planned_micros(tag):
    lens = lengths(tag)
    with (HERE/"diagnostics"/tag/"cost.csv").open() as f:
        planned = {(r["arm"],int(r["examples"])):int(r["microbatches"]) for r in csv.DictReader(f)}
    actual = {}
    for arm in ARMS:
        p = plan(tag,arm)
        total = 0
        for step, batch in enumerate(p.batches,1):
            total += micro_count(tag,(lens[t][j][0] for t,j in batch))
            if step in p.outputs:
                actual[arm,p.outputs[step]] = total
    assert len(actual) == len(GRID)*2
    assert actual == planned


@pytest.mark.parametrize("tag", TAGS)
@pytest.mark.parametrize("mode", ["cl","mixed"])
def test_scope_of_pilot_comparison(tag, mode, monkeypatch):
    from experiments.ouro_crg_full_sft.common import read
    from .ledger import pilot_prefix
    monkeypatch.setenv("REP_ROOT", str(HERE))
    data = read(HERE/"preflight"/tag/(mode+".json"))
    arm = "cl001" if mode=="cl" else "mixed"
    updates = [dict(x,g=i+1,init=data["initial"] if i==0 else None)
               for i,x in enumerate(data["batches"][:2])]
    pilot_prefix(tag,arm,updates)
    updates[1]["norm"] += 1
    if mode == "cl":
        pilot_prefix(tag,arm,updates)
    else:
        with pytest.raises(ValueError,match="prefix differs"):
            pilot_prefix(tag,arm,updates)
    updates[0]["tokens"] += 1
    with pytest.raises(ValueError,match="prefix differs"):
        pilot_prefix(tag,arm,updates)


def test_nested_first_task_records_and_factors():
    from .ledger import common_prefix
    a = [dict(g=1, batch="a", norm=.3), dict(g=2, batch="b", norm=.4)]
    b = [*a, dict(g=3, batch="c", norm=.2)]
    x = common_prefix((a, {1:"p",2:"q"}), (b, {1:"p",3:"r"}))
    assert x["matched_updates"] == 2 and x["matched_factor_steps"] == "1"
    x = common_prefix((a, {2:"q"}), (b, {3:"r"}))
    assert x["matched_factor_count"] == 0 and x["matched_factors_sha256"] is None
    with pytest.raises(ValueError, match="Different factors"):
        common_prefix((a, {1:"p"}), (b, {1:"other"}))
    b[1] = dict(b[1], norm=.400000000000001)
    with pytest.raises(ValueError, match="Different step"):
        common_prefix((a, {2:"q"}), (b, {3:"r"}))


def test_inkling_fisher_history_is_ordered_and_exact():
    import torch
    from .inkling_calibration import column_hash
    columns = [torch.full((2304, 24), float(i)) for i in range(24)]
    digest = column_hash(columns)
    assert digest == column_hash([m.T.contiguous().T for m in columns])
    assert digest != column_hash(columns[::-1])
    columns[0][0, 0] = -0.
    assert digest != column_hash(columns)
    with pytest.raises(ValueError, match="24 Inkling"):
        column_hash(columns[:-1])
    for invalid in (columns[0].double(), columns[0][:2048], torch.full_like(columns[0], torch.nan)):
        with pytest.raises(ValueError, match="Inkling Fisher"):
            column_hash([invalid, *columns[1:]])


def test_inkling_replay_requires_a_valid_serial_stage():
    from .inkling_calibration import replay
    for args in (("ouro-trace", "cl512", 1), ("inkling-crg", "mixed", 1),
                 ("inkling-trace", "cl001", 9), ("inkling-crg", "cl064", 0)):
        with pytest.raises(ValueError, match="Invalid Inkling boundary"):
            replay(*args)


def test_inkling_trace_c_stance_replay_identity():
    from experiments.ouro_crg_full_sft.common import read, sha
    from .protocol import SEED
    tag = "inkling-trace"
    data = read(HERE/"diagnostics"/tag/"cl512-01-replay.json")
    assert data["identity"] == sha(HERE/"preflight"/tag/"dependencies.json")
    assert data["code"] == sha(HERE/"inkling_calibration.py")
    assert data["loader"] == sha(HERE/"calibration_replay.py")
    assert data["tag"] == tag and data["arm"] == "cl512" and data["exact"]
    assert data["task"] == "C-STANCE" and data["step"] == 4579 and data["stage"] == 1
    assert data["matrices"] == 24 and data["seed"] == SEED*1009+8
    assert data["principal_calls"] == data["rows"]+1 == 129
    event, = data["replayed_fallbacks"]
    assert event["index"] == 17 and event["shape"] == [72,2304] and event["call"] == 56
    assert event["retained"] == pytest.approx(event["optimal_trace"], rel=1e-12)
