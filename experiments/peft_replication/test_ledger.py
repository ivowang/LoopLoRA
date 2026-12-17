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
