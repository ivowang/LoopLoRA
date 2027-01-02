"""No identifiers or model output are released with the draw-count summaries."""

from copy import deepcopy

import pytest
from .test_repeated import fixtures


def synthetic():
    groups = [
        dict(uid=f"private-q-{i}", wins=i % 9, domain="math", tokens=8, limit=0)
        for i in range(12)
    ]
    outs = [
        dict(uid=row["uid"], sample=j, score=j < row["wins"], ids=[12345678], end="stop")
        for row in groups
        for j in range(8)
    ]
    return groups, outs


def test_recover_eight_draws_in_order():
    from .repeat_source import decode_flags

    g, o = synthetic()
    a = decode_flags(g, o)
    assert len(a) == 12 and a[2] == (True, True, False, False, False, False, False, False)
    for bad in [
        dict(score=1),
        dict(sample=0),
        dict(uid="other"),
        dict(score=False),
        dict(ids=[]),
        dict(end="length"),
    ]:
        copied = deepcopy(o)
        copied[17].update(bad)
        with pytest.raises(ValueError):
            decode_flags(g, copied)


def test_disallow_truncated_batch():
    from .repeat_source import decode_flags

    g, o = synthetic()
    with pytest.raises(ValueError):
        decode_flags(g[:-1], o)
    with pytest.raises(ValueError):
        decode_flags(g, o[:-1])


def test_release_roundtrip(tmp_path):
    from .repeat_report import read_counts, publish

    data = fixtures()
    publish(data, tmp_path, False)
    rebuilt = read_counts(tmp_path)
    assert data == rebuilt
    publish(rebuilt, tmp_path, True)
    file = tmp_path / "tables" / "directions.csv"
    file.write_bytes(file.read_bytes() + b" ")
    with pytest.raises(ValueError):
        publish(rebuilt, tmp_path, True)


def test_dont_read_unrecognized_columns(tmp_path):
    from .repeat_report import read_counts, publish

    publish(fixtures(), tmp_path, False)
    file = tmp_path / "counts" / "paired-draws.csv"
    file.write_bytes(b"uid," + file.read_bytes())
    with pytest.raises(ValueError):
        read_counts(tmp_path)
