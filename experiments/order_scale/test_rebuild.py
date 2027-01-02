from .test_compare import example
from .rebuild import summarize, check_tables, transform


def test_summary():
    s = example()
    data = summarize(s, intervals=False)
    check_tables(s, data)
    assert len(data["endpoints"]) == 54 and len(data["paths"]) == 96
    assert len(data["order-range"]) == 28
    assert len(data["adjusted-stage"]) == 18
    assert all(len(r["metric"]) > 0 for r in data["tradeoffs"])
    assert len(data["position-effects"]) == 9


def test_fan():
    s = example()
    r = transform(s, intervals=False)
    assert len(r) == 21
    assert all(abs(a["difference"] - (a["early"] + a["later"])) < 3e-6 for a in r)
    # The two permutations learned the exact same first domain.
    for row in r:
        assert row["early"] == 0
