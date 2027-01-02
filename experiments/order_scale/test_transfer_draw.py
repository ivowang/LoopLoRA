import pytest
from .evaluate import (
    transfer_points,
    N,
    OTHER,
    home,
    folder,
    mode,
    collect_draw,
    stream_grades,
)


def test_scope(tmp_path, monkeypatch):
    monkeypatch.setenv("OS_ROOT", str(tmp_path))
    import itertools

    keys = [
        f"{s}-{obj}-{o}"
        for s, obj, o in itertools.product(
            (211, 307, 401), ("sft", "rl"), ("MCI", "RR", "MIX")
        )
    ]
    pts = transfer_points(["start", *keys])
    assert len(pts) == 19 and len(OTHER) == 10 and not set(OTHER) & set(N)
    assert all(k.endswith("@192") for k in pts[1:])
    assert all(mode(n) == "external" for n in OTHER)
    assert all(
        folder(k, "mmlu_pro").is_relative_to(home(k))
        and folder(k, "math500").is_relative_to(home(k, True))
        for k in pts
    )
    assert all(not folder(k, "math500").is_relative_to(home(k)) for k in pts)
    for bad in [
        "211-rl-MCI@064",
        "307-sft-MIC",
        "307-sft-MCI16",
        "307-rl-CIM@192",
        "101-rl-MCI@192",
    ]:
        with pytest.raises(ValueError):
            transfer_points([bad])


def test_external_chunks(monkeypatch):
    from . import evaluate as ev

    class D:
        def choose(self, rows):
            assert all(set(r) == {"p", "allow"} for r in rows)
            return [dict(ids=[1], end="choice") for _ in rows]

        def generate(self, rows, split, group, limit, temp):
            assert split == "external" and limit == 1024 and temp == 0 and group == 1
            return [dict(ids=[1, 0], end="stop") for _ in rows]

    rows = [dict(p=[j, 4], uid=str(j), domain="code") for j in range(17)]
    sizes = []

    def judge(batch, outs, tok, g):
        sizes.append(len(batch))
        for x in outs:
            x.update(score=False, status="wrong", empty=False)

    monkeypatch.setattr(ev, "score", judge)
    monkeypatch.setattr(
        ev, "panel", lambda *args: iter([dict(r, truth=True) for r in rows])
    )
    v = collect_draw(D(), "livecodebench_v6", rows)
    y = stream_grades(None, "livecodebench_v6", rows, v)
    assert sizes == [4, 4, 4, 4, 1] and len(y) == 17
    assert all("ids" not in x and not x["score"] for x in y)
    labelled = [dict(r, allow=[1, 3], truth={"answer": 0}) for r in rows]
    for name in ("arc_challenge_test", "arc_challenge_dev", "mmlu_pro"):
        assert collect_draw(D(), name, labelled)[0]["end"] == "choice"
    for cases in (v[:-1], v[::-1]):
        with pytest.raises(ValueError):
            stream_grades(None, "livecodebench_v6", rows, cases)
    monkeypatch.setattr(
        ev, "panel", lambda *args: iter([dict(r, p=[42]) for r in rows])
    )
    with pytest.raises(ValueError):
        stream_grades(None, "livecodebench_v6", rows, v)
