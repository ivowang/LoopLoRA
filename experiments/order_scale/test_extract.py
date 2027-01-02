import pytest
from .extract import scored, proof_check
from .panels import MMLU


def test_duplicate_family_certification():
    from .extract import verify_reorders

    a = dict(question="  abc", options=["foo", "bar", "baz"], answer_index=0)
    b = dict(question="abc", options=["baz", "foo", "bar"], answer_index=1)
    c = dict(question="abc", options=["bar", "foo"], answer_index=0)
    assert verify_reorders([a, b, c], 1, 1)[0] == verify_reorders([a, b, c], 1, 1)[1]
    for wrong in (
        a,
        dict(b, answer_index=0),
        dict(b, answer_index=2),
        dict(b, options=["bar", "baz", "hey"]),
    ):
        with pytest.raises(ValueError):
            verify_reorders([a, wrong, c], 1, 1)
    with pytest.raises(ValueError):
        verify_reorders([a, b, b, c], 1, 1)


def test_select():
    z = [
        dict(
            uid=str(i),
            score=i == 0,
            status="pass" if i == 0 else "wrong",
            end="choice",
            n_tokens=1,
            choice=i,
        )
        for i in range(4)
    ]
    y, a = scored(z, MMLU, ["0", "1", "2", "3"], [0, 0, 0, 2])
    assert y == [True, False, False, False] and a == [1, 0, 0, 0]
    with pytest.raises(ValueError):
        scored(z[::-1], MMLU, ["0", "1", "2", "3"], [0, 0, 0, 2])
    with pytest.raises(ValueError):
        scored(z, MMLU, ["0", "1", "2", "3"], [0, 1, 0, 2])
    with pytest.raises(ValueError):
        scored(z, MMLU, ["0", "1", "2", "3"], [1, 0, 0, 2])


def test_proof():
    cfg = dict(warm="w", qkv="t")
    info = dict(
        settings={
            "weights": cfg,
            "point": "p",
            "suite": "math",
            "depth": 4,
            "mode": "dev",
            "group": 1,
            "temperature": 0.0,
            "length": 1024,
        }
    )
    x = dict(n=96, hash="h", success=32)
    assert proof_check("p", "math", cfg, x, "h", info, 32)
    for bad in [dict(x, hash="y"), dict(x, success=31), dict(x, n=97)]:
        with pytest.raises(ValueError):
            proof_check("p", "math", cfg, bad, "h", info, 32)
    with pytest.raises(ValueError):
        proof_check("p", "math", dict(cfg, qkv="y"), x, "h", info, 32)
