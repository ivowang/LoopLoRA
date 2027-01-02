import pytest
from .extract import scored, proof_check
from .panels import MMLU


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
