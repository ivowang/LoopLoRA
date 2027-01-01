import pytest

from .fixed_decode import jobs, validate_plan, make_root, lease
from .records import PUBLIC, ARMS, DEV


def test_registered_native_panels_and_pair_order():
    plan = {i: jobs(i) for i in range(4)}
    assert validate_plan(plan) == 107
    assert plan[0][0] == ("start", "external", "livecodebench_v6")
    assert sum(len(v) for v in plan.values()) == 13 * len(DEV) + 5 * len(PUBLIC)
    where = {p: shard for shard, items in plan.items() for p in items}
    for t in ("064", "128", "192"):
        for arm in ARMS[::2]:
            for k in DEV:
                a = (arm + "-" + t, "dev", k)
                b = (a[0].replace("seq-", "mixed-"), "dev", k)
                assert where[a] == where[b]
    plan[1].reverse()
    with pytest.raises(ValueError):
        validate_plan(plan)


def test_fixed_directory_isolated(tmp_path):
    for name in ("runs", "corpus", "eval"):
        (tmp_path / name).mkdir()
    root = make_root(tmp_path)
    assert root != tmp_path and (root / "runs").resolve() == tmp_path / "runs"
    assert make_root(tmp_path) == root
    (root / "eval").symlink_to(tmp_path / "eval")
    with pytest.raises(ValueError):
        make_root(tmp_path)


def test_refuse_two_engines_on_same_shard(tmp_path, monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
    with pytest.raises(ValueError), lease(tmp_path, 1):
        pass
    with lease(tmp_path, 0):
        with pytest.raises(BlockingIOError), lease(tmp_path, 0):
            pass
    with lease(tmp_path, 0):
        pass
