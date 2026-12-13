from importlib import import_module
from pathlib import Path
from types import SimpleNamespace


DISPATCH = import_module("experiments.trace-crg-fisher234-rank8-ablation-seed11.dispatch")


def test_ablation_dispatch_counts_peer_training_before_prioritizing_evaluation(tmp_path, monkeypatch):
    ablation = tmp_path / "ablation"
    peer = tmp_path / "peer"
    leases = {}
    for root, benchmark, arm, gpu in ((ablation, "crg", "shared", 0),
                                      (peer, "crg", "looplora", 1), (peer, "trace", "looplora", 2)):
        lock = root / benchmark / arm / "train.gpu.lock"
        lock.parent.mkdir(parents=True)
        lock.touch()
        leases[lock] = gpu
    monkeypatch.setattr(DISPATCH.STUDY, "MAIN", tmp_path / "completed")
    monkeypatch.setattr(DISPATCH.STUDY.DISPATCH, "lease_gpu", leases.get)
    train = SimpleNamespace(depth=None, log=Path("train.log"))
    evaluate = SimpleNamespace(depth=4, log=Path("evaluate.log"))

    assert list(DISPATCH.JobOrder([train, evaluate], ablation, peer)) == [evaluate, train]
