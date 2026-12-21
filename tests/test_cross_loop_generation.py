from importlib import import_module
import numpy as np
import pytest

gen = import_module("experiments.cross-loop-prediction-seed11.generate")


def test_only_assigned_matches_no_borrowing_between_folds():
    log = []

    class Fake:
        def set_probe(self, probe, alpha):
            self.scale = alpha
            assert probe is not None or alpha == 0.0

        def predict(self, rows, task):
            log.append((task, self.scale, [r["id"] for r in rows]))
            return ["X"] * len(rows), ["stop"] * len(rows)

    rows = {t: [dict(id=t + str(i)) for i in range(4)] for t in ("old", "new")}
    fold = np.array([0, 2, 1, 3, 3, 0, 1, 2])
    calls = gen.decode_panel(Fake(), rows, fold, "probe", [1, 0, None, 0.5])
    assert [r and r["id"] for r in calls] == ["old0", None, "old2", "old3", "new0", "new1", "new2", None]
    assert [(t, a) for t, a, _ in log] == [(t, a) for a in [1, 0, 0.5] for t in rows]
    assert log[3][2] == ["new2"]
    assert all(x is None for x in gen.decode_panel(Fake(), rows, fold, "probe", [None] * 4))


def test_regrade_detects_missing_and_reordered_predictions(monkeypatch):
    fold = np.array([3, 1, 0, 2])
    rows = {"t": [dict(id=str(i)) for i in range(4)]}
    raw = [dict(id=str(i), prediction=str(i), finish_reason="stop") if i != 2 else None for i in range(4)]

    def score(task, rows, items):
        assert [x["id"] for x in rows] == [x["id"] for x in items]
        return np.asarray([float(x["prediction"]) / 10 for x in items]), {}

    monkeypatch.setattr(gen.native, "score", score)
    a, points = gen.grade(rows, fold, [None, 0.1, 0.1, 0.1], raw)
    np.testing.assert_allclose(a, [0.0, 0.1, np.nan, 0.3])
    with pytest.raises(ValueError):
        gen.grade(rows, fold, [0.1] * 4, raw)
    with pytest.raises(ValueError):
        gen.grade(rows, fold, [None, 0.1, 0.1, 0.1], raw[::-1])


def test_integrity_guard_rejects_foreign_curve_or_reordered_fold():
    matches = [dict(fold=i, alpha=0.1) for i in range(4)]
    item = dict(matches=matches, anchor="a", name="paired")
    assert gen.scales(item, "paired", "a") == [0.1] * 4
    for corrupt in [
        dict(anchor="b"),
        dict(matches=matches[::-1]),
        dict(name="state"),
        dict(matches=matches[:3] + [dict(fold=3, alpha=-1)]),
    ]:
        with pytest.raises(ValueError):
            gen.scales(item | corrupt, "paired", "a")


def test_replay_requires_continuous_path_and_correct_held_masks():
    fold = np.tile(np.arange(4), 2)
    task = np.repeat([0, 1], 4)
    kl = np.repeat(np.array(gen.ev.GRID)[:, None], 8, axis=1)
    matches = [gen.ev.choose(kl, task, fold, i, lambda x, f: np.full(8, x)) for i in range(4)]
    rec = dict(matches=matches, grid=list(gen.ev.GRID))
    panel = dict(kl=kl, gain=kl, held_kl=kl[-1].copy(), held_gain=kl[-1].copy())
    gen.replay(task, fold, rec, panel)
    for change in ({"alpha": 0.13}, {"alpha": None}, {"trials": []}, {"trials": [[0.02, 0.01]]}):
        damaged = rec | {"matches": [matches[0] | change, *matches[1:]]}
        with pytest.raises(ValueError):
            gen.replay(task, fold, damaged, panel)
    panel["held_gain"][3] = np.nan
    with pytest.raises(ValueError):
        gen.replay(task, fold, rec, panel)
