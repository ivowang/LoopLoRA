from importlib import import_module
import numpy as np


def test_subdivision_keeps_every_matched_id_and_scale():
    s = import_module("experiments.cross-loop-prediction-seed11.sensitivity")
    log = []

    class Engine:
        def set_probe(self, probe, alpha):
            self.alpha = alpha

        def predict(self, rows, task):
            log.append((self.alpha, [r["id"] for r in rows]))
            return ["answer"] * len(rows), ["stop"] * len(rows)

    rows = [{"id": j} for j in range(13)]
    fold = np.arange(13) % 4
    raw = s.smaller(Engine(), {"t": rows}, fold, "test", [0.1, None, 0.3, 0.5])
    assert log == [(0.1, [0, 4]), (0.1, [8, 12]), (0.3, [2, 6]), (0.3, [10]), (0.5, [3, 7]), (0.5, [11])]
    assert [x and x["id"] for x in raw] == [None if j % 4 == 1 else j for j in range(13)]
