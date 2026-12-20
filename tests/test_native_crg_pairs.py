from importlib import import_module

import pytest

from looplora.deferred import _read_json
from looplora.run import dataset_hash, write_json


pairs = import_module("experiments.trace-native-ce-seed11.crg_pairs")


def test_pair_direction_and_net_score_match_the_raw_decisions():
    x = [True, False, False, False, True]
    y = [False, False, True, True, True]
    assert pairs.counts(x, y) == {"both": 1, "first_only": 1, "second_only": 2, "neither": 1}
    assert pairs.change(pairs.counts(x, y)) == pytest.approx(.2)
    assert pairs.change(pairs.counts(y, x)) == pytest.approx(-.2)
    with pytest.raises(ValueError):
        pairs.counts(x, y[1:])


def test_paired_examples_recheck_identity_correctness_format_and_score(monkeypatch, tmp_path):
    rows = [{"id": "a"}, {"id": "b"}]
    records = [dict(row, prediction=p, correct=good, format_valid=True)
               for row, p, good in zip(rows, ["x", "y"], [True, False])]
    path = tmp_path / "ab.json"
    write_json(path, records)
    monkeypatch.setattr(pairs, "score_crg_example", lambda task, p, row: (True, p == "x"))
    identity = pairs._sample_identity(rows)[1]
    point = dict(ids_sha256=identity, correct=1, count=2, score=.5, format_valid=2,
                 predictions_sha256=dataset_hash(path))
    assert pairs.rescore(path, rows, point) == [True, False]
    for field, incorrect in [("correct", 0), ("format_valid", 1), ("score", .8), ("count", 3),
                             ("ids_sha256", "a"*64)]:
        with pytest.raises(ValueError):
            pairs.rescore(path, rows, point | {field: incorrect})
    for updated in [records[::-1], [records[0]] * 2, [records[0] | {"correct": False}, records[1]],
                    [records[0] | {"format_valid": False}, records[1]]]:
        write_json(path, updated)
        with pytest.raises(ValueError):
            pairs.rescore(path, rows, point | {"predictions_sha256": dataset_hash(path)})


def test_published_changes_match_each_trajectory_and_each_reference_task():
    directory = pairs.trajectory.REPORT
    models = _read_json(directory / "crg-pairs.json")
    assert (directory / "crg-pairs.md").read_text() == pairs.render(models)
    ref = pairs.INKLING.BASE.archive()["crg"]
    order = ref["order"]
    runs = {"ouro": ref["methods"] | ref["ablations"],
            "inkling": {p.stem: _read_json(p)["run"] for p in (directory / "inkling-crg").glob("*.json")
                        if p.stem in pairs.METHODS}}
    controls = directory.parents[1] / "inkling-fisher-ablation-seed11/report/crg"
    for arm in ("without-fisher", "fisher2", "final-fisher"):
        runs["inkling"][arm] = _read_json(controls / f"{arm}.json")["run"]
    for name, group in runs.items():
        assert group.keys() == models[name].keys()
        for arm, run in group.items():
            data = models[name][arm]
            assert data["matrix_sha256"] == pairs.json_digest(run["matrix"])
            assert set(data["old_tasks"]) == set(order[:-1])
            assert set(data["vs_inflora"]) == set(order)
            for field in ("old_tasks", "vs_inflora"):
                for task, table in data[field].items():
                    assert sum(table.values()) == 400 and min(table.values()) >= 0
                    prior = (group["inflora"]["matrix"]["10"][task] if field == "vs_inflora"
                             else run["matrix"][str(order.index(task) + 1)][task])
                    assert table["both"] + table["first_only"] == prior["correct"]
                    assert table["both"] + table["second_only"] == run["matrix"]["10"][task]["correct"]
