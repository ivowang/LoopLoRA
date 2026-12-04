import hashlib
import json


def _record(task, source_split, row):
    return {
        "id": f"{task}:{source_split}:{row}",
        "prompt": f"{source_split} example {row}",
        "target": str(row),
    }


def test_prepare_trace_writes_reproducible_disjoint_splits(tmp_path, monkeypatch):
    from looplora import data

    def load_task(task, archive):
        return data.TaskData(
            source={"url": "fixture", "revision": "123"},
            splits={
                split: [_record(task, split, row) for row in range(10)]
                for split in ("train", "validation", "test")
                if split != "validation" or task == "C-STANCE"
            },
            dev_split="validation" if task == "C-STANCE" else None,
            test_split="test",
        )

    monkeypatch.setattr(data, "_trace_archive", lambda _: tmp_path / "trace.zip")
    monkeypatch.setattr(data, "_load_trace", load_task)
    kwargs = dict(seed=11, train_cap=4, calibration_cap=2, dev_cap=2, test_cap=3)
    first = tmp_path / "first"
    second = tmp_path / "second"
    data.prepare_suite("trace", first, **kwargs)
    data.prepare_suite("trace", second, **kwargs)
    manifest = json.loads((first / "manifest.json").read_bytes())
    assert manifest == json.loads((second / "manifest.json").read_bytes())
    assert manifest["suite"] == "trace"
    assert manifest["orders"] == {name: list(tasks) for name, tasks in data.ORDERS["trace"].items()}
    for task in ("C-STANCE", "FOMC"):
        info = manifest["tasks"][task]
        assert info["source"]["revision"] == "123"
        assert info["metric"] == "accuracy"
        ids = set()
        for split, count in (("train", 4), ("calibration", 2), ("dev", 2), ("test", 3)):
            contents = (first / task / f"{split}.jsonl").read_bytes()
            assert contents == (second / task / f"{split}.jsonl").read_bytes()
            records = [json.loads(line) for line in contents.splitlines()]
            assert info["splits"][split]["count"] == len(records) == count
            assert info["splits"][split]["sha256"] == hashlib.sha256(contents).hexdigest()
            source_split = {"dev": "validation" if task == "C-STANCE" else "train", "test": "test"}.get(split, "train")
            assert all(record["id"].startswith(f"{task}:{source_split}:") for record in records)
            assert all(record["id"] not in ids for record in records)
            ids.update(record["id"] for record in records)


def test_evaluation_prompt_is_reserved_before_applying_test_cap(tmp_path, monkeypatch):
    from looplora import data

    def load_task(task, archive):
        train = [_record(task, "train", row) for row in range(6)]
        test = [_record(task, "test", row) for row in range(2)]
        train[0]["prompt"] = test[0]["prompt"]
        train[1]["prompt"] = test[1]["prompt"]
        return data.TaskData({"url": "fixture"}, {"train": train, "test": test}, None, "test")

    monkeypatch.setattr(data, "_trace_archive", lambda _: tmp_path / "trace.zip")
    monkeypatch.setattr(data, "_load_trace", load_task)
    data.prepare_suite("trace", tmp_path, train_cap=4, calibration_cap=2, dev_cap=1, test_cap=1)
    manifest = json.loads((tmp_path / "manifest.json").read_bytes())
    for task in ("C-STANCE", "FOMC"):
        assert manifest["tasks"][task]["splits"]["train"]["count"] == 1
        for split in ("train", "calibration", "dev"):
            contents = (tmp_path / task / f"{split}.jsonl").read_text()
            assert "test example" not in contents


def test_trace_loads_official_templates_and_reserves_a_disjoint_dev_split(tmp_path, monkeypatch):
    from zipfile import ZipFile

    from looplora import data

    archive = tmp_path / "fixture.zip"
    test_source = [{"prompt": "Official prompt format\nAnswer:", "answer": "B"}]
    train_source = [{"prompt": f"Training row {i}", "answer": "A"} for i in range(10)]
    with ZipFile(archive, "w") as handle:
        for split, records in (("train", train_source), ("eval", test_source), ("test", test_source)):
            member = f"TRACE-Benchmark/LLM-CL-Benchmark_5000/FOMC/{split}.json"
            handle.writestr(member, json.dumps(records))
    task = data._load_trace("FOMC", archive)
    splits, sources = data._split_records("FOMC", task, 11, dict(train=4, calibration=2, dev=2, test=None))
    assert sources["dev"] == "train"
    assert len(splits["dev"]) == 2
    assert splits["test"] == [{"id": "FOMC:test:0", "prompt": test_source[0]["prompt"], "target": "B"}]
    assert data.ORDERS["trace"]["order2"][:3] == ("NumGLUE-cm", "NumGLUE-ds", "FOMC")
