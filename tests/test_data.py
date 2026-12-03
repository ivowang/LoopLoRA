import hashlib
import json


def _record(task, source_split, row):
    return {
        "id": f"{task}:{source_split}:{row}",
        "prompt": f"{source_split} example {row}",
        "target": str(row),
    }


def test_prepare_pilot_writes_reproducible_disjoint_splits(tmp_path, monkeypatch):
    from looplora import data

    def load_task(suite, task, cache_dir):
        return data.TaskData(
            source={"url": "fixture", "revision": "123"},
            splits={
                split: [_record(task, split, row) for row in range(10)]
                for split in ("train", "validation", "test")
                if split != "validation" or task == "snli"
            },
            dev_split="validation" if task == "snli" else None,
            test_split="test",
        )

    monkeypatch.setattr(data, "load_task", load_task)
    kwargs = dict(seed=11, train_cap=4, calibration_cap=2, dev_cap=2, test_cap=3)
    first = tmp_path / "first"
    second = tmp_path / "second"
    data.prepare_suite("pilot", first, **kwargs)
    data.prepare_suite("pilot", second, **kwargs)
    manifest = json.loads((first / "manifest.json").read_bytes())
    assert manifest == json.loads((second / "manifest.json").read_bytes())
    assert manifest["suite"] == "pilot"
    assert manifest["orders"] == {"forward": ["snli", "trec"], "reverse": ["trec", "snli"]}
    for task in ("snli", "trec"):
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
            source_split = {"dev": "validation" if task == "snli" else "train", "test": "test"}.get(split, "train")
            assert all(record["id"].startswith(f"{task}:{source_split}:") for record in records)
            assert all(record["id"] not in ids for record in records)
            ids.update(record["id"] for record in records)


def test_evaluation_prompt_is_reserved_before_applying_test_cap(tmp_path, monkeypatch):
    from looplora import data

    def load_task(suite, task, cache_dir):
        train = [_record(task, "train", row) for row in range(6)]
        test = [_record(task, "test", row) for row in range(2)]
        train[0]["prompt"] = test[0]["prompt"]
        train[1]["prompt"] = test[1]["prompt"]
        return data.TaskData({"url": "fixture"}, {"train": train, "test": test}, None, "test")

    monkeypatch.setattr(data, "load_task", load_task)
    data.prepare_suite("pilot", tmp_path, train_cap=4, calibration_cap=2, dev_cap=1, test_cap=1)
    manifest = json.loads((tmp_path / "manifest.json").read_bytes())
    for task in ("snli", "trec"):
        assert manifest["tasks"][task]["splits"]["train"]["count"] == 1
        for split in ("train", "calibration", "dev"):
            contents = (tmp_path / task / f"{split}.jsonl").read_text()
            assert "test example" not in contents


def test_snli_retains_source_row_ids_and_drops_missing_gold_labels(tmp_path, monkeypatch):
    import pyarrow as pa
    import pyarrow.parquet as pq

    from looplora import data

    source = tmp_path / "fixture.parquet"
    rows = [
        {"premise": "A dog runs.", "hypothesis": "Some dog runs.", "label": -1},
        {"premise": "A dog runs.", "hypothesis": "A dog moves.", "label": 0},
        {"premise": "A dog runs.", "hypothesis": "No animals are here.", "label": 2},
    ]
    pq.write_table(pa.Table.from_pylist(rows), source)
    monkeypatch.setattr(data, "_download", lambda *args, **kwargs: source)
    task = data.load_task("pilot", "snli", tmp_path)
    records = list(task.splits["train"])
    assert [record["id"] for record in records] == ["snli:train:1", "snli:train:2"]
    assert [record["target"] for record in records] == ["entailment", "contradiction"]
    assert "A dog moves." in records[0]["prompt"]


def test_trec_reads_coarse_labels_from_original_file(tmp_path, monkeypatch):
    from looplora import data

    source = tmp_path / "fixture.label"
    source.write_bytes("HUM:ind Who wrote this?\nDESC:def What is déjà vu?\n".encode("latin-1"))
    monkeypatch.setattr(data, "_download", lambda *args, **kwargs: source)
    task = data.load_task("pilot", "trec", tmp_path)
    assert task.dev_split is None
    records = list(task.splits["train"])
    assert [record["target"] for record in records] == ["HUM", "DESC"]
    assert records[1]["id"] == "trec:train:1"
    assert "déjà vu" in records[1]["prompt"]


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
    monkeypatch.setattr(data, "_download", lambda *args, **kwargs: archive)
    task = data.load_task("trace", "FOMC", tmp_path)
    splits, sources = data._split_records("FOMC", task, 11, dict(train=4, calibration=2, dev=2, test=None))
    assert sources["dev"] == "train"
    assert len(splits["dev"]) == 2
    assert splits["test"] == [{"id": "FOMC:test:0", "prompt": test_source[0]["prompt"], "target": "B"}]
    assert data.ORDERS["trace"]["order2"][:3] == ("NumGLUE-cm", "NumGLUE-ds", "FOMC")


def test_long15_uses_full_labeled_glue_validation_in_place_of_bundled_test(tmp_path, monkeypatch):
    import pyarrow as pa
    import pyarrow.parquet as pq

    from looplora import data

    fixtures = {
        "labels.json": ["neutral", "entailment", "contradiction"],
        "instruction_config.json": {"NLI": [{"instruction_type": "zero-shot", "instruction": "Classify.\n"}]},
        "train.json": [{"sentence": "sentence 1: train\nsentence 2: training", "label": "contradiction"}],
    }
    for name, value in fixtures.items():
        (tmp_path / name).write_text(json.dumps(value))
    for split in ("validation_matched", "validation_mismatched"):
        rows = [
            {"premise": split, "hypothesis": "A labeled input", "label": 0},
            {"premise": split, "hypothesis": "Unlabeled", "label": -1},
        ]
        pq.write_table(pa.Table.from_pylist(rows), tmp_path / f"glue-mnli-{split}.parquet")

    def fetch(url, cache_dir, filename, sha256):
        return tmp_path / filename

    monkeypatch.setattr(data, "_download", fetch)
    task = data.load_task("long15", "mnli", tmp_path)
    records = list(task.splits[task.test_split])
    assert task.dev_split is None
    assert [record["id"] for record in records] == ["mnli:validation_matched:0", "mnli:validation_mismatched:0"]
    assert all(record["target"] == "entailment" for record in records)
    assert records[0]["prompt"] == (
        "Classify.\nOption: neutral, entailment, contradiction \n"
        "sentence 1: validation_matched\nsentence 2: A labeled input\nAnswer:"
    )
    assert [record["target"] for record in task.splits["train"]] == ["contradiction"]


def test_long15_follows_published_order_4():
    from looplora import data

    assert data.ORDERS["long15"]["order4"] == (
        "mnli", "cb", "wic", "copa", "qqp", "boolq", "rte", "imdb", "yelp", "amazon",
        "sst2", "dbpedia", "agnews", "multirc", "yahoo",
    )
