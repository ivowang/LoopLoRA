import hashlib
import json

import pytest


def _base_entry(question, index, value, source=2, target=10):
    return {
        "question": question,
        "answer": str(value),
        "metadata": {
            "source_dataset": "base_conversion",
            "source_index": index,
            "decimal_value": value,
            "source_base": source,
            "target_base": target,
            "source_repr": format(value, "b"),
            "target_repr": str(value),
        },
    }


def _read(path, task, split):
    return [json.loads(line) for line in (path / task / f"{split}.jsonl").read_text().splitlines()]


def test_semantic_keys_drop_addend_order_variable_names_and_alternate_solutions():
    from looplora.crg_data import semantic_instance_key

    left = {"words_letters": ["ABA", "DB"], "result_letters": "CAE", "allow_leading_zero": False}
    renamed = {
        "words_letters": ["XY", "ZYZ"],
        "result_letters": "WZV",
        "letter_to_digit": {"X": 8, "Y": 2},
        "allow_leading_zero": False,
    }
    assert semantic_instance_key("cryptarithm", left) == semantic_instance_key("cryptarithm", renamed)
    assert semantic_instance_key("cryptarithm", left) != semantic_instance_key(
        "cryptarithm", {**renamed, "result_letters": "WYV"}
    )


def test_semantic_keys_group_jug_labels_rotation_aliases_and_isomorphic_operand_order():
    from looplora.crg_data import semantic_instance_key

    assert semantic_instance_key("jugs", {"puzzle": {"jug_capacities": [4, 6, 5], "target": 3}}) == (
        semantic_instance_key("jugs", {"puzzle": {"jug_capacities": [5, 6, 4], "target": 3}})
    )
    args = {"matrix": [[1, 2], [3, 4]], "num_rotations": 0}
    assert semantic_instance_key("rotate_matrix", args) == semantic_instance_key(
        "rotate_matrix", {**args, "num_rotations": 4}
    )
    assert semantic_instance_key("isomorphic_strings", {"words": ["egg", "add"]}) == (
        semantic_instance_key("isomorphic_strings", {"words": ["add", "egg"]})
    )
    assert semantic_instance_key("isomorphic_strings", {"words": ["egg", "add"]}) != (
        semantic_instance_key("isomorphic_strings", {"words": ["all", "ebb"]})
    )


def test_matrix_size_quotas_keep_small_grids_in_all_splits():
    from looplora.crg_data import matrix_size_quotas

    quotas = {count: matrix_size_quotas(count) for count in (1600, 256, 400)}
    for count, sizes in quotas.items():
        assert set(sizes) == {2, 3, 4, 5, 6}
        assert sum(sizes.values()) == count and min(sizes.values()) > 0
        assert sizes[2] == count // 200 and sizes[3] == count * 3 // 20
        assert max(sizes[n] for n in (4, 5, 6)) - min(sizes[n] for n in (4, 5, 6)) <= 1
    assert sum(sizes[2] for sizes in quotas.values()) <= 15
    assert sum(sizes[3] for sizes in quotas.values()) <= 511


def test_prepare_is_reproducible_and_rejects_both_types_of_leakage(tmp_path, monkeypatch):
    from looplora import crg_data as data

    task = "base_conversion"
    monkeypatch.setattr(data, "CRG_TASKS", (task,))
    monkeypatch.setattr(data, "_require_generator", lambda: None)

    def source(task, seed):
        first = {
            data.effective_seed_start(55, task, "test"): [("Model asks 1", 1)],
            data.effective_seed_start(55, task, "dev"): [("Ｍodel asks\t1", 2), ("Dev example", 2)],
            data.effective_seed_start(55, task, "train"): [("Rephrased 1", 1)],
        }[seed]

        def entry(index):
            question, value = first[index] if index < len(first) else (f"Seed {seed} index {index}", 10 + index)
            return _base_entry(question, index, value)

        return data.Generator(entry, {"min_base": 2})

    monkeypatch.setattr(data, "_create_generator", source)
    kwargs = dict(seed=55, train_cap=3, calibration_cap=2, dev_cap=1, test_cap=1)
    first = tmp_path / "first"
    second = tmp_path / "second"
    manifest = data.prepare_dataset(first, **kwargs)
    assert manifest == data.prepare_dataset(first, **kwargs) == data.prepare_dataset(second, **kwargs)
    assert manifest == data.verify_dataset(first / "manifest.json")
    assert manifest["orders"] == {"algorithmic": [task]}
    expected_counts = {"train": 3, "dev": 1, "test": 1, "calibration": 2}
    split_info = manifest["tasks"][task]["splits"]
    assert split_info["train"]["rejected"] == {"semantic_duplicate": 1}
    assert split_info["dev"]["rejected"] == {"prompt_duplicate": 1}
    rows_by_split = {}
    seeds = set()
    for split, count in expected_counts.items():
        split_file = first / task / f"{split}.jsonl"
        raw = split_file.read_bytes()
        rows = _read(first, task, split)
        rows_by_split[split] = rows
        assert raw == (second / task / f"{split}.jsonl").read_bytes()
        digest = hashlib.sha256(json.dumps([row["id"] for row in rows], separators=(",", ":")).encode()).hexdigest()
        assert split_info[split]["count"] == len(rows) == count
        assert split_info[split]["sha256"] == hashlib.sha256(raw).hexdigest()
        assert split_info[split]["ids_sha256"] == digest
        if split != "calibration":
            split_seeds = {int(row["id"].rsplit(":", 1)[1]) for row in rows}
            assert not seeds.intersection(split_seeds)
            seeds.update(split_seeds)
    train = {row["id"]: row for row in rows_by_split["train"]}
    assert all(train[row["id"]] == row for row in rows_by_split["calibration"])


def test_verifier_rejects_changed_data_and_a_rehashed_calibration_substitution(tmp_path, monkeypatch):
    from looplora import crg_data as data

    task = "base_conversion"
    monkeypatch.setattr(data, "CRG_TASKS", (task,))
    monkeypatch.setattr(data, "_require_generator", lambda: None)

    def source(task, seed):
        start_value = {
            data.effective_seed_start(55, task, "test"): 1,
            data.effective_seed_start(55, task, "dev"): 10,
            data.effective_seed_start(55, task, "train"): 100,
        }[seed]

        def entry(index):
            value = start_value + index
            return _base_entry(f"Convert {value}", index, value)

        return data.Generator(entry, {"min_base": 2})

    monkeypatch.setattr(data, "_create_generator", source)
    path = tmp_path / "dataset"
    manifest = data.prepare_dataset(path, seed=55, train_cap=2, calibration_cap=1, dev_cap=1, test_cap=1)
    calibration_path = path / task / "calibration.jsonl"
    calibration_row = _read(path, task, "calibration")[0]
    calibration_row["prompt"] += " edited"
    changed = (json.dumps(calibration_row, sort_keys=True) + "\n").encode()
    calibration_path.write_bytes(changed)
    with pytest.raises(ValueError, match="SHA-256"):
        data.verify_dataset(path / "manifest.json")
    manifest["tasks"][task]["splits"]["calibration"]["sha256"] = hashlib.sha256(changed).hexdigest()
    (path / "manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="calibration.*train"):
        data.verify_dataset(path / "manifest.json")


def test_special_targets_and_prompts_are_explicit():
    from looplora.crg_data import canonical_row

    zero = _base_entry("Now, convert the base-5 number  to base-10", 3, 0, source=5)
    zero["answer"] = zero["metadata"]["source_repr"] = zero["metadata"]["target_repr"] = ""
    record = canonical_row("base_conversion", "train", 1000, zero, {})
    assert record["target"] == "0"
    assert "number 0 to" in record["prompt"]
    assert record["metadata"] == zero["metadata"]

    ab = {
        "question": "Rules above.\n\nNow, consider the following program:\n\nA# #A\n\nReturn the final state.\n",
        "answer": "",
        "metadata": {"source_index": 4},
    }
    record = canonical_row("ab", "test", 2000, ab, {})
    assert record["target"] == "[]"
    assert "[]" in record["prompt"]
    assert record["metadata"]["initial_program"] == ["A#", "#A"]
    assert "initial_program" not in ab["metadata"]

    caesar = {
        "question": "Decrypt this Caesar cipher text: CDEH. Provide only the decrypted text.",
        "answer": "ABCF",
        "metadata": {"rotation": 2, "cipher_text": "CDEH", "clear_text": "ABCF"},
    }
    record = canonical_row("caesar_cipher", "dev", 3000, caesar, {})
    assert record["target"] == "ABCF"
    assert "forward by 2" in record["prompt"]


def test_caesar_partition_keeps_every_plaintext_in_one_split():
    from looplora.crg_data import _caesar_groups

    sentences = ("ONE", "TWO", "THREE", "FOUR", "FIVE", "SIX", "SEVEN", "EIGHT", "SIX", "ÜBER")
    caps = {"train": 150, "dev": 20, "test": 20}
    groups = _caesar_groups(sentences, 40, caps, rotations=25)
    assert groups == _caesar_groups(reversed(sentences), 40, caps, rotations=25)
    assert set.union(*groups.values()) == set(sentences) - {"ÜBER"}
    assert sum(map(len, groups.values())) == 8
    assert all(len(groups[split]) * 25 >= count for split, count in caps.items())
    with pytest.raises(ValueError, match="Caesar plaintext"):
        _caesar_groups(sentences, 40, {"train": 161, "dev": 26, "test": 20}, rotations=25)


def test_seed_windows_are_independent_and_calibration_has_no_candidate_window():
    from looplora import crg_data as data

    all_starts = [
        data.effective_seed_start(seed, task, split)
        for seed in (1, 2)
        for task in data.CRG_TASKS
        for split in ("train", "dev", "test")
    ]
    assert len(all_starts) == len(set(all_starts)) == 60
    assert all(next_ - prev >= data.CANDIDATE_LIMIT for prev, next_ in zip(sorted(all_starts), sorted(all_starts)[1:]))
    with pytest.raises(ValueError):
        data.effective_seed_start(1, "base_conversion", "calibration")
