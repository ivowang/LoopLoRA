import copy
import fcntl
import json
from importlib import import_module

import pytest


def module():
    return import_module("experiments.trace-native-ce-seed11.packed_training")


def test_storage_admission_rejects_incomplete_changed_or_wrong_proofs(monkeypatch, tmp_path):
    m = module()
    root = tmp_path / "trace"
    validation = {"official_state": m.storage.STATE_SHA256, "files": {"test": "before"}}
    long = {"text_tokens": 2048, "prompt_tokens": 2080, "fisher": {"tokens": 460, "readout_passes": {"2": 3, "3": 3}}}
    stages = {"1": {"content": "one"}, "2": {"content": "two"}}
    methods = {f"{b}/{a}": {"stages": copy.deepcopy(stages)} for b in m.ROOTS for a in m.BASE.ARMS}
    stress = {"ours-rank32": {"target_tokens": 1781, "padded_tokens": 2048, "peak_bytes": 32 * 2**30},
              "hide-prompt": {"target_tokens": 1707, "padded_tokens": 2007, "peak_bytes": 33 * 2**30}}
    receipt = {"status": "passed", "provenance": validation, "scienceqa": stress,
               "weights": {"state_sha256": m.storage.STATE_SHA256, "expanded": 40, "checked": 693},
               "long_sequences": long, "methods": methods}
    monkeypatch.setattr(m.preflight, "provenance", lambda: validation)
    monkeypatch.setattr(m.preflight, "check_stages", lambda b, a, w: stages)
    monkeypatch.setattr(m, "_read_json", lambda path: {"long_sequences": long})
    m.admit(receipt, "trace", "inflora", root)
    for path, value in [
        (["status"], "incomplete"), (["provenance", "files", "test"], "after"),
        (["weights", "state_sha256"], "unverified"), (["weights", "expanded"], 39),
        (["weights", "checked"], 692), (["long_sequences", "fisher", "tokens"], 2),
        (["scienceqa", "ours-rank32", "target_tokens"], 460),
        (["scienceqa", "hide-prompt", "peak_bytes"], 41 * 2**30),
        (["methods", "trace/inflora", "stages", "2", "content"], "wrong"),
        (["methods", "crg/lora", "stages", "1", "content"], "wrong"),
        (["methods", "crg/lora", "stages"], {}), (["methods"], {}),
    ]:
        trial = copy.deepcopy(receipt)
        record = trial
        for key in path[:-1]:
            record = record[key]
        record[path[-1]] = value
        with pytest.raises(ValueError):
            m.admit(trial, "trace", "inflora", root)


def test_single_gpu_training_uses_the_two_gpu_training_lease_and_scientific_files(tmp_path):
    m = module()
    for bench in m.ROOTS:
        for arm in m.BASE.ARMS:
            expected = next(job for job in m.BASE.planned_jobs(m.ROOTS[bench])
                            if job.name == f"{bench} {arm} training")
            worker = m.make_job(bench, arm, tmp_path, tmp_path / "proof")
            assert worker.cards == 1 and expected.cards == 2
            assert (worker.lease, worker.config, worker.log, worker.outputs, worker.inputs) == (
                expected.lease, expected.config, expected.log, expected.outputs, expected.inputs)
            assert worker.command[2].endswith("packed_training") and "worker" in worker.command


def test_open_file_is_not_an_exclusive_gpu_lease(tmp_path):
    m = module()
    path = tmp_path / "training.gpu.lock"
    with path.open("a") as handle:
        assert not m.inherited(path)
        fcntl.flock(handle, fcntl.LOCK_SH)
        assert not m.inherited(path)
        fcntl.flock(handle, fcntl.LOCK_EX)
        assert m.inherited(path)
        fcntl.flock(handle, fcntl.LOCK_UN)
        assert not m.inherited(path)


def test_round_trip_formal_configs_accepts_json_arrays_and_rejects_recipe_changes(tmp_path, monkeypatch):
    m = module()
    for bench in m.ROOTS:
        root = tmp_path / bench
        monkeypatch.setitem(m.ROOTS, bench, root)
        for arm in m.BASE.ARMS:
            config = m.inkling.recipe(root, arm) if bench == "trace" else m.BASE.recipe(root, bench, arm)
            path = m.BASE.config_path(root, bench, arm)
            path.parent.mkdir(parents=True)
            data = m.BASE.settings_payload(config)
            path.write_text(json.dumps(data))
            assert m.configuration(bench, arm)[1].train_depth == 3
            data.get("training", data)["seed"] = 12
            path.write_text(json.dumps(data))
            with pytest.raises(ValueError):
                m.configuration(bench, arm)
