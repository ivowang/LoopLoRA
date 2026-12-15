from importlib import import_module
import json

import pytest
import torch


@pytest.fixture
def queue(tmp_path, monkeypatch):
    q = import_module("experiments.trace-native-ce-seed11.packed_queue")
    for bench in q.ROOTS:
        root = tmp_path / bench
        monkeypatch.setitem(q.ROOTS, bench, root)
        for arm in q.BASE.ARMS:
            path = q.BASE.config_path(root, bench, arm)
            path.parent.mkdir(parents=True)
            path.write_text("{}")
    return q


def jobs(q, bench):
    return [j for j in q.BASE.planned_jobs(q.ROOTS[bench]) if j.name.startswith(bench + " ")]


def finished(q, job, proof, packed=True):
    for output in job.outputs:
        output.write_bytes(b"checkpoint")
    if packed:
        record = {"status": "complete", "gpu": 2, "preflight_sha256": proof,
                  "worker_sha256": q.dataset_hash(q.Path(q.packed_training.__file__)),
                  "config_sha256": q.dataset_hash(job.config),
                  "weights": {"state_sha256": q.packed_training.storage.STATE_SHA256,
                              "expanded": 40, "checked": 693},
                  "outputs": {path.name: q.dataset_hash(path) for path in job.outputs}}
        job.config.with_name("frozen-storage.json").write_text(json.dumps(record))


@pytest.mark.parametrize("bench", ["trace", "crg"])
def test_queue_keeps_evaluations_and_completed_runs_and_converts_every_future_training(queue, tmp_path, bench):
    q = queue
    original = jobs(q, bench)
    native = next(j for j in original if j.name == f"{bench} lora training")
    finished(q, native, "ok", packed=False)
    assigned, single = q.plan(bench, original, tmp_path, tmp_path, "ok", ["inflora", "ours-rank32"])
    assert native not in assigned and native not in single
    assert [j.config.parent.name for j in assigned[:2]] == ["inflora", "ours-rank32"]
    assert [j for j in assigned if not j.name.endswith(" training")] == [
        j for j in original if not j.name.endswith(" training")]
    assert len(assigned) == len(original) - 1
    assert {j.config.parent.name for j in single} == set(q.BASE.ARMS) - {"lora"}
    assert all(j.cards == 1 and j.command[2].endswith("packed_training") for j in single)
    assert {j.lease for j in assigned} == {j.lease for j in original if j != native}


def test_completed_trajectories_can_never_be_relaunched_on_missing_output(queue, tmp_path):
    q = queue
    original = jobs(q, "trace")
    completed = [j for j in original if j.name.endswith(" training")][:2]
    for job, packed in zip(completed, (False, True)):
        finished(q, job, "ok", packed)
    assigned, single = q.plan("trace", original, tmp_path, tmp_path, "ok", ["lora", "o-lora"])
    assert all(j not in assigned for j in completed)
    for job in completed:
        job.outputs[-1].unlink()
    assert all(j.cards == 1 for j in assigned if j.name.endswith(" training"))
    with pytest.raises(ValueError, match="Missing"):
        q.verify_trajectories(original, single, "ok")


@pytest.mark.parametrize("marker", ["started.json", "stage-1.pt", "checkpoint.pt", "progress.json",
                                    "training.json", "frozen-storage.json", "replay.json"])
def test_queue_blocks_interrupted_training_without_fallback(queue, tmp_path, marker):
    q = queue
    original = jobs(q, "trace")
    path = q.BASE.config_path(q.ROOTS["trace"], "trace", "sd-lora")
    path.with_name(marker).write_text("{}")
    with pytest.raises(ValueError, match="sd-lora"):
        q.plan("trace", original, tmp_path, tmp_path, "ok", [])


def test_cpu_queue_admission_checks_actual_weight_cache(queue, tmp_path, monkeypatch):
    q = queue
    storage = q.packed_training.storage
    settings = {"model": "pinned"}
    rest = {"constant": torch.tensor([7])}
    records = {"constant": storage.tensor_record(rest["constant"])}
    monkeypatch.setattr(storage, "identity", lambda path: settings)
    monkeypatch.setattr(storage, "PACKED", set())
    monkeypatch.setattr(storage, "STATE_SHA256", storage.state_digest(records))
    with pytest.raises(FileNotFoundError):
        q.check_cache(tmp_path)
    (tmp_path / "weights.json").write_text(json.dumps({"state_dict": records, "settings": settings}))
    with pytest.raises(FileNotFoundError):
        q.check_cache(tmp_path)
    torch.save(rest, tmp_path / "rest.pt")
    q.check_cache(tmp_path)
    torch.save({"constant": torch.tensor([9])}, tmp_path / "rest.pt")
    with pytest.raises(ValueError):
        q.check_cache(tmp_path)


def test_queue_checks_runtime_receipts_and_every_training_output_on_completion(queue, tmp_path):
    q = queue
    arm = next(j for j in jobs(q, "crg") if j.name == "crg hide-prompt training")
    finished(q, arm, "passed")
    q.verify_complete(arm, "passed")
    with pytest.raises(ValueError):
        q.verify_complete(arm, "changed")
    path = arm.config.with_name("frozen-storage.json")
    original = json.loads(path.read_text())
    for key, value in [("status", "started"), ("config_sha256", "other"), ("weights", {}),
                       ("worker_sha256", "other"), ("outputs", {}), ("gpu", 4)]:
        path.write_text(json.dumps(original | {key: value}))
        with pytest.raises(ValueError):
            q.verify_complete(arm, "passed")
    path.write_text(json.dumps(original))
    arm.outputs[-1].write_bytes(b"changed")
    with pytest.raises(ValueError):
        q.verify_complete(arm, "passed")


def test_queue_rejects_mixed_studies_and_duplicate_priority(queue, tmp_path):
    q = queue
    inputs = jobs(q, "trace")
    for original, order in [(inputs + jobs(q, "crg"), []), (inputs, ["lora", "lora"]),
                             (inputs[:-1], []), (inputs, ["unknown"])]:
        with pytest.raises(ValueError):
            q.plan("trace", original, tmp_path, tmp_path, "ok", order)


@pytest.mark.parametrize("active", [(0,), (2, 3)])
def test_queue_waits_for_existing_workers(queue, tmp_path, monkeypatch, active):
    q = queue
    monkeypatch.setattr(q.BASE, "locked_gpus", lambda path: active)
    with pytest.raises(ValueError, match="active trainer"):
        q.plan("trace", jobs(q, "trace"), tmp_path, tmp_path, "ok", [])


@pytest.mark.parametrize("bench", ["trace", "crg"])
def test_both_entrypoints_keep_finalization_and_detect_missing_sidecars(queue, tmp_path, monkeypatch, bench):
    q = queue
    root, devices = q.ROOTS[bench], {0, 1, 2, 3}
    work = tmp_path / "proof"
    work.mkdir()
    receipt = work / "receipt.json"
    receipt.write_text("{}")
    original = jobs(q, bench)
    dual = next(job for job in original if job.name == f"{bench} lora training")
    finished(q, dual, "", packed=False)
    calls = []

    def native_schedule(path, assigned, preparation, gpus):
        calls.append("schedule")
        assert gpus == devices and path == root and dual not in assigned
        for job in assigned:
            if job.name.endswith(" training"):
                assert job.cards == 1
                finished(q, job, q.dataset_hash(receipt))

    def entrypoint(path, gpus):
        assert path == root and gpus == devices
        q.BASE.schedule(path, original, {}, gpus)
        calls.append("finalize")

    monkeypatch.setattr(q.BASE, "schedule", native_schedule)
    monkeypatch.setattr(q.packed_training, "admit", lambda *args: None)
    monkeypatch.setattr(q.packed_training, "configuration", lambda *args: None)
    monkeypatch.setattr(q, "check_cache", lambda *args: None)
    monkeypatch.setattr(q.inkling, "execute", entrypoint)
    monkeypatch.setattr(q.inkling, "build_report", lambda *args: calls.append("report"))
    monkeypatch.setattr(q.inkling_crg, "run", entrypoint)
    q.execute(bench, tmp_path, work, [], devices, check=True)
    assert not calls and not (root / "two-card-trajectories.json").exists()
    q.execute(bench, tmp_path, work, [], devices)
    assert calls == (["schedule", "finalize", "report"] if bench == "trace" else ["schedule", "finalize"])
    assert q.BASE.schedule is native_schedule
    q.BASE.config_path(root, bench, "o-lora").with_name("frozen-storage.json").unlink()
    with pytest.raises(ValueError, match="two-card"):
        q.execute(bench, tmp_path, work, [], devices)
    assert q.BASE.schedule is native_schedule
