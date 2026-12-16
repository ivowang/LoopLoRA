from copy import deepcopy
from importlib import import_module
from pathlib import Path

import pytest

from looplora.deferred import _read_json
from looplora.run import dataset_hash


def runtime():
    return import_module("experiments.trace-native-ce-seed11.relative_runtime")


def proof(m):
    result = _read_json(m.REFERENCE)
    result.update(m.signature(), reference_sha256=dataset_hash(m.REFERENCE),
                  calls={"optimized": 3000, "fallback": 0})
    for item in result["methods"].values():
        item["optimized_calls"] = 110
    result["calls"]["optimized"] = 16 * 110 + 1200
    stats = {"forward": .0123, "backward": .0045}
    result["microtest"] = {key: {"native": stats, "direct": stats} for key in m.SHAPES}
    result["timings"] = {}
    for key in ("FOMC-8x150", "MeetingBank-1x2048", "MeetingBank-2x899"):
        result["timings"][key] = [
            {"mode": mode, "forward": .015 if mode == "both" else .019, "backward": .028,
             "gradients": "a"*64, "rng": "b"*64,
             "loss": 0.3, "logits": [{"sha256": "c"*64}] if i < 3 else [],
             "calls": {} if mode == "native" else {"optimized": 96, "fallback": 0}}
            for i, mode in enumerate(m.ORDER)]
    return result


def test_accelerated_receipt_verifies_reference_replays_timings_and_diagnostics():
    m = runtime()
    data = proof(m)
    m.validate(data)
    assert not m.selected(_read_json(m.REFERENCE))
    assert m.selected(data)
    for keys, value in [
        (("status",), "incomplete"), (("reference_sha256",), "other"), (("bias_sha256",), "other"),
        (("probe_sha256",), "other"), (("calls", "fallback"), 1),
        (("methods", "trace/inflora", "optimized_calls"), 0),
        (("methods", "crg/coda-prompt", "stages", "2", "content"), "changed"),
        (("scienceqa", "hide-prompt", "gradients"), "changed"),
        (("single_gpu_diagnostics", "loss"), -1.),
        (("timings", "FOMC-8x150", 8, "mode"), "both"),
        (("timings", "MeetingBank-2x899", 2, "logits"), []),
        (("timings", "MeetingBank-1x2048", 3, "loss"), .3000001),
        (("timings", "MeetingBank-1x2048", 4, "gradients"), "d"*64),
        (("timings", "MeetingBank-1x2048", 2, "calls", "fallback"), 1),
        (("timings", "MeetingBank-1x2048", 3, "forward"), 0.),
        (("microtest", "1x2080"), {}),
    ]:
        trial = deepcopy(data)
        record = trial
        for k in keys[:-1]:
            record = record[k]
        record[keys[-1]] = value
        with pytest.raises(ValueError):
            m.validate(trial)
    for seconds in (.019, .021):
        slow = deepcopy(data)
        for rows in slow["timings"].values():
            for row in rows:
                if row["mode"] == "both":
                    row["forward"] = seconds
        with pytest.raises(ValueError):
            m.validate(slow)


def test_sidecar_must_demonstrate_runtime_and_no_fallback():
    m = runtime()
    record = dict(m.signature(), runtime_sha256=dataset_hash(Path(m.__file__)),
                  calls={"optimized": 96, "fallback": 0})
    m.check_record(record)
    for key, value in [("calls", {"optimized": 10, "fallback": 0}),
                       ("calls", {"optimized": 5000, "fallback": 1}),
                       ("bias_sha256", "invalid"), ("runtime_sha256", "invalid")]:
        with pytest.raises(ValueError):
            m.check_record(record | {key: value})


def test_queue_requires_the_same_published_control_and_runtime(monkeypatch, tmp_path):
    from contextlib import contextmanager
    from looplora.run import write_json
    m = runtime()
    here = tmp_path / "control.json"
    monkeypatch.setattr(m, "CONTROL", here)
    data = proof(m)
    calls = {"optimized": 0, "fallback": 0}

    @contextmanager
    def candidate(backend):
        assert backend == "inkling"
        yield calls

    monkeypatch.setattr(m.bias, "optimized", candidate)
    with pytest.raises(FileNotFoundError):
        m.verify_control(data)
    write_json(here, data)
    m.verify_control(data)
    with pytest.raises(ValueError):
        m.verify_control(data, "different-file")
    m.verify_control(_read_json(m.REFERENCE))
    original = {}
    with m.activate("inkling", _read_json(m.REFERENCE), original):
        pass
    assert not original
    accelerated = {}
    with m.activate("inkling", data, accelerated):
        calls["optimized"] = 84
    m.verify_binding(accelerated, dataset_hash(here))
    m.verify_binding(original, dataset_hash(m.REFERENCE))
    for record, digest in [(original, dataset_hash(here)), (accelerated, dataset_hash(m.REFERENCE))]:
        with pytest.raises(ValueError):
            m.verify_binding(record, digest)
    calls["fallback"] = 1
    with pytest.raises(ValueError):
        with m.activate("inkling", data, {}):
            pass


def test_fresh_cpu_evidence_accepts_changed_timings_but_not_different_checkpoint_contents(tmp_path):
    from looplora.run import write_json
    m = runtime()
    data = _read_json(m.REFERENCE)
    data["weights"]["seconds"] += 1.
    path = tmp_path / "receipt.json"
    write_json(path, data)
    record = {"preflight_sha256": dataset_hash(path), "local_replay": data}
    assert m.proof_digest(record) == dataset_hash(path)
    data["methods"]["crg/inflora"]["stages"]["2"]["content"] = "changed"
    write_json(path, data)
    record["preflight_sha256"] = dataset_hash(path)
    with pytest.raises(ValueError):
        m.proof_digest(record)


@pytest.mark.parametrize("accelerated", [False, True])
def test_formal_worker_binds_visible_gpu_and_all_outputs_under_original_leases(monkeypatch, tmp_path, accelerated):
    from contextlib import contextmanager
    import fcntl
    from looplora.run import write_json
    worker = import_module("experiments.trace-native-ce-seed11.packed_training")
    queue = import_module("experiments.trace-native-ce-seed11.packed_queue")
    m = runtime()
    monkeypatch.setitem(worker.ROOTS, "trace", tmp_path)
    monkeypatch.setattr(worker.BASE, "GPU_LEASES", tmp_path)
    monkeypatch.setattr(worker.BASE.SCHEDULER, "gpu_inventory", lambda: {1: (2, False)})
    monkeypatch.setenv("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "2")
    job = worker.make_job("trace", "inflora", tmp_path, tmp_path)
    job.config.parent.mkdir(parents=True)
    for path in job.inputs:
        path.touch()
    job.config.write_text("{}")
    job.lease.write_text("1\n")
    receipt = tmp_path / "receipt.json"
    if accelerated:
        write_json(receipt, proof(m))
        monkeypatch.setattr(m, "CONTROL", receipt)
    else:
        receipt.write_bytes(m.REFERENCE.read_bytes())
    sidecar = job.config.with_name("frozen-storage.json")
    calls = {"optimized": 0, "fallback": 0}

    @contextmanager
    def optimized(backend):
        yield calls

    def train(backend, config):
        observed = _read_json(sidecar)
        assert observed["gpu"] == 1 and observed["status"] == "started"
        assert ("relative_bias" in observed) == accelerated
        assert worker.inherited(job.lease) and worker.inherited(tmp_path / "1.lock")
        calls["optimized"] += 96
        for output in job.outputs:
            output.write_bytes(output.name.encode())

    class Config:
        device = "cuda"
        activation_checkpointing = True

    weights = _read_json(receipt)["weights"]
    monkeypatch.setattr(worker, "admit", lambda *args: None)
    monkeypatch.setattr(worker, "configuration", lambda *args: (None, Config()))
    monkeypatch.setattr(worker.storage, "load_packed", lambda *args, **kw: ("test", weights))
    monkeypatch.setattr(worker.preflight, "train_with_backend", train)
    monkeypatch.setattr(m.bias, "optimized", optimized)
    with job.lease.open("a") as lease, (tmp_path / "1.lock").open("a") as card:
        fcntl.flock(lease, fcntl.LOCK_EX)
        fcntl.flock(card, fcntl.LOCK_EX)
        worker.worker("trace", "inflora", tmp_path, tmp_path)
    queue.verify_complete(job, dataset_hash(receipt))
    assert _read_json(sidecar)["status"] == "complete"
    job.outputs[-1].write_bytes(b"mutation")
    with pytest.raises(ValueError):
        queue.verify_complete(job, dataset_hash(receipt))
