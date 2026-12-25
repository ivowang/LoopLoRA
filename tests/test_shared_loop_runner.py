from experiments.shared_loop.runner import CORE, Job, candidates, worker


def test_ouro_strict_optimization_configuration_and_bound_receipts(tmp_path, monkeypatch):
    import json
    import pytest
    import torch
    from experiments.shared_loop.runner import strict_ouro, verify_strict
    monkeypatch.delenv("CUBLAS_WORKSPACE_CONFIG", raising=False)
    for kind in ("fit","train","repeat","decode","audit"):
        for model in ("inkling","ouro"):
            _, env = worker(Job(kind,model,"trace","lag"),"GPU-0",kind=="fit")
            active = model=="ouro" and kind in ("train","fit","repeat")
            assert env.get("CUBLAS_WORKSPACE_CONFIG") == (":4096:8" if active else None)
    receipt = tmp_path / "training.json"
    with pytest.raises(ValueError):
        with strict_ouro(receipt):
            pass
    monkeypatch.setenv("CUBLAS_WORKSPACE_CONFIG",":4096:8")
    initial = torch.are_deterministic_algorithms_enabled()
    with strict_ouro(receipt):
        assert torch.are_deterministic_algorithms_enabled()
        assert not torch.is_deterministic_algorithms_warn_only_enabled()
        receipt.write_text(json.dumps({"receipt":2}))
    assert initial == torch.are_deterministic_algorithms_enabled()
    assert verify_strict(receipt)["deterministic"] is True
    receipt.write_text(json.dumps({"receipt":3}))
    with pytest.raises(ValueError):
        verify_strict(receipt)
    with pytest.raises(ValueError):
        with strict_ouro(receipt):
            torch.use_deterministic_algorithms(False)


def test_unproven_formal_prefix_never_acquires_a_strict_training_origin(tmp_path, monkeypatch):
    from experiments.shared_loop.runner import strict_ouro, strict_start
    import pytest
    monkeypatch.setenv("CUBLAS_WORKSPACE_CONFIG",":4096:8")
    path = tmp_path / "training.json"
    with strict_ouro(path):
        stage = tmp_path / "stage-1.json"
        stage.touch()
        with pytest.raises(ValueError):
            strict_start(path,"seal","release",create=True)
        stage.unlink()
        strict_start(path,"seal","release",create=True)
        stage.touch()
        strict_start(path,"seal","release",create=True)
        with pytest.raises(ValueError):
            strict_start(path,"other","release",create=True)
        path.write_text("{}")
    strict_start(path,"seal","release")
    with pytest.raises(ValueError):
        strict_start(path,"seal","changed")


def test_joint_sd_control_is_audited_before_any_comparison(tmp_path, monkeypatch):
    from experiments.shared_loop import controls
    # The archived control location is normally read from the experiment environment.
    monkeypatch.setattr(controls, "ROOT", tmp_path)
    arms = (*CORE, "protect-sd-lora")
    todo = candidates(tmp_path, "formal", arms, [])
    assert len(todo) == 20
    delayed = tmp_path / "inkling/trace/protect-sd-lora/audit.json"
    for job in todo:
        path = tmp_path / job.model / job.bench / job.arm
        path.mkdir(parents=True)
        (path / "training.json").touch()
        (path / "stage-1.json").touch()
        (path / "audit.json").touch()
    delayed.unlink()
    assert candidates(tmp_path, "formal", arms, []) == [Job("audit", "inkling", "trace", "protect-sd-lora")]
    delayed.touch()
    ready = candidates(tmp_path, "formal", arms, [])
    assert len([j for j in ready if j.kind == "evaluate"]) == 20
    scheduled = [j for j in ready if j.kind == "control"]
    assert len(scheduled) == 18 and sum(len(j.stages) for j in scheduled) == 54
    for job in scheduled:
        for stage in job.stages:
            path = controls.marker(job.bench, job.arm, stage)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.touch()
    assert not any(j.kind == "control" for j in candidates(tmp_path, "formal", arms, []))


def test_verify_wave_rejects_any_mismatched_batch_order_before_generation(monkeypatch):
    import pytest
    from experiments.shared_loop import runner, validation, report
    monkeypatch.setattr(runner, "COST", {("inkling","trace"):(1,1)})
    monkeypatch.setattr(validation,"lock", lambda arms: "bound")
    monkeypatch.setattr(validation,"verify_audit",lambda *args: None)
    monkeypatch.setattr(report,"inspect_training",lambda m,b,a: {"batch_order":"same"})
    runner.verify_wave(validation.PROTECTED_WAVE,"bound")
    monkeypatch.setattr(report,"inspect_training",lambda m,b,a: {"batch_order":"bad" if a=="lag" else "same"})
    with pytest.raises(ValueError):
        runner.verify_wave(validation.PROTECTED_WAVE,"bound")


def test_planner_never_reuses_a_gpu_or_schedules_uncommitted_weights(tmp_path, monkeypatch):
    from experiments.shared_loop import controls
    monkeypatch.setattr(controls, "ROOT", tmp_path)
    jobs = candidates(tmp_path, "formal", CORE, [])
    assert len(jobs) == 16
    assert {j.arm for j in jobs[:4]} == set(CORE)
    assert all(j.model == "inkling" and j.bench == "trace" and j.kind == "train" for j in jobs[:4])
    first = jobs[0]
    folder = tmp_path / first.model / first.bench / first.arm
    folder.mkdir(parents=True)
    for stage in (1, 2):
        (folder / f"stage-{stage}.json").touch()
    ready = candidates(tmp_path, "formal", CORE, [first])
    assert first not in ready
    assert not [j for j in ready if j.kind == "evaluate"]
    (folder / "training.json").touch()
    assert [j for j in candidates(tmp_path, "formal", CORE, []) if j.kind == "audit"]
    (folder / "audit.json").touch()
    assert not any(j.kind in ("evaluate", "control") for j in candidates(tmp_path, "formal", CORE, []))
    for job in jobs:
        other = tmp_path / job.model / job.bench / job.arm
        other.mkdir(parents=True, exist_ok=True)
        (other / "training.json").touch()
        (other / "audit.json").touch()
    ready = candidates(tmp_path, "formal", CORE, [])
    ev, = [j for j in ready if j.kind == "evaluate"]
    assert ev.stages == (1, 2)
    assert not any(j.kind == "evaluate" for j in candidates(tmp_path, "formal", CORE, [ev, first]))
    _, env = worker(ev, "GPU-123", False)
    assert env["CUDA_VISIBLE_DEVICES"] == "GPU-123"


def test_preflight_order(tmp_path):
    root = tmp_path
    jobs = candidates(root, "preflight", ["lag"], [])
    assert len([j for j in jobs if j.kind == "train"]) == 4
    assert not any(j.kind == "evaluate" for j in jobs)
    folder = root / "ouro" / "trace" / "lag"
    folder.mkdir(parents=True)
    (folder / "training.json").touch()
    job = Job("decode", "ouro", "trace", "lag")
    assert job in candidates(root, "preflight", ["lag"], [])
    (folder / "decode.json").touch()
    assert Job("native", "ouro", "trace", "lag") in candidates(root, "preflight", ["lag"], [])
    cmd, env = worker(job, "GPU-abc", True)
    assert cmd[2] == "experiments.shared_loop.runner" and "--dev" in cmd


def test_extra_witness_only_uses_already_sealed_lag_probes(tmp_path):
    assert candidates(tmp_path, "layers", CORE, []) == []
    folder = tmp_path / "inkling" / "trace" / "lag"
    folder.mkdir(parents=True)
    (folder / "probe.json").touch()
    jobs = candidates(tmp_path, "layers", CORE, [])
    assert {j.kind for j in jobs} == {"layer-native", "layer-served"}
    assert not candidates(tmp_path, "layers", CORE, jobs)
    (folder / "witness-native.json").touch()
    assert [j.kind for j in candidates(tmp_path, "layers", CORE, [])] == ["layer-served"]


def test_rechecks_only_identified_gaps_and_the_interrupted_prefix(tmp_path):
    import json
    assert candidates(tmp_path, "recheck", CORE, []) == []
    path = tmp_path / "ouro/trace/lag-sd-lora"
    path.mkdir(parents=True)
    (path/"stage-2.json").touch()
    assert [j.kind for j in candidates(tmp_path, "recheck", CORE, [])] == ["repeat"]
    (tmp_path/"replay-diagnosis.json").touch()
    cell = dict(tokens=[1]*8, top=[list(range(10))]*8, gaps=[.25]*8)
    sample = tmp_path / "inkling/crg/lag-sd-lora"
    sample.mkdir(parents=True)
    for gap in (.5, 1.2):
        cell["gaps"][3] = gap
        (sample / "probe.json").write_text(json.dumps(dict(records={"trained":[cell]})))
        jobs = candidates(tmp_path, "recheck", CORE, [])
        assert {j.kind for j in jobs} == ({"gap-native", "gap-served"} if gap > 1 else set())



def test_log_identity_and_privacy(tmp_path):
    import json
    from experiments.shared_loop.tracking import parameters, stream
    from experiments.shared_loop.protocol import recipe, spec
    cfg = recipe("inkling", "trace", "lag-sd-lora")
    settings = spec(cfg, "trace", "lag-sd-lora") | {"signature":"a"*64}
    args = parameters(settings)
    assert args["shared_rank"] == 5 and args["adapter_lr"] == .001 and args["sd_amplitude_lr"] == .008
    assert "run_dir" not in str(args) and "cache_dir" not in str(args)
    with (tmp_path/"updates.jsonl").open("w") as out:
        for j in range(1, 5):
            print(json.dumps(dict(stage=1, epoch=1, update=j, optimizer_update=j, batch_loss=.1,
                                  batch_sha256="hidden")), file=out)
    points, complete = stream(tmp_path, settings)
    assert not complete and len(points) == 4 and "hidden" not in str(points)


def test_tracking_separates_committed_rows_and_retry_telemetry(tmp_path):
    from experiments.shared_loop.tracking import finalized, sd_stream
    points = {"train-1":{"train/stage":1}, "train-2":{"train/stage":2},
              "stage-1":{"stage/index":1}}
    records = finalized(points, 1)
    assert "train-1" in records and "train-2" not in records
    assert "attempt1-2" in records and "attempt1/stage" in records["attempt1-2"]
    obj = {"cells":{"current_on":{"score":42.0,"nll":.4}}, "paired":{"restore_on":{"score":2.0}}}
    stats = {"2":{"old":obj,"new":obj, "stage":2, "rows":"hidden"}}
    data = sd_stream(stats)
    assert data["sd-2"]["old/current_on/score"] == 42.
    assert data["sd-2"]["new/restore_on/score"] == 2.
    assert "hidden" not in str(data)
