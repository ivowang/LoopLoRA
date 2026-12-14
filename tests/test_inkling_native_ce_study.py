from importlib import import_module

from looplora.deferred import _read_json
from looplora.reproduce import write_if_unset
from looplora.run import signature_for_evaluation


def study():
    return import_module("experiments.trace-native-ce-seed11.inkling")


def training(setting):
    return getattr(setting, "training", setting)


def test_native_ce_replaces_only_the_inkling_trace_task_loss_for_all_arms(tmp_path):
    current = study()
    assert len(current.ARMS) == 8
    for arm in current.ARMS:
        legacy = current.BASE.recipe(tmp_path, "trace", arm)
        old = training(legacy)
        changed = current.recipe(tmp_path, arm)
        config = training(changed)
        old_settings = current.BASE.settings_payload(legacy)
        (old_settings.get("training", old_settings))["auxiliary_depth_weight"] = 0.0
        assert current.BASE.settings_payload(changed) == old_settings
        assert old.auxiliary_depth_weight == 0.2
        assert config.auxiliary_depth_weight == 0.0
        assert config.initial_stage_checkpoint is None
        assert config.train_depth == 3
        assert signature_for_evaluation(config, "data") == signature_for_evaluation(old, "data")
    assert current.BASE.recipe(tmp_path, "crg", "ours-rank8").auxiliary_depth_weight == 0.0


def test_inkling_native_ce_plans_a_complete_trace_grid(tmp_path):
    current = study()
    jobs = current.planned_jobs(tmp_path)
    evaluations = [job for job in jobs if job.stage > 0]
    assert all(job.config.parent.parent == tmp_path / "trace" for job in jobs)
    assert len([job for job in jobs if job.name.endswith(" training")]) == 8
    assert len(evaluations) == 64
    assert {job.stage for job in evaluations} == set(range(1, 9))
    assert {job.config.parent.name for job in evaluations} == set(current.ARMS)


def test_inkling_native_ce_canaries_use_only_the_fresh_trace_configs(tmp_path):
    current = study()
    for arm in current.ARMS:
        path = current.BASE.config_path(tmp_path, "trace", arm)
        path.parent.mkdir(parents=True)
        write_if_unset(path, current.BASE.settings_payload(current.recipe(tmp_path, arm)))
    current.configure_canaries(tmp_path)
    for arm in current.ARMS:
        payload = _read_json(tmp_path / "preflight" / "trace" / arm / "config.json")
        config = payload.get("training", payload)
        assert config["auxiliary_depth_weight"] == 0.0
        assert config["train_depth"] == 3
        assert config["stage_limit"] == 2
        assert config["eval_split"] == "dev"
    assert not (tmp_path / "preflight" / "crg").exists()
    assert set(current.BASE.TASKS) == {"trace", "crg"}
