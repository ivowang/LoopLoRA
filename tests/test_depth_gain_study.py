from importlib import import_module

from looplora.reproduce import saved_settings


study = import_module("experiments.trace-depth-gain-seed11.runner")


def test_four_round_recipes_share_budget_and_keep_baseline_hyperparameters(tmp_path):
    configs = study.recipes(tmp_path, tmp_path / "manifest.json", tmp_path / "cache")
    assert len(configs) == 8
    for order in study.ORDERS:
        assert {name for sequence, name in configs if sequence == order} == set(study.METHODS)
        learned = configs[order, "depth_gain_lora"]
        tied = configs[order, "shared_incremental_lora"]
        differences = {name for name, value in saved_settings(learned).items()
                       if value != saved_settings(tied).get(name)}
        assert differences == {"method", "run_dir", "depth_gain_lr"}
        assert configs[order, "inflora"].learning_rate == .0005
        assert configs[order, "sd_lora"].sd_amplitude_lr == .008
    for config in configs.values():
        config.validate()
        assert config.depths == config.primary_depths == (4,)
        assert config.train_depth == 4 and config.auxiliary_depth_weight == 0
        assert config.epochs == 5 and config.train_cap == 1000 and config.rank == 8
        assert config.full_task_grid and config.deferred_evaluation and config.stage_limit == 0
        assert config.eval_backend == "vllm" and config.eval_cap == 0


def test_scheduler_plans_all_stage_evaluations_after_preflight(tmp_path):
    proofs, frozen, jobs = study.planned_jobs(tmp_path)
    assert len(proofs) == 4 and len(frozen) == 1
    trainers = [job for job in jobs if job.depth is None]
    evaluators = [job for job in jobs if job.depth == 4]
    assert len(trainers) == 8 and len(evaluators) == 32
    outputs = {path.relative_to(tmp_path).as_posix() for job in evaluators for path in job.outputs}
    assert outputs == {f"train/{order}/{method}/evaluation-{stage}-depth-4.json"
                       for order in study.ORDERS for method in study.METHODS for stage in study.STAGES}
    for job in evaluators:
        assert job.ready == frozen[0].outputs[0] and len(job.checkpoints) == 2
