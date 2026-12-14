from dataclasses import replace
from importlib import import_module


def study():
    return import_module("experiments.trace-native-ce-seed11.ouro")


def test_ouro_training_preserves_all_arms_but_only_supervises_the_native_readout(tmp_path):
    from looplora.run import Config

    ouro = study()
    assert set(ouro.ARMS) == {
        "lora", "o-lora", "sd-lora", "inflora", "hide-prompt", "coda-prompt",
        "ours-rank8", "ours-rank32", "without-fisher", "final-fisher", "fisher24",
    }
    archive = ouro.archive()
    prior = archive["methods"] | archive["ablations"]
    for arm in ouro.ARMS:
        setting = ouro.recipe(tmp_path, arm)
        prompt = arm.endswith("-prompt")
        config = setting.training if prompt else setting
        payload = prior[arm]["config"]
        old = Config(**(payload["training"] if prompt else payload))
        assert old.auxiliary_depth_weight == 0.2
        assert config == replace(
            old, run_dir=str(tmp_path / "trace" / arm),
            frozen_reference=str(tmp_path / "trace" / "frozen-reference.json"),
            auxiliary_depth_weight=0., depths=(4,), primary_depths=(4,), initial_stage_checkpoint=None,
        )
        assert config.order == "order1" and config.seed == 11
        assert config.epochs == 5 and config.train_cap == 1000 and config.effective_batch == 16
        assert config.full_task_grid and config.eval_cap == 0
        if prompt:
            assert setting.learning_rate == payload["learning_rate"]
            assert setting.length == payload["length"]


def test_ouro_queues_fresh_training_and_all_eight_stage_rows_for_every_arm(tmp_path):
    ouro = study()
    jobs = ouro.planned_jobs(tmp_path)
    training_outputs = {file for job in jobs for file in job.outputs if file.name == "training.json"}
    assert training_outputs == {tmp_path / "trace" / arm / "training.json" for arm in ouro.ARMS}
    assert not any("replay" in token for job in jobs for token in job.command)
    evaluations = [job for job in jobs if job.depth == ouro.DEPTH]
    assert len(evaluations) == 88
    assert all(set(job.tasks) == set(ouro.TASKS) for job in evaluations)
    assert all(len([p for p in job.checkpoints if p.name.startswith("stage-")]) == 1 for job in evaluations)


def test_ouro_native_ce_preflight_uses_each_formal_method_and_two_fresh_stages(tmp_path):
    ouro = study()
    work = tmp_path / "preflight"
    assert set(ouro.ARMS) == set(ouro.MAIN_ARMS) | set(ouro.ABLATION_ARMS)
    for arm in ouro.ARMS:
        formal = ouro.recipe(tmp_path, arm)
        canary = ouro.recipe(work, arm, canary=True)
        if arm in ouro.PROMPT_ARMS:
            formal, canary = formal.training, canary.training
        assert (canary.method, canary.rank, canary.auxiliary_depth_weight) == (formal.method, formal.rank, 0.)
        assert canary.initial_stage_checkpoint is None
        assert canary.stage_limit == 2 and canary.epochs == 1 and canary.eval_split == "dev"
        assert canary.exclude_test_prompt_duplicates
        assert canary.run_dir.startswith(str(work / "trace"))
