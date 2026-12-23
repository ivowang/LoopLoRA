from experiments.working_memory.runner import Job, candidates, worker


def test_queue_dependencies_and_evaluation_tail_sharing(tmp_path):
    available = candidates(tmp_path, False, [])
    assert len(available) == 4 and all(j.kind == "keys" for j in available)
    for job in available:
        ready = tmp_path / job.model / job.bench / "features" / "receipt.json"
        ready.parent.mkdir(parents=True)
        ready.touch()
    available = candidates(tmp_path, False, [])
    assert len(available) == 12 and available[0].model == "inkling" and available[0].bench == "trace"
    assert all(j.kind == "train" for j in available)
    for job in available:
        directory = tmp_path / job.model / job.bench / job.arm
        directory.mkdir()
        (directory / "training.json").touch()
        for i in range(1, (9 if job.bench == "trace" else 11)):
            (directory / f"stage-{i}.json").touch()
    evaluations = candidates(tmp_path, False, [])
    assert all(j.kind == "evaluate" for j in evaluations)
    assert sum(len(j.stages) for j in evaluations) == 108
    more = candidates(tmp_path, False, [evaluations[0]])
    assert not any(set(j.stages) & set(evaluations[0].stages) for j in more
                   if (j.model, j.bench, j.arm) == (evaluations[0].model, evaluations[0].bench, evaluations[0].arm))
    assert evaluations[0] not in more


def test_workers_have_one_visible_card_and_pinned_runtime():
    for model, runtime in (("inkling", "inkling-mini-vllm035"), ("ouro", "envs/sea")):
        args, env = worker(Job("train", model, "trace", "wm"), "GPU-xyz", False)
        assert runtime in args[0] and env["CUDA_VISIBLE_DEVICES"] == "GPU-xyz"
        assert env["LOOPLORA_INKLING_SNAPSHOT"].endswith("inkling-2-mini-base")



def test_vllm_ordinal_is_resolved_from_physical_bus_and_lease():
    from experiments.working_memory.runner import visible_ordinal
    listing = "0, GPU-b, 00000000:71:00.0\n1, GPU-a, 00000000:51:00.0\n"
    assert visible_ordinal(listing, "GPU-b", 0) == "1"
    assert visible_ordinal(listing, "GPU-a", 1) == "0"
    import pytest
    with pytest.raises(ValueError):
        visible_ordinal(listing, "GPU-a", 0)
