"""CPU checks for the offline reconstruction of a single archived optimizer update."""
import json

import pytest
import torch

from looplora.inflora_layer import InfLoRALinear


def test_freeze_keeps_uncommitted_inflora_branch_without_committing_it():
    from experiments.loop_continuation.local import freeze
    layer = InfLoRALinear(torch.nn.Linear(3, 3, bias=False))
    layer.start_task(torch.tensor([[1., 0., 0.]]))
    layer.finish_task()
    layer.start_task(torch.tensor([[0., 1., 0.]]))
    state = {"q": dict(updates=layer.updates, subspace=None)}
    before = freeze(state, {"q": layer})
    with torch.no_grad():
        layer.output_factor.add_(1)
    after = freeze(state, {"q": layer})
    assert list(before["q"]) == ["updates", "subspace"]
    assert len(before["q"]["updates"]) == len(after["q"]["updates"]) == 2
    assert len(layer.updates) == 1 and layer.active_rank == 1
    for i in (0, 1):
        for a, b in zip(before["q"]["updates"][i], after["q"]["updates"][i], strict=True):
            assert a.device.type == "cpu" and not a.requires_grad and a.data_ptr() != b.data_ptr()
    assert torch.equal(before["q"]["updates"][1][0], layer.input_factor)
    assert torch.all(before["q"]["updates"][1][1] == 0)
    assert torch.all(after["q"]["updates"][1][1] == 1)


def test_freeze_preserves_lora_order_and_copies_both_factors():
    from experiments.loop_continuation.local import freeze
    a, b = torch.ones(1, 3), torch.ones(3, 1)
    state = {k: dict(subspace=None, updates=[(a, b)]) for k in ("q", "v")}
    snap = freeze(state)
    a.zero_()
    b.zero_()
    assert list(snap) == ["q", "v"]
    assert list(snap["q"]) == ["subspace", "updates"]
    assert all(torch.all(x == 1) for v in snap.values() for x in v["updates"][0])


def test_one_step_requires_exact_archived_event_including_penalty():
    from experiments.loop_continuation.local import one_step
    from experiments.long_training_retention.catalog import digest
    group = [(9, 22), (9, 12)]
    stats = dict(ce=.015, penalty_norm=.1, norm=.2, tokens=7, micro=1, motion=.3)
    event = dict(g=15601, stage=10, rows=2, batch=digest(group), **stats)
    current = [15600]

    def step():
        current[0] += 1
        return stats

    assert one_step(lambda: current[0], step, group, event) == (15600, 15601)
    assert current == [15601]
    for bad in (dict(event, penalty_norm=.10000000000001), dict(event, batch=digest(group[::-1])),
                dict(event, g=15602), dict(event, extra=0)):
        with pytest.raises(ValueError, match="15601"):
            one_step(lambda: current[0], step, group, bad)


def pair(plain):
    from experiments.loop_continuation.local import freeze
    endpoint = {}
    for key in ("core.0.q_proj", "core.0.v_proj"):
        updates = [(torch.ones(1, 3), torch.zeros(3, 1)) for _ in range(1 if plain else 10)]
        endpoint[key] = (dict(subspace=None, updates=updates) if plain else
                         dict(updates=updates, subspace=None))
    before, after = freeze(endpoint), freeze(endpoint)
    after["core.0.q_proj"]["updates"][-1][1][0] += 3
    after["core.0.v_proj"]["updates"][-1][0 if plain else 1].view(-1)[-1] += 4
    return before, after, endpoint


@pytest.mark.parametrize("plain", [True, False])
def test_pair_matches_endpoint_layout_and_archived_motion(plain):
    from experiments.loop_continuation.local import verify_pair
    before, after, endpoint = pair(plain)
    assert verify_pair(before, after, endpoint, plain, 5.) == 5.
    with pytest.raises(ValueError):
        verify_pair(before, before, endpoint, plain, 5.)
    with pytest.raises(ValueError):
        verify_pair(before, dict(reversed(after.items())), endpoint, plain, 5.)
    after["core.0.q_proj"]["updates"][-1][1][1] = float("nan")
    with pytest.raises(ValueError):
        verify_pair(before, after, endpoint, plain, 5.)


def test_inflora_rejects_missing_branch_and_changed_history_or_input():
    from experiments.loop_continuation.local import verify_pair
    for index in (0, -1):
        before, after, endpoint = pair(False)
        before["core.0.q_proj"]["updates"][index][0].zero_()
        after["core.0.q_proj"]["updates"][index][0].zero_()
        with pytest.raises(ValueError):
            verify_pair(before, after, endpoint, False, 5.)
    before, after, endpoint = pair(False)
    before["core.0.q_proj"]["updates"].pop()
    with pytest.raises(ValueError):
        verify_pair(before, after, endpoint, False, 5.)


def test_all_four_sources_point_to_the_identical_archived_batch():
    from experiments.loop_continuation import generate, local
    refs = [local.reference(arm) for arm in generate.ARMS]
    assert len({r["restart"] for r in refs}) == 4
    assert len({r["event"]["batch"] for r in refs}) == 1
    for arm, ref in zip(generate.ARMS, refs, strict=True):
        assert (ref["arm"], ref["start"], ref["event"]["g"]) == (arm, 15600, 15601)
        assert ref["event"]["stage"] == 10
        assert ("penalty_norm" in ref["event"]) == arm.endswith("-penalty")


def test_output_refuses_an_alias_into_training_directory(tmp_path, monkeypatch):
    from experiments.loop_continuation import local
    old = tmp_path / "old"
    old.mkdir()
    monkeypatch.setenv("LOOP_ADAM_ROOT", str(old))
    monkeypatch.setenv("CONTINUATION_ROOT", str(tmp_path))
    (tmp_path / "local").symlink_to(old)
    with pytest.raises(ValueError):
        local.target("lora-adam")
    assert not list(old.iterdir())


def test_load_checks_receipt_and_files_before_returning_cpu_pair(tmp_path, monkeypatch):
    from experiments.loop_continuation import local
    from experiments.long_training_retention.catalog import digest, sha
    arm = "inflora-penalty"
    old = tmp_path / "old"
    monkeypatch.setenv("LOOP_ADAM_ROOT", str(old))
    monkeypatch.setenv("CONTINUATION_ROOT", str(tmp_path / "new"))
    out = tmp_path / "new" / "local" / arm
    out.mkdir(parents=True)
    before, after, endpoint = pair(False)
    (old / arm).mkdir(parents=True)
    torch.save(endpoint, old / arm / "stage-10.pt")
    torch.save(before, out / "before.pt")
    torch.save(after, out / "after.pt")
    ref = dict(arm=arm, weights=sha(old / arm / "stage-10.pt"), event=dict(g=15601, motion=5.))
    monkeypatch.setattr(local, "reference", lambda name: ref)
    receipt = dict(ref, before=sha(out / "before.pt"), after=sha(out / "after.pt"),
                   elapsed=3., peak=128, gpu="test", motion=5.)

    def write(data):
        (out / "complete.json").write_text(json.dumps(dict(data, checksum=digest(data))))

    write(receipt)
    x, y = local.load(arm)
    assert list(x) == list(y) == list(before)
    assert y["core.0.q_proj"]["updates"][-1][1].device.type == "cpu"
    assert torch.equal(x["core.0.q_proj"]["updates"][-1][1], before["core.0.q_proj"]["updates"][-1][1])
    assert torch.equal(y["core.0.q_proj"]["updates"][-1][1], after["core.0.q_proj"]["updates"][-1][1])
    write(dict(receipt, event=dict(g=15602, motion=5.)))
    with pytest.raises(ValueError):
        local.load(arm)
    write(receipt)
    (out / "after.pt").write_bytes(b"partial")
    with pytest.raises(ValueError, match="hash"):
        local.load(arm)


def test_run_publishes_only_a_verified_pair_and_reuses_it(tmp_path, monkeypatch):
    from experiments.loop_continuation import local
    from experiments.long_training_retention.catalog import sha
    arm = "lora-adam"
    old, new = tmp_path / "old", tmp_path / "new"
    monkeypatch.setenv("LOOP_ADAM_ROOT", str(old))
    monkeypatch.setenv("CONTINUATION_ROOT", str(new))
    before, after, template = pair(True)
    (old / arm).mkdir(parents=True)
    path = old / arm / "stage-10.pt"
    torch.save(template, path)
    ref = dict(arm=arm, weights=sha(path), event=dict(g=15601, motion=5.))
    monkeypatch.setattr(local, "reference", lambda name: ref)
    calls = []

    def simulate(name, ref, out):
        calls.append(name)
        return before, after, dict(gpu="cpu-test", peak=128, step_seconds=.01)

    monkeypatch.setattr(local, "reproduce", simulate)
    local.run(arm)
    local.run(arm)
    assert calls == [arm]
    assert list((old / arm).iterdir()) == [path] and sha(path) == ref["weights"]
    out = new / "local" / arm
    assert sorted(p.name for p in out.iterdir()) == ["after.pt", "before.pt", "complete.json"]
    receipt = json.loads((out / "complete.json").read_bytes())
    assert receipt["elapsed"] > 0 and receipt["event"] == ref["event"]
    assert receipt["before"] == sha(out / "before.pt") and receipt["after"] == sha(out / "after.pt")
    assert receipt["motion"] == 5.
